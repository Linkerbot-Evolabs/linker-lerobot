"""gRPC EAService servicer implementation.

Implements the server-side of the PXREAService.EAService protocol so that
Pico headsets (or other clients) can connect directly to this node.

The servicer delegates device communication to a pluggable *device_manager*
object and pushes all received data into a centralized PicoStateHolder.
"""

import json
import logging
import threading
import time

from google.protobuf import empty_pb2, json_format

from linker_lerobot.pico.pico_teleop_pkg.proto import PXREAService_pb2_grpc

logger = logging.getLogger("pico_grpc_servicer")


class EAServiceServicer(PXREAService_pb2_grpc.EAServiceServicer):
    """Implements the EAService gRPC protocol."""

    def __init__(self, state_holder, device_manager=None):
        """
        Args:
            state_holder: PicoStateHolder instance for centralized state.
            device_manager: Optional object that handles Pico device
                communication (discovery, connect, send/receive bytes).
        """
        self.state_holder = state_holder
        self.device_manager = device_manager
        self._feedback_clients = {}  # pid -> list of (context, feedback_queue)
        self._feedback_lock = threading.Lock()
        self._beat_count = 0

    # ------------------------------------------------------------------
    # RPC: SendBytesToDevice
    # ------------------------------------------------------------------
    def SendBytesToDevice(self, request, context):
        """Forward raw bytes to a specific device."""
        if self.device_manager is not None:
            try:
                self.device_manager.send_bytes_to_device(request.devid, request.content)
            except Exception as e:
                logger.error("SendBytesToDevice failed: %s", e)
                context.set_code(5)  # DATA_LOSS
                context.set_details(str(e))
        return empty_pb2.Empty()

    # ------------------------------------------------------------------
    # RPC: SendBytesToRoom
    # ------------------------------------------------------------------
    def SendBytesToRoom(self, request, context):
        """Broadcast raw bytes to all devices in the room."""
        if self.device_manager is not None:
            try:
                self.device_manager.send_bytes_to_room(request.content)
            except Exception as e:
                logger.error("SendBytesToRoom failed: %s", e)
                context.set_code(5)
                context.set_details(str(e))
        return empty_pb2.Empty()

    # ------------------------------------------------------------------
    # RPC: WatchServerFeedback  (server-streaming)
    # ------------------------------------------------------------------
    def WatchServerFeedback(self, request, context):
        """Stream ServerFeedback messages to the calling client."""
        pid = request.pid
        queue = []

        with self._feedback_lock:
            self._feedback_clients[pid] = (context, queue)

        logger.info("Client pid=%d started watching feedback", pid)

        try:
            while context.is_active():
                # Poll for new feedback items
                items = []
                with self._feedback_lock:
                    if queue:
                        items = list(queue)
                        queue.clear()

                yield from items

                time.sleep(0.01)  # 10 ms poll
        finally:
            with self._feedback_lock:
                self._feedback_clients.pop(pid, None)
            logger.info("Client pid=%d stopped watching feedback", pid)

    # ------------------------------------------------------------------
    # RPC: CancelServerFeedback
    # ------------------------------------------------------------------
    def CancelServerFeedback(self, request, context):
        """Cancel a feedback stream for the given pid."""
        with self._feedback_lock:
            self._feedback_clients.pop(request.pid, None)
        return empty_pb2.Empty()

    # ------------------------------------------------------------------
    # RPC: SendBeat
    # ------------------------------------------------------------------
    def SendBeat(self, request, context):
        """Heartbeat / keep-alive."""
        self._beat_count += 1
        return empty_pb2.Empty()

    # ------------------------------------------------------------------
    # RPC: DeviceControlJson
    # ------------------------------------------------------------------
    def DeviceControlJson(self, request, context):
        """Send a JSON control command to a device."""
        if self.device_manager is not None:
            try:
                self.device_manager.device_control_json(request.devid, request.parameter)
            except Exception as e:
                logger.error("DeviceControlJson failed: %s", e)
                context.set_code(5)
                context.set_details(str(e))
        return empty_pb2.Empty()

    # ------------------------------------------------------------------
    # Internal: push feedback to all watching clients
    # ------------------------------------------------------------------
    def push_feedback(self, feedback):
        """Push a ServerFeedback protobuf to all connected clients."""
        with self._feedback_lock:
            for _pid, (ctx, queue) in list(self._feedback_clients.items()):
                if ctx.is_active():
                    queue.append(feedback)

    # ------------------------------------------------------------------
    # Incoming device event handling  (called by device_manager)
    # ------------------------------------------------------------------
    def on_device_feedback(self, feedback_pb):
        """Called when a ServerFeedback is received from a Pico device.

        Dispatches to centralized state and forwards to gRPC clients.
        """
        self.push_feedback(feedback_pb)
        self._update_state_from_feedback(feedback_pb)

    def _update_state_from_feedback(self, feedback):
        """Parse a ServerFeedback and update the centralized state."""
        name = getattr(feedback, "name", "")
        try:
            j = json_format.MessageToDict(feedback, preserving_proto_field_name=True)
            name = getattr(feedback, "name", "") or j.get("name", "")

            if name == "deviceStateJson":
                origin_data = json.loads(j.get("devicestatejson", {}).get("statejson", "{}"))
                fn = origin_data.get("functionName", "")
                if fn == "Tracking":
                    tracking = _decode_tracking_payload(origin_data.get("value", ""))
                    self.state_holder.update_from_tracking(tracking)
                devid = j.get("devicestatejson", {}).get("devid", "")
                if devid:
                    self.state_holder.device_id = devid
            elif name == "deviceConnect":
                devstatus = j.get("devstatus", {})
                self.state_holder.update_device_connected(
                    devstatus.get("devid", ""),
                    # Unity Client v1.1.1 registers with ID|-1. The event
                    # denotes a live TCP session; its status is not a boolean.
                    True,
                )
            elif name == "deviceFind" or name == "deviceMissing":
                self.state_holder.update_device_connected(j.get("devid", ""), False)
            elif name == "deviceBattery":
                self.state_holder.update_device_battery(
                    j.get("devbattery", {}).get("devid", ""),
                    j.get("devbattery", {}).get("battery", 0),
                )
            elif name == "deviceModel":
                self.state_holder.update_device_model(
                    j.get("devmodel", {}).get("devid", ""),
                    j.get("devmodel", {}).get("model", ""),
                )
            elif name in ("controllerBattery", "ControllerBattery"):
                ctr = j.get("ctrllerbtry", {})
                self.state_holder.update_controller_battery(
                    ctr.get("devid", ""),
                    ctr.get("controllerid", ""),
                    ctr.get("battery", 0),
                )
        except Exception as e:
            if name == "deviceStateJson":
                self.state_holder.invalidate_tracking(str(e))
            logger.error("Failed to update state from feedback: %s", e)


def _decode_tracking_payload(raw_value):
    if isinstance(raw_value, dict):
        return raw_value
    if not raw_value:
        return {}
    if not isinstance(raw_value, str):
        return {}
    candidate = raw_value.strip()
    for payload in (candidate, candidate.replace("\\", "")):
        try:
            decoded = json.loads(payload)
            if isinstance(decoded, dict):
                return decoded
        except (json.JSONDecodeError, TypeError):
            continue
    return {}
