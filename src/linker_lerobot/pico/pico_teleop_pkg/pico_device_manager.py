import json
import logging
import selectors
import socket
import struct
import threading
import time
from dataclasses import dataclass, field

from linker_lerobot.pico.pico_teleop_pkg.proto import PXREAService_pb2

logger = logging.getLogger("pico_device_manager")


# TCP/UDP protocol constants from XRoboToolkit-PC-Service.
TCP_DEFAULT_PORT = 63901
UDP_BROADCAST_PORT = 29888
UDP_PACKET_CMD_TCPIP = 0x7E
TCP_SERVER_HEAD_CODE = 0xCF
TCP_CLIENT_MSG_HEAD_CODE = 0x3F
TCP_MSG_TAIL_CODE = 0xA5
TCP_CLIENT_MSG_CONNECT = 0x19
TCP_CLIENT_MSG_DEVICE_STATE_JSON = 0x6D
TCP_CLIENT_MSG_HEART_BEAT = 0x23
TCP_CLIENT_MSG_SEND_BYTES_TO_DEVICE = 0x72
TCP_SERVER_CMD_DEVICE_CONTROL_JSON = 0x5F
TCP_SERVER_CMD_SEND_BYTES_TO_DEVICE = 0x71

PACKET_HEADER_SIZE = 6  # head(1) + cmd(1) + length(4)
PACKET_TAIL_SIZE = 9  # timestamp(8) + tail(1)
MAX_PACKET_SIZE = 1024 * 1024


@dataclass
class DeviceSession:
    sock: socket.socket
    addr: tuple
    buffer: bytearray = field(default_factory=bytearray)
    device_id: str = ""
    last_heartbeat_s: float = 0.0
    last_seen_s: float = 0.0


class PicoDeviceManager:
    """Native Pico transport layer: UDP broadcast + TCP server + protocol bridge."""

    def __init__(
        self,
        servicer,
        tcp_bind_port=TCP_DEFAULT_PORT,
        bind_host="127.0.0.1",
        udp_broadcast_port=UDP_BROADCAST_PORT,
        broadcast_interval_s=5.0,
        heartbeat_timeout_s=20.0,
    ):
        self.servicer = servicer
        self.tcp_bind_port = int(tcp_bind_port)
        self.bind_host = str(bind_host)
        self.udp_broadcast_port = int(udp_broadcast_port)
        self.broadcast_interval_s = float(broadcast_interval_s)
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)

        self._running = False
        self._thread: threading.Thread | None = None
        self._selector: selectors.DefaultSelector | None = None
        self._tcp_server: socket.socket | None = None
        self._udp_broadcast_sock: socket.socket | None = None
        self._sessions_by_fd: dict[int, DeviceSession] = {}
        self._sessions_by_device_id: dict[str, DeviceSession] = {}
        self._lock = threading.Lock()
        self._local_ips = self._collect_local_ipv4_addresses()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._io_loop, daemon=True)
        self._thread.start()
        logger.info(
            "PicoDeviceManager started (tcp=%d udp_broadcast=%d)",
            self.tcp_bind_port,
            self.udp_broadcast_port,
        )

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    # ------------------------------------------------------------------
    # gRPC-facing outbound device APIs
    # ------------------------------------------------------------------
    def send_bytes_to_device(self, devid, content):
        packet = self._pack_server_packet(TCP_SERVER_CMD_SEND_BYTES_TO_DEVICE, content)
        session = self._get_session_for_device(devid)
        if session is None:
            logger.warning("Device %s not connected, cannot send bytes", devid)
            return
        self._send_to_session(session, packet)

    def send_bytes_to_room(self, content):
        packet = self._pack_server_packet(TCP_SERVER_CMD_SEND_BYTES_TO_DEVICE, content)
        with self._lock:
            sessions = list(self._sessions_by_fd.values())
        for session in sessions:
            self._send_to_session(session, packet)

    def device_control_json(self, devid, parameter):
        if isinstance(parameter, str):
            payload = parameter.encode("utf-8")
        else:
            payload = json.dumps(parameter).encode("utf-8")
        packet = self._pack_server_packet(TCP_SERVER_CMD_DEVICE_CONTROL_JSON, payload)
        session = self._get_session_for_device(devid)
        if session is None:
            logger.warning("Device %s not connected, cannot send control json", devid)
            return
        self._send_to_session(session, packet)

    # ------------------------------------------------------------------
    # IO Loop
    # ------------------------------------------------------------------
    def _io_loop(self):
        self._selector = selectors.DefaultSelector()
        self._tcp_server = self._create_tcp_server()
        self._udp_broadcast_sock = self._create_udp_broadcast_socket()
        self._selector.register(self._tcp_server, selectors.EVENT_READ, self._on_accept)

        last_broadcast_s = 0.0
        last_timeout_check_s = 0.0

        while self._running:
            events = self._selector.select(timeout=0.2)
            for key, _mask in events:
                callback = key.data
                callback(key.fileobj)

            now = time.monotonic()
            if now - last_broadcast_s >= self.broadcast_interval_s:
                self._broadcast_tcp_server_ips()
                last_broadcast_s = now
            if now - last_timeout_check_s >= 1.0:
                self._evict_stale_sessions(now)
                last_timeout_check_s = now

        self._cleanup()

    def _create_tcp_server(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.bind_host, self.tcp_bind_port))
        sock.listen(64)
        sock.setblocking(False)
        logger.info("Listening Pico TCP on %s:%d", self.bind_host, self.tcp_bind_port)
        return sock

    def _create_udp_broadcast_socket(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        return sock

    def _cleanup(self):
        with self._lock:
            sessions = list(self._sessions_by_fd.values())
            self._sessions_by_fd.clear()
            self._sessions_by_device_id.clear()
        for session in sessions:
            self._close_session(session, emit_missing=True)
        if self._selector is not None:
            try:
                self._selector.close()
            except OSError as exc:
                logger.warning("Selector close failed: %s", exc)
        if self._tcp_server is not None:
            try:
                self._tcp_server.close()
            except OSError as exc:
                logger.warning("TCP server close failed: %s", exc)
        if self._udp_broadcast_sock is not None:
            try:
                self._udp_broadcast_sock.close()
            except OSError as exc:
                logger.warning("UDP broadcast socket close failed: %s", exc)

    # ------------------------------------------------------------------
    # Selector Callbacks
    # ------------------------------------------------------------------
    def _on_accept(self, server_sock):
        try:
            client_sock, addr = server_sock.accept()
        except OSError as exc:
            logger.warning("Accept failed: %s", exc)
            return
        client_sock.setblocking(False)
        session = DeviceSession(sock=client_sock, addr=addr, last_seen_s=time.monotonic())
        fd = client_sock.fileno()
        with self._lock:
            self._sessions_by_fd[fd] = session
        self._selector.register(client_sock, selectors.EVENT_READ, self._on_client_readable)
        logger.info("Pico TCP client connected from %s:%d", addr[0], addr[1])

    def _on_client_readable(self, client_sock):
        fd = client_sock.fileno()
        with self._lock:
            session = self._sessions_by_fd.get(fd)
        if session is None:
            return
        try:
            chunk = client_sock.recv(65536)
        except OSError as exc:
            logger.warning("Read failed from %s: %s", session.addr, exc)
            self._close_session(session, emit_missing=True)
            return
        if not chunk:
            self._close_session(session, emit_missing=True)
            return

        session.last_seen_s = time.monotonic()
        session.buffer.extend(chunk)
        self._drain_session_packets(session)

    # ------------------------------------------------------------------
    # Packet Processing
    # ------------------------------------------------------------------
    def _drain_session_packets(self, session):
        while True:
            packet = self._try_read_client_packet(session.buffer)
            if packet is None:
                return
            cmd, payload, _timestamp = packet
            self._handle_client_packet(session, cmd, payload)

    def _handle_client_packet(self, session, cmd, payload):
        if cmd == TCP_CLIENT_MSG_HEART_BEAT:
            session.last_heartbeat_s = time.monotonic()
            return

        text_payload = payload.decode("utf-8", errors="ignore")
        if cmd == TCP_CLIENT_MSG_CONNECT:
            parts = text_payload.split("|")
            try:
                if len(parts) != 2 or not parts[0]:
                    raise ValueError("expected device ID and integer status")
                device_id, raw_status = parts
                status = int(raw_status)
                if not -(2**31) <= status < 2**31:
                    raise ValueError("registration status exceeds protobuf int32")
            except ValueError:
                logger.warning("Invalid device registration from %s", session.addr)
                self._close_session(session, emit_missing=True)
                return
            self._bind_device_to_session(session, device_id)
            self._emit_device_connect(device_id, status)
            return

        if cmd == TCP_CLIENT_MSG_DEVICE_STATE_JSON:
            device_id = session.device_id
            if not device_id:
                logger.debug("Ignoring state json from unidentified session %s", session.addr)
                return
            self._emit_device_state_json(device_id, text_payload)
            return

        if cmd == TCP_CLIENT_MSG_SEND_BYTES_TO_DEVICE:
            device_id = session.device_id
            if not device_id:
                logger.debug("Ignoring custom bytes from unidentified session %s", session.addr)
                return
            self._emit_custom_message(device_id, payload)
            return

        logger.debug("Unhandled client cmd=0x%02X from %s", cmd, session.addr)

    def _try_read_client_packet(self, buffer):
        if not buffer:
            return None

        head_index = buffer.find(bytes([TCP_CLIENT_MSG_HEAD_CODE]))
        if head_index < 0:
            buffer.clear()
            return None
        if head_index > 0:
            del buffer[:head_index]

        if len(buffer) < PACKET_HEADER_SIZE:
            return None

        head, cmd, payload_len = struct.unpack_from("<BBI", buffer, 0)
        if head != TCP_CLIENT_MSG_HEAD_CODE:
            del buffer[0]
            return None

        if payload_len < 0 or payload_len > MAX_PACKET_SIZE:
            logger.warning("Invalid payload length from client: %d", payload_len)
            del buffer[0]
            return None

        total_len = PACKET_HEADER_SIZE + payload_len + PACKET_TAIL_SIZE
        if len(buffer) < total_len:
            return None

        payload_start = PACKET_HEADER_SIZE
        payload_end = payload_start + payload_len
        payload = bytes(buffer[payload_start:payload_end])
        timestamp, tail = struct.unpack_from("<QB", buffer, payload_end)
        del buffer[:total_len]

        if tail != TCP_MSG_TAIL_CODE:
            logger.warning("Invalid packet tail from client: 0x%02X", tail)
            return None
        return cmd, payload, timestamp

    # ------------------------------------------------------------------
    # Device/session lifecycle
    # ------------------------------------------------------------------
    def _bind_device_to_session(self, session, device_id):
        if not device_id:
            return
        with self._lock:
            existing = self._sessions_by_device_id.get(device_id)
        # _close_session takes the same lock; do not deadlock on reconnect.
        if existing is not None and existing is not session:
            self._close_session(existing, emit_missing=False)
        with self._lock:
            session.device_id = device_id
            first_seen = device_id not in self._sessions_by_device_id
            self._sessions_by_device_id[device_id] = session
        if first_seen:
            self._emit_device_find(device_id)

    def _evict_stale_sessions(self, now_s):
        stale = []
        with self._lock:
            for session in list(self._sessions_by_fd.values()):
                # Discovery/probe connections may never register or send a
                # heartbeat. Bound their lifetime using accept/read activity.
                last_activity_s = session.last_heartbeat_s or session.last_seen_s
                if now_s - last_activity_s > self.heartbeat_timeout_s:
                    stale.append(session)
        for session in stale:
            logger.warning("Pico session heartbeat/idle timeout: %s", session.device_id or session.addr)
            self._close_session(session, emit_missing=True)

    def _close_session(self, session, emit_missing):
        fd = session.sock.fileno()
        with self._lock:
            self._sessions_by_fd.pop(fd, None)
            if session.device_id:
                current = self._sessions_by_device_id.get(session.device_id)
                if current is session:
                    self._sessions_by_device_id.pop(session.device_id, None)
        if self._selector is not None:
            try:
                self._selector.unregister(session.sock)
            except Exception:
                pass
        try:
            session.sock.close()
        except OSError:
            pass
        if emit_missing and session.device_id:
            self._emit_device_missing(session.device_id)

    def _get_session_for_device(self, devid):
        with self._lock:
            return self._sessions_by_device_id.get(devid)

    # ------------------------------------------------------------------
    # Protocol emitters
    # ------------------------------------------------------------------
    def _emit_device_find(self, device_id):
        feedback = PXREAService_pb2.ServerFeedback(name="deviceFind", devid=device_id)
        self.servicer.on_device_feedback(feedback)

    def _emit_device_missing(self, device_id):
        feedback = PXREAService_pb2.ServerFeedback(name="deviceMissing", devid=device_id)
        self.servicer.on_device_feedback(feedback)

    def _emit_device_connect(self, device_id, status):
        feedback = PXREAService_pb2.ServerFeedback(
            name="deviceConnect",
            devstatus=PXREAService_pb2.DeviceStatus(devid=device_id, status=status),
        )
        self.servicer.on_device_feedback(feedback)

    def _emit_device_state_json(self, device_id, state_json):
        feedback = PXREAService_pb2.ServerFeedback(
            name="deviceStateJson",
            devicestatejson=PXREAService_pb2.DeviceStateJson(
                devid=device_id,
                statejson=state_json,
            ),
        )
        self.servicer.on_device_feedback(feedback)

    def _emit_custom_message(self, device_id, content):
        feedback = PXREAService_pb2.ServerFeedback(
            name="deviceCustomMessage",
            devblob=PXREAService_pb2.DeviceBlob(devid=device_id, content=content),
        )
        self.servicer.on_device_feedback(feedback)

    # ------------------------------------------------------------------
    # Outbound socket writes / packers
    # ------------------------------------------------------------------
    def _send_to_session(self, session, packet):
        try:
            session.sock.sendall(packet)
        except OSError as exc:
            logger.warning("Send failed to %s: %s", session.device_id or session.addr, exc)
            self._close_session(session, emit_missing=True)

    def _pack_server_packet(self, cmd, payload):
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        payload = bytes(payload or b"")
        now_ts = int(time.time())
        return (
            struct.pack("<BBI", TCP_SERVER_HEAD_CODE, cmd, len(payload))
            + payload
            + struct.pack("<QB", now_ts, TCP_MSG_TAIL_CODE)
        )

    def _broadcast_tcp_server_ips(self):
        for ip in self._local_ips:
            packet = self._pack_server_packet(UDP_PACKET_CMD_TCPIP, ip.encode("utf-8"))
            target = self._ip_to_class_c_broadcast(ip)
            try:
                self._udp_broadcast_sock.sendto(packet, (target, self.udp_broadcast_port))
            except OSError as exc:
                logger.debug("UDP broadcast to %s failed: %s", target, exc)

    # ------------------------------------------------------------------
    # Local network helpers
    # ------------------------------------------------------------------
    def _collect_local_ipv4_addresses(self):
        addresses = set()
        try:
            infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
            for info in infos:
                ip = info[4][0]
                if ip and not ip.startswith("127."):
                    addresses.add(ip)
        except socket.gaierror:
            pass
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            probe.connect(("8.8.8.8", 53))
            ip = probe.getsockname()[0]
            if ip and not ip.startswith("127."):
                addresses.add(ip)
            probe.close()
        except OSError:
            pass
        if not addresses:
            addresses.add("127.0.0.1")
        return sorted(addresses)

    def _ip_to_class_c_broadcast(self, ip):
        parts = ip.split(".")
        if len(parts) != 4:
            return "255.255.255.255"
        return ".".join(parts[:3] + ["255"])
