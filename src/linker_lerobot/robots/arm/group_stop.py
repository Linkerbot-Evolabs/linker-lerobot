"""Best-effort group stop reporting; publication is never called a physical acknowledgement."""

from __future__ import annotations

import time

import numpy as np


def request_group_hold(robot, *, observe_s=0.2, delivery_timeout_s=0.2):
    """Stop new targets and request a fresh measured hold for every available group.

    A failed group cannot prevent stopping another. Missing feedback remains an
    unconfirmed stop, and the result distinguishes publication and observed stability.
    """
    robot.cancel_pending_targets()
    report, snapshots, deliveries = {}, {}, []
    for side in robot.sides:
        for kind, backend in (("arm", robot.arms[side]), ("hand", robot.hands[side])):
            if not backend.joint_names:
                continue
            key = f"{side}_{kind}"
            result = report[key] = {
                "requested": False,
                "delivery_confirmed": False,
                "executor_stop_confirmed": False,
                "stationary_feedback": False,
                "stop_confirmed": False,
                "command_discontinuity": "stop_hold",
            }
            try:
                if kind == "hand" and side in getattr(robot, "externally_controlled_hands", set()):
                    client = getattr(robot, "external_hand_stop_clients", {}).get(side)
                    if client is None:
                        raise RuntimeError(
                            "External executor owns this hand; no stop client is registered, local writes are prohibited"
                        )
                    client.stop()
                    result["requested"] = True
                    result["detail"] = "External executor stop requested; physical stop remains unconfirmed"
                    deliveries.append((key, client.wait_stopped, "executor"))
                    # Observe if available, but missing feedback cannot prevent the
                    # external owner's stop request and must never trigger local IO.
                    state = backend.read_state()
                    if (
                        state is not None
                        and np.isfinite(state.age_s)
                        and 0 <= state.age_s <= robot.config.stale_timeout_s
                        and np.asarray(state.q).shape == (len(backend.joint_names),)
                        and np.isfinite(state.q).all()
                    ):
                        snapshots[key] = (backend, state.q.copy(), state.stamp_ns)
                    continue
                if getattr(backend, "external_control", False):
                    backend.heartbeat(enabled=False)
                    result["requested"] = True
                    result["detail"] = (
                        "Native controller disable requested; inspect controller acknowledgement"
                    )
                    continue
                state = backend.read_state()
                if (
                    state is None
                    or not np.isfinite(state.age_s)
                    or not 0 <= state.age_s <= robot.config.stale_timeout_s
                    or np.asarray(state.q).shape != (len(backend.joint_names),)
                    or not np.isfinite(state.q).all()
                ):
                    raise RuntimeError("Fresh valid feedback unavailable; no guessed hold target was sent")
                backend.write_targets(state.q.copy())
                result["requested"] = True
                snapshots[key] = (backend, state.q.copy(), state.stamp_ns)
                if hasattr(backend, "reset_rate_target"):
                    backend.reset_rate_target()
                delivery = getattr(backend, "wait_for_command_delivery", None)
                if delivery is not None:
                    deliveries.append((key, delivery, "dds"))
            except Exception as exc:
                result["error"] = str(exc)
    # Dispatch every group's stop before waiting on any transport. A slow DDS
    # acknowledgement on the left must not delay requesting the right-side hold.
    delivery_deadline = time.monotonic() + max(0.0, delivery_timeout_s)
    for key, delivery, kind in deliveries:
        remaining = delivery_deadline - time.monotonic()
        prefix = "executor_stop" if kind == "executor" else "delivery"
        if remaining <= 0:
            report[key][prefix + "_timed_out"] = True
            continue
        try:
            confirmation = delivery(timeout_s=remaining)
            report[key][prefix + "_confirmed"] = (
                confirmation is not False if kind == "executor" else bool(confirmation)
            )
        except Exception as exc:
            report[key][prefix + "_error"] = str(exc)
    if snapshots and observe_s > 0:
        deadline = time.monotonic() + observe_s
        stable = dict.fromkeys(snapshots, True)
        fresh = dict.fromkeys(snapshots, False)
        while time.monotonic() < deadline:
            for key, (backend, position, stamp) in snapshots.items():
                try:
                    state = backend.read_state()
                    valid = (
                        state is not None
                        and np.isfinite(state.age_s)
                        and 0 <= state.age_s <= robot.config.stale_timeout_s
                        and np.isfinite(state.q).all()
                        and np.asarray(state.q).shape == position.shape
                    )
                    stable[key] &= bool(valid and np.max(abs(state.q - position)) <= 0.005)
                    fresh[key] |= bool(valid and state.stamp_ns != stamp)
                except Exception:
                    stable[key] = False
            time.sleep(0.02)
        for key in snapshots:
            report[key]["stationary_feedback"] = stable[key] and fresh[key]
            # Stability is evidence, not proof the device accepted the command.
            report[key].setdefault("detail", "Hold published; physical stop acknowledgement unavailable")
    robot.last_stop_report = report
    return report
