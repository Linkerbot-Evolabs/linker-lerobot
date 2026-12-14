"""Composable input pauses. Removing one owner never releases another owner's pause."""


def set_input_pause(session, reason: str, paused: bool) -> None:
    reasons = getattr(session, "_input_pause_reasons", set()).copy()
    previous = bool(reasons)
    if paused:
        reasons.add(reason)
    else:
        reasons.discard(reason)
    session._input_pause_reasons = reasons
    teleop = session.teleop
    if previous != bool(reasons) and teleop is not None and hasattr(teleop, "set_input_suspended"):
        teleop.set_input_suspended(bool(reasons))

    if paused and callable(getattr(session, "_native_heartbeat", None)):
        session._native_heartbeat(enabled=False)
