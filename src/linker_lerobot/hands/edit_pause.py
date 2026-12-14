"""Session hooks for the upstream editor lease manager."""

from hand_gesture_primitives.workbench_edit import EditLeaseManager

from linker_lerobot.hands.poses import PrimitiveRejectedError
from linker_lerobot.recording.input_pause import set_input_pause


class EditPause(EditLeaseManager):
    def __init__(self, session):
        self.session = session
        super().__init__(
            editable=self._editable,
            on_pause=self._pause,
            on_resume=self._resume,
            ready=self._ready,
            neutral=self._neutral,
        )

    def _editable(self):
        self.session.gestures._editable()
        if self.session.gestures.step is None:
            raise PrimitiveRejectedError("当前会话没有机械手原语执行器")

    def _pause(self):
        session = self.session
        session._home_hold = None
        set_input_pause(session, "gesture_edit", True)
        if not session.config.observe_only:
            for spec in session.gestures.step.hands:
                session.gestures.handle("gesture_stop", {"side": spec.side})

    def _resume(self):
        set_input_pause(self.session, "gesture_edit", False)

    def _neutral(self):
        teleop = self.session.teleop
        return teleop is None or bool(getattr(teleop, "input_neutral", lambda: False)())

    def _ready(self):
        for client in self.session.gestures.step._clients.values():
            status = client.snapshot()
            if (
                status.get("command_pending")
                or not status.get("state_confirmed", True)
                or status.get("active") not in {None, "hold", "idle"}
            ):
                return False
        return True
