"""Stable robot IO exceptions shared by adapters and validation services."""


class StaleObservationError(RuntimeError):
    """A backend did not deliver fresh state within the configured timeout."""

    def __init__(self, message: str, *, groups: tuple[str, ...] = ()):
        super().__init__(message)
        # Structured identity avoids choosing an arbitrary arm for a hand fault.
        self.groups = tuple(groups)


class InvalidJointStateError(RuntimeError):
    """Position feedback cannot safely be used by the control pipeline."""


class CalibrationRequiredError(RuntimeError):
    """A connected backend needs calibration before normalized IO is available."""
