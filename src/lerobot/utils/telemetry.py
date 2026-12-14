"""Small injectable telemetry interface for optional application diagnostics."""

from typing import Any, Protocol


class TelemetrySink(Protocol):
    """Optional diagnostics callbacks must not block inference or raise on delivery failure."""

    def enabled(self) -> bool:
        """Return whether callers should collect optional, potentially costly event fields."""
        ...

    def emit(self, kind: str, **fields: Any) -> None:
        """Accept one named event using the application's existing payload schema."""
        ...


class NullTelemetry:
    """Default diagnostics sink; creates no resources and emits no events."""

    def enabled(self) -> bool:
        return False

    def emit(self, kind: str, **fields: Any) -> None:
        pass
