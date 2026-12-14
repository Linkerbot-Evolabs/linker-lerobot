"""Public errors shared by session lifecycle and episode recording."""


class SessionConflict(RuntimeError):  # noqa: N818
    """The requested operation conflicts with the session's current state."""
