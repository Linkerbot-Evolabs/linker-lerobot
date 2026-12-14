"""Recording entry points; schema-only imports must not load hardware backends."""

__all__ = ["Session", "SessionConfig", "SessionStatus"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from linker_lerobot.recording import session

    value = getattr(session, name)
    globals()[name] = value
    return value
