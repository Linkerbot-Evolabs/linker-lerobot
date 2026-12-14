"""Optional hand adapters; importing an arm-only host does not load the hand package."""

__all__ = ["HandPrimitiveRunner", "RunnerStatus", "stub_urdf"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from linker_lerobot.hands import primitive_runner

    return getattr(primitive_runner, name)
