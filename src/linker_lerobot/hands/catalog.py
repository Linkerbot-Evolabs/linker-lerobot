"""Lazy compatibility exports for the optional upstream hand catalog."""


def builtin_catalog(model):
    from hand_gesture_primitives.workbench_catalog import builtin_catalog as upstream

    return upstream(model)


def profile(model):
    from hand_gesture_primitives.workbench_catalog import profile as upstream

    return upstream(model)


def __getattr__(name):
    if name != "LABELS":
        raise AttributeError(name)
    from hand_gesture_primitives.workbench_catalog import LABELS

    return LABELS
