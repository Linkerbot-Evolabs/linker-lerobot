"""Per-side menu selection; robot configuration remains the execution authority."""

from __future__ import annotations


def normalize_model(model: str | None) -> str | None:
    if model is None:
        return None
    from linker_lerobot.robots.config import HAND_MODELS

    key = model.strip().lower()
    if key not in HAND_MODELS:
        raise ValueError(f"Unknown hand model {model!r}")
    return "l25" if key == "l20" else key


def validate_hand_models(config) -> None:
    if set(config.hand_models) - set(config.sides):
        raise ValueError("hand_models keys must be configured teleoperator sides")
    legacy = normalize_model(config.hand_model)
    for side, model in config.hand_models.items():
        key = normalize_model(model)
        if legacy is not None and key != legacy:
            raise ValueError(f"{side}: hand_models conflicts with legacy hand_model; remove hand_model")


def hand_model_for(config, side: str) -> str | None:
    return normalize_model(config.hand_models.get(side, config.hand_model))


def bind_robot_hands(config, robot_config) -> None:
    """Validate explicit menu selections before any device connects; infer omitted ones."""
    if config is None or not hasattr(config, "hand_models"):
        return
    validate_hand_models(config)
    models = {}
    for side in config.sides:
        if side not in robot_config.sides:
            raise ValueError(f"teleoperator side {side!r} is not configured on robot")
        hand = robot_config.hand_for(side)
        actual = None if hand.type == "none" else normalize_model(hand.model)
        requested = hand_model_for(config, side)
        if requested is not None and requested != actual:
            raise ValueError(f"{side}: teleoperator hand model {requested!r} does not match robot {actual!r}")
        models[side] = actual
    config.hand_model = None
    config.hand_models = models
