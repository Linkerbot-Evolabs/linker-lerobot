"""One readiness vocabulary for backend guards and the workbench catalogue."""

from __future__ import annotations

SIGNALS = ("position", "tactile", "current", "torque", "vision", "gate")


def feedback_capabilities(config) -> tuple[str, ...]:
    backend = config.type
    if backend == "none":
        return ()
    if backend not in {"mujoco", "mock", "linkerhand_cb", "ros2_control_forward"}:
        raise ValueError(f"Unknown hand backend {backend!r}")
    signals = ["position"]
    if (backend == "mock" and config.simulate_force) or (backend == "linkerhand_cb" and config.force_feature):
        signals.append("tactile")
    return tuple(signals)


def available_signals(capabilities, observed: dict) -> dict:
    allowed = set(SIGNALS if capabilities is None else capabilities)
    return {name: bool(name in allowed and observed.get(name, False)) for name in SIGNALS}


def model_capabilities(model: str, config=None) -> dict:
    from linker_lerobot.hands.catalog import builtin_catalog, profile
    from linker_lerobot.robots.hand.joint_tables import manifest

    result = manifest(model)
    result["primitives"] = builtin_catalog(result["model"])
    result["model_capabilities"] = sorted(profile(result["model"]).capabilities)
    if config is not None:
        from hand_gesture_primitives.workbench_support import primitive_reason

        signals = feedback_capabilities(config)
        result["backend"] = config.type
        result["feedback_capabilities"] = list(signals)
        for item in result["primitives"]:
            reason = primitive_reason(profile(model), item["name"], dict.fromkeys(signals, True))
            item.update(backend_supported=not bool(reason), backend_reason=reason)
    # Declared support is not readiness: runtime still requires fresh feedback.
    return result


def external_report_reason(model, side, report, *, require_mode=True):
    """A present protocol report is authoritative and cannot fall back to legacy status."""
    if report is None:
        return ""
    if not isinstance(report, dict) or report.get("version") != 2:
        return "外部原语节点未提供匹配的 v2 能力状态，请升级节点并重启"
    from linker_lerobot.teleoperators.hand_models import normalize_model

    try:
        actual = normalize_model(report.get("model"))
        expected = normalize_model(model) if model is not None else actual
    except (ValueError, AttributeError):
        return "外部原语节点手型或侧别与当前配置不匹配"
    if actual is None or actual != expected or report.get("side") != side:
        return "外部原语节点手型或侧别与当前配置不匹配"
    if require_mode and report.get("mode") != "primitive":
        return "外部节点未处于原语模式"
    return ""
