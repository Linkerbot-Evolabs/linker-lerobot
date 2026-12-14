"""Processor step: joint-limit + per-tick step clamp with a visible ``clamped`` flag."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import TransitionKey
from lerobot.processor import RobotAction
from lerobot.processor.pipeline import ProcessorStepRegistry, RobotActionProcessorStep


@ProcessorStepRegistry.register("linker_safety_clamp")
@dataclass
class SafetyClampStep(RobotActionProcessorStep):
    """``limits``: key -> (lower, upper); ``max_step``: key -> max |target - current| per tick."""

    limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    max_step: dict[str, float] = field(default_factory=dict)
    last_clamped: list[str] = field(default_factory=list, init=False, repr=False)
    last_requested: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    last_clamp_reasons: dict[str, list[str]] = field(default_factory=dict, init=False, repr=False)

    def action(self, action: RobotAction) -> RobotAction:
        self.last_requested = {
            k: float(v) for k, v in action.items() if isinstance(v, (int, float, np.floating))
        }
        obs = self.transition.get(TransitionKey.OBSERVATION) or {}
        clamped: list[str] = []
        reasons: dict[str, list[str]] = {}
        for k, v in list(action.items()):
            if not isinstance(v, (int, float, np.floating)) or not k.endswith(".pos"):
                continue
            new = float(v)
            if k in self.max_step and k in obs:
                cur = float(obs[k])
                if abs(new - cur) > self.max_step[k]:
                    reasons.setdefault(k, []).append("step")
                new = cur + float(np.clip(new - cur, -self.max_step[k], self.max_step[k]))
            if k in self.limits:
                lo, hi = self.limits[k]
                if new < lo or new > hi:
                    reasons.setdefault(k, []).append("lower" if new < lo else "upper")
                new = float(np.clip(new, lo, hi))
            if new != float(v):
                clamped.append(k)
            action[k] = new
        self.last_clamped = clamped
        self.last_clamp_reasons = reasons
        return action

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        return features


@ProcessorStepRegistry.register("linker_fill_missing_targets")
@dataclass
class FillMissingTargetsStep(RobotActionProcessorStep):
    """Complete the action with hold-position targets for joints the teleop did not command.

    Teleops without IK for a side (no URDF) or without a hand command leave ``{side}_arm.*.pos`` /
    ``{side}_hand.*.pos`` absent; datasets require every action feature, so fill them from the
    current observation (= hold still). Runs before :class:`SafetyClampStep`.
    """

    action_keys: list[str] = field(default_factory=list)

    def action(self, action: RobotAction) -> RobotAction:
        obs = self.transition.get(TransitionKey.OBSERVATION) or {}
        for k in self.action_keys:
            if k not in action and k in obs:
                action[k] = float(obs[k])
        return action

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        from lerobot.configs.types import FeatureType

        for k in self.action_keys:
            features[PipelineFeatureType.ACTION].setdefault(
                k, PolicyFeature(type=FeatureType.ACTION, shape=(1,))
            )
        return features
