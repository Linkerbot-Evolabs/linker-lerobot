"""Compatibility checks before appending to or merging recorded datasets."""

from __future__ import annotations

import json


def validate_schema(actual_features, actual_fps, expected_features, expected_fps):
    from lerobot.datasets.utils import DEFAULT_FEATURES

    def normalized(features):
        return json.loads(
            json.dumps(
                {
                    k: {field: v.get(field) for field in ("dtype", "shape", "names")}
                    for k, v in features.items()
                    if k not in DEFAULT_FEATURES
                }
            )
        )

    if actual_fps != expected_fps:
        raise ValueError(f"Dataset FPS mismatch: {actual_fps} != {expected_fps}")
    if normalized(actual_features) != normalized(expected_features):
        raise ValueError(
            "Dataset schema mismatch (names/order, dtype, shape or cameras); use a new dataset root"
        )
