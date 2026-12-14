# Adapted from MINT-SJTU/Evo-RL (Apache-2.0); see provenance/evo-rl/README.md.
#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Episode outcome validation for offline value learning."""

from __future__ import annotations

import json
from pathlib import Path

EPISODE_SUCCESS = "success"
EPISODE_FAILURE = "failure"
VALID_EPISODE_SUCCESS_LABELS = {EPISODE_SUCCESS, EPISODE_FAILURE}


def validate_recap_dataset(dataset) -> None:
    """Reject Linker BC segments whose endpoints do not represent RL terminals.

    The BC exporter drops invalid/terminal actions and splits discontinuities.
    Treating those segments as successful episodes would manufacture terminal
    rewards. Absence of this manifest does not establish semantic completeness;
    frame coverage and explicit outcome checks still apply in target builders.
    """
    root = getattr(dataset, "root", None)
    if root is None:
        return
    manifest_path = Path(root) / "meta/linker/training_view.json"
    if not manifest_path.exists():
        return
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot validate RECAP dataset manifest: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid RECAP dataset manifest: {manifest_path}")
    if manifest.get("rl_compatible") is False or manifest.get("schema") == "linker_bc_training_v1":
        raise ValueError(
            "RECAP requires complete RL episodes with real terminal outcomes; "
            "this Linker BC training view contains filtered segments and is not RL-compatible. "
            "Use an episodic RL dataset instead of overriding default_success."
        )


def normalize_episode_success_label(label: str | None) -> str | None:
    """Normalize a user-provided episode label to canonical lowercase values."""
    if label is None:
        return None
    if not isinstance(label, str):
        raise ValueError("Episode outcome must be the string success or failure.")
    normalized = label.strip().lower()
    if normalized not in VALID_EPISODE_SUCCESS_LABELS:
        raise ValueError(
            f"`episode_success` must be one of {sorted(VALID_EPISODE_SUCCESS_LABELS)}, got '{label}'."
        )
    return normalized


def resolve_episode_success_label(
    explicit_label: str | None,
    default_label: str | None = None,
    require_label: bool = False,
) -> str | None:
    """Resolve the final episode-success label from explicit and default values."""
    explicit = normalize_episode_success_label(explicit_label)
    if explicit is not None:
        return explicit

    default = normalize_episode_success_label(default_label)
    if default is not None:
        return default

    if require_label:
        raise ValueError(
            "Missing episode outcome label. Supply episode_success metadata or an explicit default_success."
        )
    return None
