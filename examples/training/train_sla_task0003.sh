#!/usr/bin/env bash
# Train SLA on the labeled TASK-0003 episodes and the 26 measured joint positions.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
assets_root="${ALIGNMENT_ROOT:-$(dirname -- "$repo_root")}"
data_root="${DATASET_ROOT:-$assets_root/data_o6/recap-TASK-0003-value-384-20261119}"
sidecar="${RECAP_LABELS:-$data_root/recap_labels}"
python_bin="${PYTHON:-python}"

episodes="$("$python_bin" - "$sidecar/annotations.npz" <<'PY'
import json
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as labels:
    print(json.dumps(np.unique(labels["episode_index"]).tolist()))
PY
)"
state_indices="$("$python_bin" - "$data_root/meta/info.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as source:
    features = json.load(source)["features"]
state = features["observation.state"]["names"]
joints = features["action"]["names"]
if len(set(joints)) != 26 or len(joints) != 26 or not all(
    name.endswith(".pos") and state.count(name) == 1 for name in joints
):
    raise ValueError("Expected 26 unique joint position names shared by action and observation.state")
print(json.dumps([state.index(joint) for joint in joints]))
PY
)"

export PYTHONPATH="$repo_root/src:$assets_root/Spatial-Forcing/SLA/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -m lerobot.scripts.lerobot_train \
    --dataset.root="$data_root" --dataset.repo_id=linker/recap-TASK-0003-value-384-20261119 \
    --dataset.episodes="$episodes" --dataset.recap_sidecar="$sidecar" --dataset.video_backend=pyav \
    --policy.type=sla_pi05 --policy.training_initialization_path="$assets_root/checkpoints/sla_base_lerobot" \
    --policy.vggt_weight_path="$assets_root/checkpoints/omnivggt" \
    --policy.tokenizer_name="$assets_root/assets/paligemma-tokenizer" --policy.tokenizer_max_length=200 \
    --policy.state_indices="$state_indices" --policy.recap_enabled=true \
    --policy.chunk_size=50 --policy.n_action_steps=50 --policy.rtc_training_max_delay=8 \
    --policy.dtype=bfloat16 --policy.gradient_checkpointing=true --policy.push_to_hub=false \
    --batch_size=1 --steps=30000 --job_name=sla_task0003_rtc_recap "$@"
