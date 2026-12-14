#!/usr/bin/env bash
# Minimal offline SLA run. Set RTC_DELAY or RECAP_LABELS only for the corresponding experiment.
set -euo pipefail

: "${DATASET_ROOT:?Set DATASET_ROOT to the local LeRobot v3 dataset}"
: "${DATASET_ID:?Set DATASET_ID to the repo ID used to generate the cache}"
: "${STUDENT:?Set STUDENT to the converted SLA or PI05 checkpoint directory}"
: "${TOKENIZER:?Set TOKENIZER to the local PaliGemma tokenizer directory}"
: "${SLA_CACHE:?Set SLA_CACHE to the directory produced by cache_sla.py}"

extra=()
if [[ -n "${SLA_CACHE_SHA256:-}" ]]; then
    extra+=("--dataset.sla_cache_sha256=$SLA_CACHE_SHA256")
fi
recap=false
if [[ -n "${RECAP_LABELS:-}" ]]; then
    recap=true
    extra+=("--dataset.recap_sidecar=$RECAP_LABELS")
fi
exec "${PYTHON:-python}" -m lerobot.scripts.lerobot_train \
    --dataset.repo_id="$DATASET_ID" --dataset.root="$DATASET_ROOT" \
    --dataset.video_backend=pyav --dataset.sla_cache="$SLA_CACHE" \
    --policy.type=sla_pi05 --policy.training_initialization_path="$STUDENT" \
    --policy.tokenizer_name="$TOKENIZER" --policy.align_loss_coeff=0.5 \
    --policy.rtc_training_max_delay="${RTC_DELAY:-0}" --policy.recap_enabled="$recap" \
    --policy.dtype=bfloat16 --policy.gradient_checkpointing=true --policy.push_to_hub=false \
    --batch_size=1 --steps=30000 --job_name=sla_pi05 "${extra[@]}" "$@"
