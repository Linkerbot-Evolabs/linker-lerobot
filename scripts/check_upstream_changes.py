#!/usr/bin/env python3
"""Generate or check the pinned LeRobot source-difference inventory without fetching blobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = Path("provenance/upstream-changes.json")
BASELINE = "7e241bd630a3719a56157a497ce5d08f244784f1"
GROUPS = {
    "recap": (
        "Retain optional Evo-RL RECAP value learning, validated dataset sidecars and PI05 advantage conditioning.",
        [
            "tests/value",
            "tests/datasets/test_recap.py",
            "tests/datasets/test_recap_loading.py",
            "tests/processor/test_recap_processor.py",
            "tests/linker/test_recap_pi05_alignment.py",
            "tests/gpu/test_recap_pi05_cuda.py",
            "tests/gpu/test_recap_value_cuda.py",
        ],
        "Standalone value models, sidecar dataset overlay and serialized processor step; preserve the aligned PI05 core and keep conditioning opt-in.",
    ),
    "training_integration": (
        "Preserve training/resume hardware bindings, checkpoint selection and training-state integration.",
        [
            "tests/linker/test_training_hooks.py",
            "tests/linker/test_hardware_contract.py",
            "tests/linker/test_pi05_training_checkpoint_metrics.py",
            "tests/linker/test_pi05_training_resume.py",
        ],
        "Required lerobot.training_hooks/default provider; retain core checkpoint orchestration until upstream exposes equivalent hooks.",
    ),
    "runtime_identity": (
        "Keep fork package identity and the pinned source baseline explicit.",
        ["tests/linker/test_source_provenance.py", "tests/scripts/test_public_install.py"],
        "Distribution metadata and shared version constants; keep project, upstream and dataset versions separate.",
    ),
    "async_inference": (
        "Retain RTC negotiation, ordered model execution, timing and optional deployment diagnostics.",
        [
            "tests/async_inference/test_policy_server.py",
            "tests/linker/test_pi05_service.py",
            "tests/linker/test_policy_diagnostics.py",
        ],
        "Inject TelemetrySink for diagnostics; keep protocol/model-worker changes explicit until upstream supplies equivalent service hooks.",
    ),
    "sla_pi05": (
        "Integrate Spatial Forcing supervision and its teacher and processors with the aligned PI05 backbone.",
        [
            "tests/linker/test_sla_pi05_jax.py",
            "tests/linker/test_sla_pi05_policy.py",
            "tests/linker/test_sla_pi05_preprocessing.py",
            "tests/linker/test_sla_pi05_resume.py",
            "tests/linker/test_sla_cache.py",
        ],
        "Registered SLA policy, preprocessing and training-only feature extraction.",
    ),
    "pi05_model": (
        "Retain hardware capacity, PI05 training/inference alignment and trained or guided RTC execution.",
        [
            "tests/linker/test_pi05_native_alignment.py",
            "tests/linker/test_pi05_training_resume.py",
            "tests/linker/test_policy_rtc.py",
        ],
        "Policy configuration/implementation extension; native tensor and checkpoint behavior remains a reviewed fork patch.",
    ),
    "rtc_protocol": (
        "Retain the versioned RTC request protocol, session state and warmup/negotiation behavior.",
        [
            "tests/linker/test_policy_rtc.py",
            "tests/linker/test_trained_rtc_deployment.py",
            "tests/linker/test_pi05_service.py",
        ],
        "Versioned RTC protocol and service interfaces; synchronize client and server changes together.",
    ),
    "dataset_media": (
        "Retain fork dataset recording, statistics, image/video handling and conversion compatibility.",
        [
            "tests/datasets",
            "tests/linker/test_mcap_roundtrip.py",
            "tests/linker/test_capture_pipeline.py",
            "tests/linker/test_streaming_video.py",
        ],
        "Use the Linker dataset adapter for new compatibility code; existing internal writer changes remain explicit fork patches.",
    ),
    "rl_vine": (
        "Retain existing VINE/TD3 and RL environment, replay, preprocessing and online workflow integration.",
        [
            "tests/policies/test_vine_policy.py",
        ],
        "Policy/environment registration and standalone RL tools; do not change legacy algorithms during architecture extraction.",
    ),
    "processor_kinematics": (
        "Retain processor, tokenizer and kinematics adaptations used by training and hardware workflows.",
        ["tests/processor", "tests/linker/test_kinematics.py", "tests/linker/test_tokenizer_mirror.py"],
        "Processor-step and kinematics interfaces; move application-specific behavior into registered steps when equivalent.",
    ),
    "devices_cli": (
        "Retain device discovery, controller compatibility and collection/replay command integration.",
        [
            "tests/linker/test_backend_contracts.py",
            "tests/linker/test_software_camera_discovery.py",
            "tests/linker/test_teleops.py",
            "tests/scripts/test_teleop_station.py",
        ],
        "Robot/Teleoperator/Camera subclasses and discovery shims; retain old commands and config identifiers.",
    ),
    "policy_registry": (
        "Retain policy availability, factory and pretrained loading integration for the fork's supported models.",
        ["tests/policies", "tests/linker/test_pi05_training_resume.py"],
        "Policy configuration registry and pretrained model interfaces; keep factory additions separate from model algorithms.",
    ),
    "documentation": (
        "Retain fork documentation and command/path adaptations alongside upstream attribution.",
        ["scripts/check_docs.py", "scripts/check_standalone.py"],
        "Local documentation and compatibility entrypoints; no runtime algorithm extension is required.",
    ),
    "shared_runtime": (
        "Retain shared runtime, transport and transition helpers required by existing integration workflows.",
        ["tests/utils", "tests/async_inference", "tests/linker/test_pipeline_regressions.py"],
        "Keep shared helpers framework-neutral; use injected services or processor interfaces for new Linker behavior.",
    ),
}


def category(path: str) -> str:
    """Assign the maintenance boundary, rather than claiming every patch is new work."""
    if path.startswith("src/lerobot/values/") or path in {
        "src/lerobot/configs/value.py",
        "src/lerobot/configs/value_eval.py",
        "src/lerobot/configs/value_reward.py",
        "src/lerobot/configs/value_train.py",
        "src/lerobot/datasets/recap.py",
        "src/lerobot/processor/recap_processor.py",
        "src/lerobot/rl/recap.py",
        "src/lerobot/scripts/lerobot_value_eval.py",
        "src/lerobot/scripts/lerobot_value_infer.py",
        "src/lerobot/scripts/lerobot_value_train.py",
    }:
        return "recap"
    if path.endswith((".md", ".mdx")):
        return "documentation"
    if path in {"src/lerobot/__version__.py", "src/lerobot/__init__.py"}:
        return "runtime_identity"
    if path in {
        "src/lerobot/scripts/lerobot_train.py",
        "src/lerobot/configs/train.py",
        "src/lerobot/utils/train_utils.py",
        "src/lerobot/common/train_utils.py",
        "src/lerobot/utils/training_hooks.py",
    }:
        return "training_integration"
    if "/async_inference/" in path or path == "src/lerobot/utils/telemetry.py":
        return "async_inference"
    if "/policies/sla_pi05/" in path:
        return "sla_pi05"
    if "/policies/pi05/" in path:
        return "pi05_model"
    if "/policies/rtc/" in path or path == "src/lerobot/rtc_protocol_version.py":
        return "rtc_protocol"
    if "/datasets/" in path:
        return "dataset_media"
    if any(part in path for part in ("/rl/", "/policies/vine/", "/policies/sac/", "/envs/")):
        return "rl_vine"
    if "/processor/" in path or "/model/" in path or "kinematic_processor" in path:
        return "processor_kinematics"
    if any(part in path for part in ("/robots/", "/teleoperators/", "/scripts/")):
        return "devices_cli"
    if "/policies/" in path:
        return "policy_registry"
    return "shared_runtime"


def blob_hash(data: bytes) -> str:
    """Compute Git's blob identity locally; upstream file contents need not be fetched."""
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data, usedforsecurity=False).hexdigest()


def read_baseline(checkout: Path) -> dict[str, str]:
    """Read only the pinned commit's tree from a caller-supplied upstream checkout."""
    raw = subprocess.check_output(
        ["git", "-C", str(checkout), "ls-tree", "-r", "-z", BASELINE, "--", "src/lerobot"]
    )
    result = {}
    for entry in raw.split(b"\0"):
        if entry:
            metadata, path = entry.split(b"\t", 1)
            mode, kind, digest = metadata.split()
            if kind != b"blob" or mode not in {b"100644", b"100755", b"120000"}:
                raise ValueError(f"Unexpected baseline tree entry: {path.decode()}")
            result[path.decode()] = digest.decode()
    if not result:
        raise ValueError("The pinned baseline has no src/lerobot tree")
    return result


def current_files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): str(path.readlink()).encode()
        if path.is_symlink()
        else path.read_bytes()
        for path in sorted((root / "src/lerobot").rglob("*"))
        if (path.is_file() or path.is_symlink())
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    }


def build_inventory(root: Path, baseline_files: dict[str, str]) -> dict:
    current = current_files(root)
    changes = []
    for path in sorted(baseline_files.keys() | current.keys()):
        data = current.get(path)
        baseline_blob = baseline_files.get(path)
        if data is not None and blob_hash(data) == baseline_blob:
            continue
        group = category(path)
        reason, tests, extension = GROUPS[group]
        changes.append(
            {
                "path": path,
                "status": "added" if baseline_blob is None else "removed" if data is None else "modified",
                "baseline_blob_sha1": baseline_blob,
                "current_sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
                "category": group,
                "reason": reason,
                "regression_tests": tests,
                "extension_point": extension,
            }
        )
    return {
        "schema": "linker_upstream_changes_v1",
        "description": "Source differences and maintenance boundaries, not a test execution or authorization report.",
        "baseline": {
            "repository": "https://github.com/huggingface/lerobot",
            "tag": "v0.6.1",
            "commit": BASELINE,
        },
        "scope": "src/lerobot",
        "baseline_files": dict(sorted(baseline_files.items())),
        "changes": changes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--refresh", action="store_true", help="Rewrite hashes and maintenance records")
    parser.add_argument(
        "--upstream-checkout", type=Path, help="Read the pinned baseline tree; no path is stored"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    path = root / INVENTORY
    stored = json.loads(path.read_text()) if path.is_file() else None
    if args.upstream_checkout:
        baseline_files = read_baseline(args.upstream_checkout)
    elif stored is not None and stored.get("baseline", {}).get("commit") == BASELINE:
        baseline_files = stored["baseline_files"]
    else:
        parser.error("Initialize with --refresh --upstream-checkout pointing to the pinned upstream clone")
    expected = build_inventory(root, baseline_files)
    if args.refresh:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(expected, indent=2, ensure_ascii=False) + "\n")
    elif stored != expected:
        print("Upstream difference inventory is stale; review changes and run --refresh.")
        return 1
    missing_tests = sorted(
        {
            test
            for change in expected["changes"]
            for test in change["regression_tests"]
            if not (root / test).exists()
        }
    )
    if missing_tests:
        print("Missing regression references: " + ", ".join(missing_tests))
        return 1
    print(
        f"Upstream inventory verified: {len(expected['baseline_files'])} baseline files, {len(expected['changes'])} differences."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
