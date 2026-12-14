"""Derive immutable RPC metadata from an already verified training checkpoint.

Weights are shared; processor state and training metadata are copied byte for byte.
Only explicit deployment configuration overrides are applied. No model or hardware
is imported by this module, and existing caches are validated rather than re-signed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from linker_lerobot.hardware_contract import (
    CHECKPOINT_FILE,
    load_checkpoint_contract,
    read_json,
    write_checkpoint_contract,
)

RPC_EXPORT_SCHEMA = "linker_rpc_checkpoint_export_v1"
PROCESSOR_FILES = ("policy_preprocessor.json", "policy_postprocessor.json")
STEP_CLASSES = {
    "lerobot.processor.device_processor.DeviceProcessorStep": "device_processor",
    "lerobot.processor.tokenizer_processor.TokenizerProcessorStep": "tokenizer_processor",
}


def verified_source_contract(model: Path) -> tuple[dict | None, str | None]:
    """Verify a source binding before any processor loading or cache mutation.

    A missing binding denotes a legacy model. A present but unreadable binding
    cannot silently downgrade the source to that legacy path.
    """
    path = Path(model) / CHECKPOINT_FILE
    if not path.exists() and not path.is_symlink():
        return None, None
    if not path.is_file():
        raise ValueError("Source checkpoint hardware contract is not a readable file")
    raw = path.read_bytes()
    contract = load_checkpoint_contract(model)
    if contract != json.loads(raw) or path.read_bytes() != raw:
        raise ValueError("Source checkpoint hardware contract changed during validation")
    _source_metadata(Path(model), contract["checkpoint_bindings"])
    return contract, hashlib.sha256(raw).hexdigest()


def _bound_json(model: Path, name: str, bindings: dict) -> dict:
    if name not in bindings:
        raise ValueError(f"Source checkpoint does not bind required RPC metadata: {name}")
    raw = (model / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != bindings[name]:
        raise ValueError(f"Source checkpoint changed during RPC export: {name}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"RPC metadata must be an object: {name}")
    return value


def _overrides(cfg, tokenizer: Path) -> dict:
    config = {
        "device": cfg.device,
        "dtype": cfg.dtype,
        "compile_model": cfg.compile_model,
        "gradient_checkpointing": False,
        "native_alignment": getattr(cfg, "native_alignment", True),
    }
    if getattr(cfg, "num_inference_steps", None) is not None:
        config["num_inference_steps"] = cfg.num_inference_steps
    return {
        "config": config,
        "processor_device": "cpu",
        "tokenizer_name": str(tokenizer),
        # These same fixed safety upgrades are applied by the PI05 processor loader.
        "reject_overflow": True,
        "truncation": False,
    }


def _source_metadata(model: Path, bindings: dict) -> dict[str, dict]:
    """Reject unbound state references before a processor can open them."""
    result = {name: _bound_json(model, name, bindings) for name in ("config.json", *PROCESSOR_FILES)}
    for name in PROCESSOR_FILES:
        steps = result[name].get("steps")
        if not isinstance(steps, list) or any(not isinstance(step, dict) for step in steps):
            raise ValueError(f"Invalid RPC processor steps: {name}")
        for step in steps:
            state = step.get("state_file")
            if state is not None and (
                not isinstance(state, str)
                or Path(state).name != state
                or state not in bindings
                or state == "model.safetensors"
            ):
                raise ValueError(f"Source checkpoint does not bind processor state: {state}")
    return result


def _export_metadata(model: Path, bindings: dict, overrides: dict) -> dict[str, dict]:
    """Patch verified JSON only; do not reserialize or replace normalization tensors."""
    result = _source_metadata(model, bindings)
    result["config.json"].update(overrides["config"])
    for name in PROCESSOR_FILES:
        for step in result[name]["steps"]:
            kind = step.get("registry_name") or STEP_CLASSES.get(step.get("class"))
            if kind not in {"device_processor", "tokenizer_processor"}:
                continue
            options = step.setdefault("config", {})
            if not isinstance(options, dict):
                raise ValueError(f"Invalid processor configuration: {name}")
            if kind == "device_processor":
                options["device"] = overrides["processor_device"]
            elif name == "policy_preprocessor.json":
                options.update(
                    tokenizer_name=overrides["tokenizer_name"],
                    reject_overflow=True,
                    truncation=False,
                )
    return result


def _check_source_identity(model: Path, source_digest: str) -> None:
    if hashlib.sha256((model / CHECKPOINT_FILE).read_bytes()).hexdigest() != source_digest:
        raise ValueError("Source checkpoint hardware contract changed during RPC export")


def _camera_order(config: dict) -> list[str]:
    # PI05 concatenates visual tokens in input_features insertion order.
    features = config.get("input_features") or {}
    return [key for key, feature in features.items() if feature["type"] == "VISUAL"]


def _validate_export(destination: Path, model: Path, source: dict, metadata: dict, lineage: dict) -> None:
    """Check both physical files and provenance; never bless an altered cached binding."""
    if destination.is_symlink() or not destination.is_dir():
        raise ValueError("RPC checkpoint cache must be a directory, not a symbolic link")
    if (destination / CHECKPOINT_FILE).is_symlink():
        raise ValueError("RPC checkpoint cache hardware contract must be a regular file")
    exported = load_checkpoint_contract(destination)
    if exported is None:
        raise ValueError("RPC checkpoint cache is incomplete: missing hardware contract")
    expected = copy.deepcopy(source)
    expected.pop("checkpoint_bindings")
    expected["rpc_export"] = lineage
    actual = {key: value for key, value in exported.items() if key != "checkpoint_bindings"}
    if actual != expected:
        raise ValueError("RPC checkpoint cache provenance differs from the verified source")
    bindings = exported["checkpoint_bindings"]
    if set(bindings) != set(source["checkpoint_bindings"]):
        raise ValueError("RPC checkpoint cache file set differs from the verified source")
    weights = destination / "model.safetensors"
    if not weights.is_symlink() or weights.resolve() != (model / "model.safetensors").resolve():
        raise ValueError("RPC checkpoint cache weights do not reference the selected source")
    for name, original_hash in source["checkpoint_bindings"].items():
        path = destination / name
        if name != "model.safetensors" and path.is_symlink():
            raise ValueError(f"RPC checkpoint metadata must be a regular file: {name}")
        if name in metadata:
            saved = read_json(path)
            if saved != metadata[name]:
                raise ValueError(f"RPC checkpoint cache has unexpected deployment changes: {name}")
            if name == "config.json" and _camera_order(saved) != _camera_order(metadata[name]):
                raise ValueError("RPC checkpoint camera order differs from the training checkpoint")
        elif bindings[name] != original_hash:
            raise ValueError(f"RPC export changed a bound training file: {name}")


def export_bound_checkpoint(
    cfg, model: Path, tokenizer: Path, hashes: dict, source: dict, source_digest: str, *, cache_root: Path
) -> Path:
    """Publish an atomic, traceable RPC derivative or validate an existing derivative.

    ``source`` must come from :func:`verified_source_contract`. Source semantics,
    training statistics and dataset bindings are retained, while checkpoint file
    bindings are computed for the actual exported files. A per-key lock serializes
    writers; failed staging never publishes a usable destination.
    """
    from filelock import FileLock

    model = Path(model).resolve()
    tokenizer = Path(tokenizer)
    overrides = _overrides(cfg, tokenizer)
    metadata = _export_metadata(model, source["checkpoint_bindings"], overrides)
    lineage = {
        "schema": RPC_EXPORT_SCHEMA,
        "source_contract_sha256": source_digest,
        "source_checkpoint_bindings": copy.deepcopy(source["checkpoint_bindings"]),
        "overrides": overrides,
    }
    # The source path separates identical relocated models whose shared weight
    # links have different lifetimes. It is hashed, not stored in the contract.
    identity = [RPC_EXPORT_SCHEMA, source_digest, str(model), overrides, hashes]
    cameras = _camera_order(metadata["config.json"])
    if cameras != sorted(cameras):
        # Earlier exports sorted all JSON keys. Only those with reordered camera slots need a new cache.
        identity.append(cameras)
    signature = json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    cache_root.mkdir(parents=True, exist_ok=True)
    destination = cache_root / hashlib.sha256(signature).hexdigest()[:16]
    with FileLock(str(destination) + ".lock"):
        if destination.exists() or destination.is_symlink():
            _validate_export(destination, model, source, metadata, lineage)
            _check_source_identity(model, source_digest)
            return destination
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=cache_root) as temporary:
            staging = Path(temporary)
            for name in source["checkpoint_bindings"]:
                if name == "model.safetensors":
                    (staging / name).symlink_to((model / name).resolve(strict=True))
                else:
                    shutil.copyfile(model / name, staging / name)
            for name, value in metadata.items():
                (staging / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
            derived = copy.deepcopy(source)
            derived["rpc_export"] = lineage
            write_checkpoint_contract(staging, derived)
            _validate_export(staging, model, source, metadata, lineage)
            # Refuse a concurrent source-contract rewrite even if the emitted files
            # happen to retain the same hashes. The recorded parent must be exact.
            _check_source_identity(model, source_digest)
            staging.rename(destination)
    return destination
