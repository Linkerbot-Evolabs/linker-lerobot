"""A bound training checkpoint stays bound through the actual RPC metadata export.

Only tokenizer loading is replaced. Configs, processors, normalization tensors,
contracts and export/prepare code are real; dummy model bytes are never loaded.
"""

import copy
import hashlib
import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import grpc
import numpy as np
import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.sla_pi05.configuration_sla_pi05 import SLAPI05Config
from lerobot.transport import services_pb2 as pb, services_pb2_grpc as rpc
from linker_lerobot.hardware_contract import (
    CHECKPOINT_FILE,
    assert_matching,
    attach_training_contract,
    load_checkpoint_contract,
    load_dataset_contract,
    write_checkpoint_contract,
    write_dataset_contract,
)
from linker_lerobot.policy_checkpoint import load_config
from linker_lerobot.recording.policy import PolicyConfig, PolicyContract, RpcPredictor
from linker_lerobot.robots import LinkerArmHandRobot
from linker_lerobot.scripts import pi05_service
from linker_lerobot.scripts.pi05_inference import MODEL_FILES, processor_state_files, read_settings
from linker_lerobot.scripts.policy_session import capture_preset, read_config, robot_config

ROOT = Path(__file__).resolve().parents[2]


def _files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _tamper(path):
    """Keep JSON parseable so rejection must come from identity checks, not syntax."""
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        if path.name == "config.json":
            value["num_inference_steps"] = value.get("num_inference_steps", 1) + 1
        elif path.name == CHECKPOINT_FILE:
            value["training"]["untrusted_cache_revision"] = "changed"
        else:
            value["name"] = "tampered-processor"
        changed = (json.dumps(value, indent=2) + "\n").encode()
    else:
        changed = path.read_bytes() + b"changed"
    path.write_bytes(changed)
    return changed


@pytest.fixture
def bound_export(tmp_path, monkeypatch, request):
    config_class, cameras = getattr(request, "param", (PI05Config, ("head",)))
    image_keys = [f"observation.images.{name}" for name in cameras]

    def forbidden(*args, **kwargs):
        raise AssertionError("Metadata export must not connect hardware or initialize CUDA")

    monkeypatch.setattr(LinkerArmHandRobot, "connect", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(
        "lerobot.processor.tokenizer_processor.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(pi05_service, "ROOT", tmp_path)
    preset = {
        "name": "rpc-contract-test",
        "robot": {
            "type": "linker_arm_hand",
            "arm": {"type": "mock", "n_joints": 2},
            "cameras": {name: {"type": "synthetic", "width": 8, "height": 8, "fps": 30} for name in cameras},
            "publish_descriptor": False,
            "publish_unified_joint_topics": False,
            "calibration_dir": str(tmp_path / "calibration"),
        },
        "fps": 30,
    }
    preset_path = tmp_path / "capture.json"
    preset_path.write_text(json.dumps(preset))
    template = {"capture_config": str(preset_path)}
    robot = LinkerArmHandRobot(robot_config(capture_preset(template)))
    names = list(robot.action_features)
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    info = {
        "fps": 30,
        "features": {
            "observation.state": {"shape": [2], "names": names},
            "action": {"shape": [2], "names": names},
            **{key: {"shape": [8, 8, 3]} for key in image_keys},
        },
    }
    stats = {name: {"q01": [-1.0, -1.0], "q99": [1.0, 1.0]} for name in ("observation.state", "action")}
    (dataset / "meta/info.json").write_text(json.dumps(info))
    (dataset / "meta/stats.json").write_text(json.dumps(stats))
    write_dataset_contract(dataset, robot.build_descriptor())
    model = tmp_path / "trained"
    model.mkdir()
    config = config_class(
        device="cpu",
        dtype="float32",
        native_alignment=config_class is SLAPI05Config,
        chunk_size=5,
        n_action_steps=5,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (2,)),
            **{key: PolicyFeature(FeatureType.VISUAL, (3, 8, 8)) for key in image_keys},
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        tokenizer_name="fixture/training-tokenizer",
    )
    config.save_pretrained(model)
    (model / "model.safetensors").write_bytes(b"fixture weights: linked but never loaded")
    (model / "train_config.json").write_text('{"fixture": "training"}')
    pre, post = make_pre_post_processors(config, dataset_stats=stats)
    pre.save_pretrained(model, config_filename="policy_preprocessor.json")
    post.save_pretrained(model, config_filename="policy_postprocessor.json")
    policy = SimpleNamespace()
    attach_training_contract(policy, SimpleNamespace(meta=SimpleNamespace(root=dataset, stats=stats)))
    write_checkpoint_contract(model, policy._hardware_contract)
    cfg = read_settings(ROOT / "configs/policies/pi05/inference.json")
    cfg.device, cfg.dtype, cfg.compile_model = "cpu", "float32", False
    cfg.native_alignment = config.native_alignment
    cfg.num_inference_steps = 3
    cfg.dataset_root = str(dataset)
    cfg.checkpoint_path = str(model)
    cfg.service_fps = 30
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    cfg.tokenizer_path = str(tokenizer)
    pcfg = PolicyConfig(
        backend="rpc",
        checkpoint=str(model),
        dataset_info=str(dataset / "meta/info.json"),
        device="cpu",
        dtype="float32",
        chunk_steps=5,
        task="fixture task",
    )
    template["policy"] = asdict(pcfg)
    session_path = tmp_path / "session.json"
    session_path.write_text(json.dumps(template))
    cfg.session_config = str(session_path)
    hashes = {
        "model/" + name: hashlib.sha256((model / name).read_bytes()).hexdigest()
        for name in (*MODEL_FILES, *processor_state_files(model))
    }
    samples = {
        "observation.state": np.zeros((1, 2), np.float32),
        **{key: np.zeros((1, 3, 8, 8), np.float32) for key in image_keys},
        "task": np.asarray(["fixture task"]),
    }
    return SimpleNamespace(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        hashes=hashes,
        samples=samples,
        dataset=dataset,
        robot=robot,
        original=_files(model),
        pcfg=pcfg,
    )


def _export(fixture):
    return pi05_service.export_checkpoint(fixture.cfg, fixture.model, fixture.tokenizer, fixture.hashes)


def _legacy_bound_cache(fixture, destination):
    lineage = load_checkpoint_contract(destination)["rpc_export"]
    identity = [
        lineage["schema"],
        lineage["source_contract_sha256"],
        str(fixture.model.resolve()),
        lineage["overrides"],
        fixture.hashes,
    ]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
    return destination.parent / key


def test_bound_export_preserves_training_semantics_and_validates_final_files(bound_export):
    fixture = bound_export
    original = load_checkpoint_contract(fixture.model)
    destination, config = _export(fixture)
    assert destination == _legacy_bound_cache(fixture, destination)
    exported = load_checkpoint_contract(destination)
    assert exported is not None
    assert_matching(exported, original, statistics=True)
    for key in ("semantics", "semantics_sha256", "training", "dataset_bindings"):
        assert exported[key] == original[key]
    assert exported["checkpoint_bindings"]["config.json"] != original["checkpoint_bindings"]["config.json"]
    assert exported["rpc_export"]["schema"] == "linker_rpc_checkpoint_export_v1"
    assert (
        exported["rpc_export"]["source_contract_sha256"]
        == hashlib.sha256((fixture.model / CHECKPOINT_FILE).read_bytes()).hexdigest()
    )
    assert exported["rpc_export"]["source_checkpoint_bindings"] == original["checkpoint_bindings"]
    for name in processor_state_files(fixture.model):
        assert (destination / name).read_bytes() == (fixture.model / name).read_bytes()
    assert (destination / "model.safetensors").is_symlink()
    assert (destination / "model.safetensors").resolve() == fixture.model / "model.safetensors"
    assert _files(fixture.model) == fixture.original
    policy = copy.deepcopy(fixture.pcfg)
    policy.checkpoint = str(destination)
    PolicyContract.build(policy, fixture.robot, 30).validate_checkpoint(config, policy)
    loaded, pre, post = pi05_service.load_processors(
        fixture.cfg, destination, fixture.tokenizer, device="cpu"
    )
    assert loaded.num_inference_steps == 3
    assert pre.steps and post.steps


@pytest.mark.parametrize(
    "bound_export",
    [(PI05Config, ("wrist", "base")), (SLAPI05Config, ("wrist", "base"))],
    indirect=True,
    ids=["pi05", "sla_pi05"],
)
def test_bound_export_preserves_camera_order_and_replaces_sorted_cache(bound_export):
    fixture = bound_export
    trained_order = ["observation.images.wrist", "observation.images.base"]
    assert list(load_config(fixture.model).image_features) == trained_order

    destination, _ = _export(fixture)
    legacy = _legacy_bound_cache(fixture, destination)
    assert destination != legacy
    destination.rename(legacy)
    # Recreate the fully bound older export, including its alphabetically serialized config.
    legacy_contract = load_checkpoint_contract(legacy)
    path = legacy / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()), sort_keys=True))
    write_checkpoint_contract(legacy, legacy_contract)
    legacy_bytes = _files(legacy)
    assert list(load_config(legacy).image_features) == sorted(trained_order)

    rebuilt, _ = _export(fixture)
    assert rebuilt == destination
    assert list(load_config(rebuilt).image_features) == trained_order
    assert _export(fixture)[0] == rebuilt
    assert _files(legacy) == legacy_bytes

    # Even a recomputed binding must not make a camera permutation equivalent.
    contract = load_checkpoint_contract(rebuilt)
    path = rebuilt / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()), sort_keys=True))
    write_checkpoint_contract(rebuilt, contract)
    with pytest.raises(ValueError, match="camera order"):
        _export(fixture)


def test_copying_original_contract_into_rewritten_export_is_rejected(bound_export):
    destination, _ = _export(bound_export)
    (destination / CHECKPOINT_FILE).write_bytes((bound_export.model / CHECKPOINT_FILE).read_bytes())
    with pytest.raises(ValueError):
        load_checkpoint_contract(destination)


@pytest.mark.parametrize("name", ["config.json", "policy_preprocessor.json", "model.safetensors"])
def test_tampered_bound_source_is_rejected_before_export(bound_export, name):
    target = bound_export.model / name
    _tamper(target)
    with pytest.raises(ValueError):
        _export(bound_export)


@pytest.mark.parametrize("name", ["config.json", "policy_preprocessor.json", CHECKPOINT_FILE])
def test_tampered_existing_export_is_rejected_and_not_silently_repaired(bound_export, name):
    destination, _ = _export(bound_export)
    target = destination / name
    changed = _tamper(target)
    with pytest.raises(ValueError):
        _export(bound_export)
    assert target.read_bytes() == changed


def test_bound_cache_cannot_silently_lose_its_contract(bound_export):
    destination, _ = _export(bound_export)
    contract = destination / CHECKPOINT_FILE
    contract.unlink()
    with pytest.raises(ValueError):
        _export(bound_export)
    assert not contract.exists()


def test_cached_weight_link_cannot_change_to_another_source(bound_export, tmp_path):
    destination, _ = _export(bound_export)
    foreign = tmp_path / "foreign-weights.safetensors"
    foreign.write_bytes(b"different fixture bytes")
    weights = destination / "model.safetensors"
    weights.unlink()
    weights.symlink_to(foreign)
    with pytest.raises(ValueError):
        _export(bound_export)
    assert weights.resolve() == foreign


def test_source_contract_revision_participates_in_cache_identity(bound_export):
    first, _ = _export(bound_export)
    source = bound_export.model / CHECKPOINT_FILE
    value = json.loads(source.read_text())
    value["training"]["review_revision"] = "fixture-second-review"
    source.write_text(json.dumps(value, indent=2) + "\n")
    assert load_checkpoint_contract(bound_export.model) is not None
    second, _ = _export(bound_export)
    assert first != second
    assert load_checkpoint_contract(second)["training"]["review_revision"] == "fixture-second-review"


def test_failed_cache_publication_leaves_no_partial_directory(bound_export, monkeypatch):
    cache_root = bound_export.model.parent / ".cache/pi05/checkpoints"

    def failing_publish(original):
        def invoke(source, destination, *args, **kwargs):
            if Path(source).is_dir() and Path(destination).parent == cache_root:
                raise OSError("injected cache publication failure")
            return original(source, destination, *args, **kwargs)

        return invoke

    monkeypatch.setattr(os, "rename", failing_publish(os.rename))
    monkeypatch.setattr(os, "replace", failing_publish(os.replace))
    with pytest.raises(OSError, match="injected cache publication failure"):
        _export(bound_export)
    assert not [p for p in cache_root.iterdir() if p.is_dir()]
    assert _files(bound_export.model) == bound_export.original


def test_unbound_source_stays_unbound(bound_export):
    (bound_export.model / CHECKPOINT_FILE).unlink()
    destination, _ = _export(bound_export)
    assert load_checkpoint_contract(destination) is None
    assert not (destination / CHECKPOINT_FILE).exists()


def test_bound_export_uses_new_cache_and_leaves_legacy_export_untouched(bound_export):
    fixture = bound_export
    source_contract = fixture.model / CHECKPOINT_FILE
    original_contract = source_contract.read_bytes()
    source_contract.unlink()
    legacy, _ = _export(fixture)
    legacy_before = _files(legacy)
    assert not (legacy / CHECKPOINT_FILE).exists()
    source_contract.write_bytes(original_contract)
    derived, _ = _export(fixture)
    assert derived != legacy
    assert load_checkpoint_contract(derived) is not None
    assert _files(legacy) == legacy_before
    assert _files(fixture.model) == fixture.original


def test_unbound_export_rejects_a_cached_hardware_contract_without_rewriting(bound_export):
    fixture = bound_export
    (fixture.model / CHECKPOINT_FILE).unlink()
    destination, _ = _export(fixture)
    (destination / CHECKPOINT_FILE).write_bytes(fixture.original[CHECKPOINT_FILE])
    before = _files(destination)
    with pytest.raises(ValueError):
        _export(fixture)
    assert _files(destination) == before


def test_cached_export_rechecks_source_contract_before_return(bound_export, monkeypatch):
    from linker_lerobot import rpc_checkpoint

    _export(bound_export)
    original_validate = rpc_checkpoint._validate_export

    def rewrite_parent(*args, **kwargs):
        original_validate(*args, **kwargs)
        path = bound_export.model / CHECKPOINT_FILE
        value = json.loads(path.read_text())
        value["training"]["concurrent_review"] = "changed-after-cache-validation"
        path.write_text(json.dumps(value))

    monkeypatch.setattr(rpc_checkpoint, "_validate_export", rewrite_parent)
    with pytest.raises(ValueError, match="changed"):
        _export(bound_export)


def test_unbound_processor_state_reference_fails_before_processor_loading(bound_export, monkeypatch):
    fixture = bound_export
    contract = load_checkpoint_contract(fixture.model)
    path = fixture.model / "policy_preprocessor.json"
    processor = json.loads(path.read_text())
    stateful = next(step for step in processor["steps"] if step.get("state_file"))
    stateful["state_file"] = "unbound-normalization.safetensors"
    (fixture.model / stateful["state_file"]).write_bytes(b"must never be read")
    path.write_text(json.dumps(processor))
    write_checkpoint_contract(fixture.model, contract)
    assert load_checkpoint_contract(fixture.model) is not None
    monkeypatch.setattr(
        pi05_service,
        "load_processors",
        lambda *args, **kwargs: pytest.fail("unbound state was opened before metadata preflight"),
    )
    with pytest.raises(ValueError):
        _export(fixture)


def test_broken_source_contract_symlink_does_not_downgrade_to_legacy(bound_export, monkeypatch):
    fixture = bound_export
    path = fixture.model / CHECKPOINT_FILE
    path.unlink()
    path.symlink_to(fixture.model / "missing-contract.json")
    monkeypatch.setattr(
        pi05_service,
        "load_processors",
        lambda *args, **kwargs: pytest.fail("invalid binding was treated as a legacy unbound model"),
    )
    with pytest.raises(ValueError):
        _export(fixture)


class _Handshake(rpc.AsyncInferenceServicer):
    def __init__(self):
        self.ready_calls = 0
        self.setups = []

    def Ready(self, request, context):  # noqa: N802 - gRPC wire method
        self.ready_calls += 1
        return pb.Empty()

    def SendPolicyInstructions(self, request, context):  # noqa: N802 - gRPC wire method
        self.setups.append(pickle.loads(request.data))  # nosec - local fixture only
        return pb.Empty()


def test_actual_prepare_policy_setup_and_rpc_handshake_use_bound_export(bound_export):
    fixture = bound_export
    service = _Handshake()
    executor = ThreadPoolExecutor(max_workers=2)
    server = grpc.server(executor)
    rpc.add_AsyncInferenceServicer_to_server(service, server)
    port = server.add_insecure_port("127.0.0.1:0")
    assert port
    fixture.cfg.service_port = port
    server.start()
    predictor = None
    try:
        resolved, service_path = pi05_service.prepare_session_config(
            fixture.cfg, fixture.model, fixture.tokenizer, fixture.samples, fixture.hashes
        )
        session = read_config(resolved)
        policy = PolicyConfig(**session["policy"])
        destination = Path(policy.checkpoint)
        assert destination != fixture.model
        assert load_checkpoint_contract(destination) is not None
        config = load_config(destination)
        setup = pi05_service.policy_setup(fixture.cfg, destination, config, fixture.samples)
        assert setup.pretrained_name_or_path == str(destination)
        assert json.loads(service_path.read_text())["session_config"] == str(resolved)
        contract = PolicyContract.build(policy, fixture.robot, 30)
        predictor = RpcPredictor(policy, contract, fixture.robot)
        assert service.ready_calls == 1 and len(service.setups) == 1
        assert service.setups[0].pretrained_name_or_path == str(destination)
        assert_matching(
            load_checkpoint_contract(destination), load_dataset_contract(fixture.dataset), statistics=True
        )
        assert _files(fixture.model) == fixture.original
    finally:
        if predictor is not None:
            predictor.close()
        server.stop(0).wait()
        executor.shutdown(wait=True)


@pytest.mark.parametrize("name", ["config.json", "model.safetensors"])
def test_legacy_cache_rejects_redirected_files_before_writing_source(bound_export, name, tmp_path):
    fixture = bound_export
    (fixture.model / CHECKPOINT_FILE).unlink()
    destination, _ = _export(fixture)
    redirected = destination / name
    redirected.unlink()
    if name == "config.json":
        redirected.symlink_to(fixture.model / name)
    else:
        foreign = tmp_path / "other-model.safetensors"
        foreign.write_bytes((fixture.model / name).read_bytes())
        redirected.symlink_to(foreign)
    before = _files(fixture.model)
    with pytest.raises(ValueError):
        _export(fixture)
    assert _files(fixture.model) == before
