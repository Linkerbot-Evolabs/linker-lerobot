"""Portable hardware/data/checkpoint contracts, independent of ROS and model libraries.

Bindings detect accidental substitution and incomplete metadata. They are not signatures
or proof that a user-authored description matches physical hardware.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
from pathlib import Path

SCHEMA = "linker_hardware_contract_v1"
DATASET_FILE = Path("meta/linker/hardware_contract.json")
CHECKPOINT_FILE = "hardware_contract.json"
ACTION_REPRESENTATIONS = {"joint_position": {"units": "rad", "absolute": True}}
DATASET_BINDINGS = ("meta/info.json", "meta/stats.json")
UNITS = {
    "joint_position": "rad",
    "joint_velocity": "rad/s",
    "joint_effort": "Nm",
    "hand_force": "raw",
    "gripper": "normalized_0_1",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=path.name + ".", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _names(value, label):
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(n, str) or not n for n in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{label} requires ordered unique names")
    return value


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_hardware(hardware):
    if not isinstance(hardware, dict) or not hardware.get("arms"):
        raise ValueError("Hardware identity is unknown; a model name and dimension are insufficient")
    sides = _names(hardware.get("sides"), "hardware sides")
    arms, hands = hardware["arms"], hardware.get("hands", {})
    if set(sides) - {"left", "right"} or set(arms) != set(sides) or set(hands) - set(sides):
        raise ValueError("Hardware sides and device groups disagree")
    names = []
    for side in sides:
        arm = arms[side]
        joints = _names(arm.get("joint_names"), f"{side} arm joints")
        if not arm.get("mock") and not _sha(arm.get("kinematics_sha256")):
            raise ValueError(f"{side}: real arm requires verified kinematics identity")
        names.extend(f"{side}_arm.{joint}.pos" for joint in joints)
        if side not in hands:
            continue
        hand = hands[side]
        if hand.get("side") != side or not hand.get("model") or hand.get("unit") != "rad":
            raise ValueError(f"{side}: hand mapping identity is incomplete")
        active = _names(hand.get("active_joint_names"), f"{side} active hand joints")
        controller = _names(hand.get("controller_joint_names"), f"{side} hand controller joints")
        if hand.get("active_dof") != len(active) or set(active) - set(controller):
            raise ValueError(f"{side}: active/controller hand mapping disagrees")
        if (
            not _sha(hand.get("mapping_sha256"))
            or digest({k: v for k, v in hand.items() if k != "mapping_sha256"}) != hand["mapping_sha256"]
        ):
            raise ValueError(f"{side}: hand mapping digest is invalid")
        names.extend(f"{side}_hand.{joint}.pos" for joint in active)
    return names


def hardware_contract_status(robot):
    """Keep legacy device interfaces readable without certifying unsupported semantics."""
    unsupported = []
    for side in robot.sides:
        config = robot.config.arm_for(side)
        kind = getattr(config, "type", "")
        if kind == "ros2_joint_trajectory" and getattr(config, "driver_kind", None) == "external":
            # New external JTC configurations must not downgrade missing requirements
            # to the legacy path, including when the other side is a legacy device.
            from linker_lerobot.robots.arm.external import validate_external_arm

            validate_external_arm(config)
            if not config.urdf_path or not config.ee_frame:
                raise ValueError("External hardware contracts require a verified URDF and TCP frame")
        if kind in {"so101_follower", "ros2_joint_state"}:
            unsupported.append({"side": side, "backend": kind, "reason": "unsupported_contract_backend"})
        elif kind != "mock" and not getattr(config, "urdf_path", None):
            unsupported.append({"side": side, "backend": kind, "reason": "unknown_kinematics"})
    if unsupported:
        return {"status": "unbound", "reason": "unsupported_contract", "devices": unsupported}
    return {"status": "supported", "schema": SCHEMA}


def hardware_from_robot(robot):
    """Capture-only adapter; unsupported legacy devices deliberately return no identity."""
    if hardware_contract_status(robot)["status"] == "unbound":
        return None
    arms, hands = {}, {}
    for side in robot.sides:
        cfg = robot.config.arm_for(side)
        urdf = getattr(cfg, "urdf_path", None)
        arms[side] = {
            "joint_names": list(robot.arms[side].joint_names),
            "kinematics_sha256": file_digest(urdf) if urdf else None,
            "base_frame": getattr(cfg, "base_frame", None),
            "tcp_frame": getattr(cfg, "ee_frame", None),
            "tcp_translation": getattr(cfg, "tcp_translation", None),
            "tcp_quaternion_xyzw": getattr(cfg, "tcp_quaternion_xyzw", None),
            "mock": getattr(cfg, "type", "") == "mock",
        }
        hand = robot.hands[side]
        if hand.joint_names:
            from linker_lerobot.robots.hand.joint_tables import manifest

            hands[side] = manifest(hand.model, side)
    return {"sides": list(robot.sides), "arms": arms, "hands": hands}


def validate_execution(execution, hardware=None):
    """Validate the optional execution identity; omitted means legacy position control."""
    if execution is None:
        return None
    if not isinstance(execution, dict) or set(execution) != {"control_mode", "parameter_fingerprints"}:
        raise ValueError("Execution contract requires control_mode and per-side parameter fingerprints")
    fingerprints = execution["parameter_fingerprints"]
    if (
        execution["control_mode"] != "joint_impedance"
        or not isinstance(fingerprints, dict)
        or not fingerprints
        or set(fingerprints) - {"left", "right"}
        or any(not _sha(value) for value in fingerprints.values())
        or hardware is not None
        and set(fingerprints) != set(hardware.get("sides", []))
    ):
        raise ValueError("Invalid joint impedance execution identity")
    return copy.deepcopy(execution)


def shared_execution(descriptors):
    """Reject mixed controller modes or parameter sets, including unbound captures."""
    values = [validate_execution(item.get("execution"), item.get("hardware")) for item in descriptors]
    if len({digest(value) for value in values}) > 1:
        raise ValueError("Cannot combine different control modes or impedance parameter fingerprints")
    return values[0] if values else None


def execution_from_robot(robot, *, require_applied=False):
    """Archive impedance parameters separately from portable execution identity.

    A fresh matching acknowledgement confirms the requested configuration. Inherited
    controller settings are not read back and are archived as unknown values. Position
    captures emit no fields, preserving configuration and semantics hashes.
    """
    from linker_lerobot.pico.servo_config import control_contract, normalize_impedance_profile

    contracts = {side: control_contract(robot.config.arm_for(side)) for side in robot.sides}
    modes = {mode for mode, _ in contracts.values()}
    if modes == {"position"}:
        return {}
    if modes != {"joint_impedance"}:
        raise ValueError("All captured arms must use the same control mode")
    sides = {}
    for side, (mode, fingerprint) in contracts.items():
        arm = robot.arms[side]
        if require_applied:
            arm.assert_control_ready()
        status = arm.diagnostics() if hasattr(arm, "diagnostics") else {}
        applied = bool(
            status.get("protocol_version") == 2
            and status.get("control_profile_applied")
            and status.get("control_mode") == mode
            and status.get("control_profile_fingerprint") == fingerprint
            and status.get("age_s", float("inf")) <= robot.config.arm_for(side).accepted_timeout_s
        )
        if require_applied and not applied:
            raise ValueError(f"{side}: impedance execution parameters have not been acknowledged")
        sides[side] = {
            "control_mode": status.get("control_mode") if applied else None,
            "control_profile_fingerprint": status.get("control_profile_fingerprint") if applied else None,
            "applied": applied,
            "protocol_version": status.get("protocol_version"),
            "profile": normalize_impedance_profile(robot.config.arm_for(side).impedance_profile),
            "sdk_version": status.get("sdk_version"),
            "configured_sdk_variant": status.get("configured_sdk_variant"),
            "driver_version": status.get("driver_version"),
        }
        if sides[side]["profile"]["fc_joint_position_safety_threshold_rad"] is None:
            sides[side]["inherited_controller_settings"] = {
                "fc_joint_position_safety_threshold_rad": {"value": None, "readback_verified": False}
            }
    return {
        "execution": {
            "control_mode": "joint_impedance",
            "parameter_fingerprints": {side: fingerprint for side, (_, fingerprint) in contracts.items()},
        },
        "execution_configuration": {"sides": sides},
    }


def shared_hardware(descriptors):
    """Reject different known identities and mixtures of known/unknown identities."""
    shared_execution(descriptors)
    values = [descriptor.get("hardware") for descriptor in descriptors]
    if not values or all(value is None for value in values):
        return None
    if any(value is None for value in values) or len({digest(value) for value in values}) != 1:
        raise ValueError("Cannot combine mixed hardware contracts or bound and unbound sources")
    expected = validate_hardware(values[0])
    for descriptor in descriptors:
        if (
            "canonical_schema" in descriptor
            and [item["name"] for item in descriptor["canonical_schema"]["actions"]] != expected
        ):
            raise ValueError("Recorded action order differs from the active hardware mapping")
    return values[0]


def build_contract(info, hardware, *, representation="joint_position", preprocessing=None, execution=None):
    if representation not in ACTION_REPRESENTATIONS:
        raise ValueError(f"Unsupported action representation: {representation}")
    expected_actions = validate_hardware(hardware)
    if preprocessing is not None and not isinstance(preprocessing, dict):
        raise ValueError("Preprocessing must be a recorded operation object")
    if preprocessing and "operations" in preprocessing and not isinstance(preprocessing["operations"], list):
        raise ValueError("Preprocessing operations must be an ordered list")
    features = info["features"]
    ordered = {}
    for key in ("observation.state", "action"):
        spec = features[key]
        names = _names(spec.get("names"), key)
        if list(spec["shape"]) != [len(names)]:
            raise ValueError(f"{key} names and dimensions disagree")
        ordered[key] = list(names)
    if ordered["action"] != expected_actions:
        raise ValueError("Action joint names/order differ from the active hardware mapping")
    if not set(expected_actions) <= set(ordered["observation.state"]):
        raise ValueError("State must include measured positions for every active action joint")
    fps = info["fps"]
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid contract FPS")
    images = {}
    for key, value in features.items():
        if key.startswith("observation.images."):
            shape = list(value["shape"])
            if len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape) or shape[-1] != 3:
                raise ValueError("Contract images require positive HWC RGB dimensions")
            images[key] = {"shape": shape, "names": value.get("names")}
    semantics = {
        "hardware": copy.deepcopy(hardware),
        "state_names": ordered["observation.state"],
        "action_names": ordered["action"],
        "action_representation": representation,
        "units": dict(UNITS),
        "fps": fps,
        "images": images,
        "preprocessing": copy.deepcopy(preprocessing or {}),
    }
    if execution is not None:
        semantics["execution"] = validate_execution(execution, hardware)
    return {"schema": SCHEMA, "semantics": semantics, "semantics_sha256": digest(semantics)}


def validate_contract(contract):
    try:
        semantics = contract["semantics"]
        if contract.get("schema") != SCHEMA or digest(semantics) != contract.get("semantics_sha256"):
            raise ValueError("Invalid or changed hardware contract")
        features = {
            key: {"shape": [len(semantics[names])], "names": semantics[names]}
            for key, names in (("observation.state", "state_names"), ("action", "action_names"))
        }
        features.update(semantics["images"])
        rebuilt = build_contract(
            {"features": features, "fps": semantics["fps"]},
            semantics["hardware"],
            representation=semantics["action_representation"],
            preprocessing=semantics["preprocessing"],
            execution=semantics.get("execution"),
        )
        if rebuilt["semantics_sha256"] != contract["semantics_sha256"]:
            raise ValueError("Contract fields do not describe the supported joint-position semantics")
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete hardware contract") from exc
    return contract


def write_dataset_contract(root, descriptor, *, preprocessing=None):
    root = Path(root)
    hardware = descriptor.get("hardware")
    if not hardware:
        if descriptor.get("execution") is not None:
            raise ValueError("Impedance execution requires a bound hardware identity")
        if (root / DATASET_FILE).exists():
            raise ValueError("Cannot discard an existing hardware identity")
        return None
    value = build_contract(
        read_json(root / "meta/info.json"),
        hardware,
        preprocessing=preprocessing,
        execution=descriptor.get("execution"),
    )
    value["dataset_bindings"] = {name: file_digest(root / name) for name in DATASET_BINDINGS}
    write_json(root / DATASET_FILE, value)
    return value


def load_dataset_contract(root, *, verify_stats=True):
    if root is None:
        return None
    root = Path(root)
    path = root / DATASET_FILE
    if not path.exists():
        manifest = root / "meta/linker/manifest.json"
        if (
            manifest.is_file()
            and shared_execution(
                [ep.get("robot_descriptor", {}) for ep in read_json(manifest)["episodes"].values()]
            )
            is not None
        ):
            raise ValueError("Impedance capture is missing its execution hardware contract")
        return None
    value = validate_contract(read_json(path))
    bindings = value.get("dataset_bindings", {})
    if set(bindings) != set(DATASET_BINDINGS) or not all(_sha(v) for v in bindings.values()):
        raise ValueError("Dataset binding requires metadata and training statistics identities")
    for name, expected in bindings.items():
        if name == "meta/stats.json" and not verify_stats:
            continue
        if not (root / name).is_file() or file_digest(root / name) != expected:
            raise ValueError(f"Dataset changed after hardware binding: {name}")
    actual = build_contract(
        read_json(root / "meta/info.json"),
        value["semantics"]["hardware"],
        preprocessing=value["semantics"]["preprocessing"],
        execution=value["semantics"].get("execution"),
    )
    assert_matching(value, actual)
    manifest = root / "meta/linker/manifest.json"
    if manifest.is_file():
        descriptors = [ep.get("robot_descriptor", {}) for ep in read_json(manifest)["episodes"].values()]
        identities = shared_hardware(descriptors)
        if shared_execution(descriptors) != value["semantics"].get("execution"):
            raise ValueError("Capture execution modes or parameters differ from the hardware binding")
        if identities != value["semantics"]["hardware"]:
            raise ValueError("Capture descriptors differ from the hardware binding")
    return value


def checkpoint_files(root):
    root = Path(root)
    names = {"config.json", "model.safetensors", "train_config.json"}
    for pattern in ("*processor*.json", "*processor*.safetensors"):
        names.update(p.name for p in root.glob(pattern))
    return [root / name for name in sorted(names) if (root / name).is_file()]


def _validate_training(value):
    training = value.get("training", {})
    if (
        training.get("schema") != "linker_training_binding_v1"
        or not _sha(training.get("effective_stats_sha256"))
        or training.get("dataset_semantics_sha256") != value["semantics_sha256"]
    ):
        raise ValueError(
            "Checkpoint contract requires a training-generated binding, not a model-name annotation"
        )
    if set(value.get("dataset_bindings", {})) != set(DATASET_BINDINGS):
        raise ValueError("Checkpoint lacks bound training metadata/statistics")


def write_checkpoint_contract(root, contract):
    if contract is None:
        return
    root = Path(root)
    value = copy.deepcopy(validate_contract(contract))
    _validate_training(value)
    value["checkpoint_bindings"] = {path.name: file_digest(path) for path in checkpoint_files(root)}
    if not {"config.json", "model.safetensors"} <= value["checkpoint_bindings"].keys():
        raise ValueError("Checkpoint binding requires saved config and weights")
    write_json(root / CHECKPOINT_FILE, value)


def load_checkpoint_contract(root):
    path = Path(root) / CHECKPOINT_FILE
    if not path.is_file():
        return None
    value = validate_contract(read_json(path))
    _validate_training(value)
    bindings = value.get("checkpoint_bindings", {})
    if not {"config.json", "model.safetensors"} <= bindings.keys() or set(bindings) != {
        p.name for p in checkpoint_files(root)
    }:
        raise ValueError("Checkpoint binding lacks config/weights or complete processor identity")
    for name, expected in bindings.items():
        target = Path(root) / name
        if (
            Path(name).name != name
            or not _sha(expected)
            or not target.is_file()
            or file_digest(target) != expected
        ):
            raise ValueError(f"Checkpoint changed after hardware binding: {name}")
    return value


def assert_matching(expected, actual, *, statistics=False):
    validate_contract(expected)
    validate_contract(actual)
    if expected["semantics_sha256"] != actual["semantics_sha256"]:
        raise ValueError(
            "Hardware/data contract mismatch (joint semantics, execution mode/parameters, units, cameras, FPS or preprocessing)"
        )
    if statistics:
        expected_stats = expected.get("dataset_bindings", {}).get("meta/stats.json")
        actual_stats = actual.get("dataset_bindings", {}).get("meta/stats.json")
        if not expected_stats or not actual_stats or expected_stats != actual_stats:
            raise ValueError("Dataset statistics differ from the checkpoint training statistics")


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value.tolist() if hasattr(value, "tolist") else value


def attach_training_contract(policy, dataset, *, resume=False, checkpoint=None):
    metadata = getattr(dataset, "meta", None)
    root = getattr(metadata, "root", None)
    contract = load_dataset_contract(root)
    saved = load_checkpoint_contract(checkpoint) if resume and checkpoint else None
    if resume and ((saved is None) != (contract is None)):
        raise ValueError("Resume cannot mix bound and unbound checkpoint/dataset contracts")
    if saved is not None:
        assert_matching(saved, contract, statistics=True)
        if saved["dataset_bindings"] != contract["dataset_bindings"]:
            raise ValueError("Dataset metadata changed during resume")
    if contract is not None:
        contract = copy.deepcopy(contract)
        stats = getattr(metadata, "stats", None)
        if stats is None:
            raise ValueError("Training hardware binding requires effective normalization statistics")
        statistics_sha = digest(_plain(stats))
        if saved is not None and saved["training"]["effective_stats_sha256"] != statistics_sha:
            raise ValueError("Effective training statistics changed during resume")
        contract["training"] = {
            "schema": "linker_training_binding_v1",
            "dataset_semantics_sha256": contract["semantics_sha256"],
            "effective_stats_sha256": statistics_sha,
        }
    policy._hardware_contract = contract
    return contract


def propagate_dataset_contract(source, output, operation, parameters=None):
    """Derivation creates a new binding and never edits or re-certifies the source."""
    value = load_dataset_contract(source)
    if value is None:
        return None
    preprocessing = copy.deepcopy(value["semantics"]["preprocessing"])
    parameters = copy.deepcopy(parameters or {})
    if "source_images" not in preprocessing and (
        preprocessing.get("operations") or preprocessing.get("image_resize_mode") == "letterbox"
    ):
        raise ValueError("Existing image preprocessing lacks verified source geometry")
    preprocessing.setdefault(
        "source_images", {key: image["shape"] for key, image in value["semantics"]["images"].items()}
    )
    if operation == "crop_resize":
        parameters["input_images"] = {
            key: image["shape"] for key, image in value["semantics"]["images"].items()
        }
        parameters["output_images"] = {
            key: feature["shape"]
            for key, feature in read_json(Path(output) / "meta/info.json")["features"].items()
            if key.startswith("observation.images.")
        }
    operations = list(preprocessing.get("operations", []))
    operations.append({"operation": operation, "parameters": parameters})
    preprocessing["operations"] = operations
    return write_dataset_contract(
        output,
        {"hardware": value["semantics"]["hardware"], "execution": value["semantics"].get("execution")},
        preprocessing=preprocessing,
    )
