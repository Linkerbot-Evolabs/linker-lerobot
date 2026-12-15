"""Local PI05 exports and their ordered LeRobot training schemas."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from filelock import FileLock

from linker_lerobot.data.store import atomic_write_json

BASE = "base_inference_only"
TUNED = "closed_loop_joint_targets_rad"
CAMERA_ALIASES = {
    "observation.images.head_left": "base_0_rgb",
    "observation.images.right_left": "right_wrist_0_rgb",
}


def _local_path(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"请输入{name}的本机路径")
    return Path(value.strip()).expanduser()


class ModelRegistry:
    def __init__(self, root, urdf, tokenizer, base_checkpoint, tuned_checkpoint, dataset_info, models=()):
        self.path = root / "models.json"
        self.urdf = urdf
        self.tokenizer = tokenizer
        self.defaults = [
            {
                "id": "base",
                "label": "π0.5 Base",
                "mode": BASE,
                "checkpoint": str(base_checkpoint),
                "dataset_info": None,
                "default_task": "Pick up the yellow ball",
            },
            {
                "id": "tuned",
                "label": "π0.5 O6",
                "mode": TUNED,
                "checkpoint": str(tuned_checkpoint),
                "dataset_info": str(dataset_info),
                "default_task": "Put the durian on the metal tray",
            },
        ]
        for model in models:
            self.defaults.append(
                {
                    "id": model.id,
                    "label": model.label,
                    "mode": TUNED,
                    "checkpoint": str(model.checkpoint),
                    "dataset_info": str(model.dataset_info),
                    "default_task": model.default_task,
                }
            )

    def _saved(self):
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def describe(self, entry):
        path = Path(entry["checkpoint"])
        issues = []
        files = [
            self.urdf,
            self.tokenizer / "tokenizer_config.json",
            self.tokenizer / "tokenizer.json",
            path / "model.safetensors",
        ]
        result = {
            **entry,
            "state_dim": None,
            "action_dim": None,
            "camera_keys": [],
            "chunk_size": 0,
            "rtc_training_max_delay": 0,
            "fps": 30,
        }
        try:
            config = json.loads((path / "config.json").read_text())
            if config["type"] != "pi05":
                raise ValueError("需要 LeRobot PI05 权重")
            inputs = config["input_features"]
            cameras = [
                k
                for k in inputs
                if k.startswith("observation.images.")
                and not k.startswith("observation.images.empty_camera_")
            ]
            state_dim = inputs["observation.state"]["shape"][0]
            action_dim = config["output_features"]["action"]["shape"][0]
            max_delay = config.get("rtc_training_max_delay", 0)
            if type(max_delay) is not int or not 0 <= max_delay < config["chunk_size"]:
                raise ValueError("模型配置中的 rtc_training_max_delay 无效")
            enabled = config.get("rtc_training_enabled")
            if enabled is not None and type(enabled) is not bool:
                raise ValueError("模型配置中的 rtc_training_enabled 必须是布尔值")
            if enabled and max_delay == 0:
                raise ValueError("启用 RTC 训练的模型需要正数 rtc_training_max_delay")
            result.update(
                state_dim=state_dim,
                action_dim=action_dim,
                chunk_size=config["chunk_size"],
                camera_keys=cameras,
                rtc_training_max_delay=max_delay if enabled is not False and entry["mode"] != BASE else 0,
            )
            if entry["mode"] == BASE:
                if (state_dim, action_dim) != (32, 32):
                    raise ValueError("基础模型需要 32 维状态和动作")
            else:
                info = json.loads(Path(entry["dataset_info"]).read_text())
                training = info["features"]
                result["fps"] = info["fps"]
                if type(info["fps"]) is not int or not 1 <= info["fps"] <= 1000:
                    raise ValueError("数据集采样频率必须是 1 至 1000 之间的整数")
                for key, dim in (("observation.state", state_dim), ("action", action_dim)):
                    names = training[key]["names"]
                    if (
                        training[key]["shape"] != [dim]
                        or not isinstance(names, list)
                        or len(names) != dim
                        or not all(isinstance(n, str) and n for n in names)
                        or len(set(names)) != dim
                    ):
                        raise ValueError(f"{key} 的有序关节名称与模型维度不匹配")
                if set(cameras) != {k for k in training if k.startswith("observation.images.")}:
                    raise ValueError("训练数据和模型的相机名称不匹配")
                for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
                    for step in json.loads((path / filename).read_text())["steps"]:
                        if step.get("state_file"):
                            files.append(path / step["state_file"])
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            issues.append(str(exc))
        issues.extend(f"文件不存在：{p}" for p in files if not p.is_file())
        return {**result, "ready": not issues, "issues": issues}

    def models(self):
        return [self.describe(entry) for entry in self.defaults + self._saved()]

    def add(self, label, checkpoint, dataset_info, default_task=""):
        from draccus.utils import DraccusException
        from safetensors import SafetensorError, safe_open

        from lerobot.values.evaluation import resolve_pretrained_model_dir
        from linker_lerobot.policy_checkpoint import load_processors
        from linker_lerobot.recording.policy import PolicyConfig, PolicyContract
        from linker_lerobot.robots.dual_o6_mujoco import DualO6Mujoco, _joint_mapping

        if not isinstance(label, str) or not label.strip():
            raise ValueError("请输入模型名称")
        if not isinstance(default_task, str):
            raise ValueError("默认任务必须是文本")
        source = _local_path(checkpoint, "权重")
        if source.name == "model.safetensors":
            source = source.parent
        try:
            path = resolve_pretrained_model_dir(source).resolve()
        except FileNotFoundError as exc:
            raise ValueError(f"无法在 {source} 找到 config.json 和 model.safetensors") from exc
        info = _local_path(dataset_info, "训练数据")
        if info.is_dir():
            info = info / ("info.json" if info.name == "meta" else "meta/info.json")
        info = info.resolve()
        entry = {
            "id": uuid4().hex,
            "label": label.strip(),
            "checkpoint": str(path),
            "dataset_info": str(info),
            "default_task": default_task.strip(),
            "mode": TUNED,
        }
        spec = self.describe(entry)
        if not spec["ready"]:
            raise ValueError(" · ".join(spec["issues"]))

        # Use the same local tokenizer and saved processors as the worker. Model tensors stay on disk.
        try:
            with safe_open(path / "model.safetensors", framework="numpy") as weights:
                pending = (weights.metadata() or {}).get("linker_pi05_initialization_pending") == "true"
                if pending or not weights.keys():
                    raise ValueError("需要已训练的完整模型权重")
            runtime = SimpleNamespace(
                device="cpu", dtype="bfloat16", compile_model=False, native_alignment=False
            )
            config, _, _ = load_processors(runtime, path, self.tokenizer, device="cpu")
        except (DraccusException, SafetensorError, RuntimeError, OSError, KeyError, TypeError) as exc:
            raise ValueError(f"模型配置或权重无效：{exc}") from exc
        if getattr(config, "initialization_pending", False):
            raise ValueError("权重尚未完成训练")
        settings = PolicyConfig(
            checkpoint=str(path),
            dataset_info=str(info),
            image_resize_mode="letterbox",
            chunk_steps=1,
            image_map={k: v for k, v in CAMERA_ALIASES.items() if k in spec["camera_keys"]},
        )
        contract = PolicyContract.from_dataset(settings, spec["fps"])
        contract.validate_checkpoint(config, settings)
        unknown = (set(contract.state_names) | set(contract.action_names)) - _joint_mapping().keys()
        if unknown:
            raise ValueError(f"模型包含仿真未提供的关节：{', '.join(sorted(unknown))}")
        missing = set(contract.images.values()) - set(DualO6Mujoco.cameras)
        if missing:
            raise ValueError(f"模型包含仿真未提供的相机：{', '.join(sorted(missing))}")

        with FileLock(str(self.path) + ".lock"):
            saved = self._saved()
            for existing in self.defaults + saved:
                if Path(existing["checkpoint"]) == path:
                    raise ValueError(f"该权重已注册为 {existing['label']}")
                if existing["label"].casefold() == entry["label"].casefold():
                    raise ValueError("该模型名称已被使用")
            atomic_write_json(self.path, [*saved, entry])
        return spec
