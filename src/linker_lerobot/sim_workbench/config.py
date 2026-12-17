import os
import shutil
from dataclasses import dataclass, fields
from importlib.metadata import version
from pathlib import Path

import tomllib

from linker_lerobot.robots.dual_o6_scene import SCENES


@dataclass(frozen=True)
class WorkbenchModel:
    id: str
    label: str
    checkpoint: Path
    dataset_info: Path
    default_task: str = ""


@dataclass(frozen=True)
class WorkbenchConfig:
    urdf: Path
    data_root: Path
    output_root: Path
    base_checkpoint: Path
    tuned_checkpoint: Path
    dataset_info: Path
    tokenizer: Path
    fps: int = 30
    width: int = 224
    height: int = 224
    scene: str = "push_ball"
    models: tuple[WorkbenchModel, ...] = ()
    history_roots: tuple[Path, ...] = ()
    workcell: Path | None = None

    @classmethod
    def read(cls, path: Path):
        with path.open("rb") as stream:
            values = tomllib.load(stream)
        workspace = (path.parent / Path(values.pop("workspace", ".")).expanduser()).resolve()
        # Collection-only setups need no weights, tokenizer or training metadata.
        for name in ("data_root", "output_root", "base_checkpoint", "tuned_checkpoint", "dataset_info", "tokenizer"):
            values.setdefault(name, f"outputs/{name}")
        if override := os.getenv("LINKER_SIM_WORKCELL_URDF"):
            # A mapping describes the joint names and geometry of a particular URDF.
            original = (workspace / Path(values.get("urdf", "")).expanduser()).resolve()
            if original != (workspace / Path(override).expanduser()).resolve():
                values.pop("workcell", None)
            values["urdf"] = override
        if mapping := os.getenv("LINKER_SIM_WORKCELL"):
            values["workcell"] = mapping
        if not values.get("urdf"):
            raise ValueError("Set urdf in the simulation TOML or export LINKER_SIM_WORKCELL_URDF")
        if "workcell" in values:
            values["workcell"] = (workspace / Path(values["workcell"]).expanduser()).resolve()
        for field in fields(cls):
            if field.type is Path:
                values[field.name] = (workspace / Path(values[field.name]).expanduser()).resolve()
        roots = values.pop("history_roots", [])
        if not isinstance(roots, list) or not all(isinstance(root, str) and root for root in roots):
            raise ValueError("history_roots must be a list of result directories")
        values["history_roots"] = tuple((workspace / Path(root).expanduser()).resolve() for root in roots)
        models = []
        ids = {"base", "tuned"}
        for entry in values.pop("models", ()):
            for key in ("checkpoint", "dataset_info"):
                entry[key] = (workspace / Path(entry[key]).expanduser()).resolve()
            model = WorkbenchModel(**entry)
            if not isinstance(model.id, str) or not model.id.strip() or model.id in ids:
                raise ValueError(f"Expected a unique workbench model id, got {model.id!r}")
            if not isinstance(model.label, str) or not model.label.strip():
                raise ValueError("Expected a display name for the workbench model")
            ids.add(model.id)
            models.append(model)
        values["models"] = tuple(models)
        cfg = cls(**values)
        if not all(type(n) is int and n > 0 for n in (cfg.fps, cfg.width, cfg.height)):
            raise ValueError("fps, width and height must be positive integers")
        if cfg.scene not in SCENES:
            raise ValueError(f"Unknown MuJoCo scene: {cfg.scene!r}")
        if cfg.width % 2 or cfg.height % 2:
            raise ValueError("H.264 camera width and height must be even")
        if cfg.fps > 1000:
            raise ValueError("Control rate exceeds the 1 kHz physics rate")
        return cfg

    def environment(self):
        import torch

        return {
            "urdf": str(self.urdf),
            "workcell": str(self.workcell) if self.workcell else None,
            "scene": self.scene,
            "urdf_ready": self.urdf.is_file(),
            "data_root": str(self.data_root),
            "output_root": str(self.output_root),
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
            "mujoco_version": version("mujoco"),
            "free_gib": round(shutil.disk_usage(self.data_root).free / 2**30, 1),
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }
