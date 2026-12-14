"""Small reference evaluation using LeRobot's unchanged LIBERO environment and evaluator."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from linker_lerobot.policy_checkpoint import load_policy
from linker_lerobot.scripts.pi05_inference import ROOT, prepare, read_settings, sha256


def prepare_environment(cfg, offline):
    """Configure the upstream package without its first-import prompt or home-directory writes."""
    import yaml
    from huggingface_hub import snapshot_download

    spec = importlib.util.find_spec("libero")
    if spec is None:
        raise ImportError("Install the project's [libero] extra in the simulation environment")
    package = Path(next(iter(spec.submodule_search_locations))) / "libero"
    cache = ROOT / ".cache/libero"
    assets = snapshot_download(
        "lerobot/libero-assets",
        repo_type="dataset",
        revision=cfg.libero_assets_revision,
        cache_dir=cache / "hub",
        local_files_only=offline,
        max_workers=6,
    )
    config = cache / "config"
    config.mkdir(parents=True, exist_ok=True)
    (config / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "benchmark_root": str(package),
                "bddl_files": str(package / "bddl_files"),
                "init_states": str(package / "init_files"),
                "datasets": str(cache / "datasets"),
                "assets": str(assets),
            }
        )
    )
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    os.environ["MUJOCO_GL"] = cfg.libero_gl
    if cfg.libero_egl_vendor:
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = cfg.libero_egl_vendor
    import libero.libero

    # hf-libero 0.1.x ignores config.yaml in get_assets_path(). Supply its resolved cache,
    # so it uses the pinned snapshot instead of downloading mutable main into ~/.cache.
    libero.libero._assets_path_cache = str(assets)
    return {"repo_id": "lerobot/libero-assets", "revision": cfg.libero_assets_revision}


def evaluate(cfg, model, tokenizer, hashes):
    import gymnasium as gym
    import torch

    from lerobot.envs.configs import LiberoEnv as LiberoConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.libero import _get_suite, create_libero_envs
    from lerobot.scripts.lerobot_eval import eval_policy

    torch.set_num_threads(cfg.libero_cpu_threads)
    torch.manual_seed(cfg.seed)
    runtime = replace(
        cfg, device=cfg.libero_device, dtype="float32" if cfg.libero_device == "cpu" else cfg.dtype
    )
    policy, pre, post = load_policy(runtime, model, tokenizer)
    env_cfg = LiberoConfig(task=cfg.libero_suite, observation_height=256, observation_width=256)
    env_pre, env_post = make_env_pre_post_processors(env_cfg)
    suite = _get_suite(cfg.libero_suite)
    out = ROOT / "outputs/pi05-libero" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir(parents=True)
    report = {
        "scope": "LIBERO reference simulation only; no target robot task claim",
        "settings": asdict(cfg),
        "device": runtime.device,
        "dtype": runtime.dtype,
        "gpu": torch.cuda.get_device_name(runtime.device) if runtime.device.startswith("cuda") else None,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "hf-libero", "mujoco", "robosuite", "gymnasium")
        },
        "assets": hashes,
        "model_sha256": sha256(model / "model.safetensors"),
        "tasks": [],
        "completed": False,
    }
    start = time.monotonic()
    try:
        for task_id in cfg.libero_task_ids:
            if not 0 <= task_id < len(suite.tasks):
                raise ValueError(f"LIBERO task id out of range: {task_id}")
            env = create_libero_envs(
                task=cfg.libero_suite,
                n_envs=cfg.libero_episodes,
                gym_kwargs={
                    "task_ids": [task_id],
                    "obs_type": "pixels_agent_pos",
                    "observation_height": 256,
                    "observation_width": 256,
                },
                init_states=True,
                env_cls=gym.vector.SyncVectorEnv,
            )[cfg.libero_suite][task_id]
            try:
                result = eval_policy(
                    env,
                    policy,
                    env_pre,
                    env_post,
                    pre,
                    post,
                    n_episodes=cfg.libero_episodes,
                    start_seed=cfg.seed,
                )
                report["tasks"].append(
                    {"task_id": task_id, "name": suite.tasks[task_id].name, "result": result}
                )
                (out / "report.json").write_text(json.dumps(report, indent=2))
            finally:
                env.close()
        report["completed"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["elapsed_s"] = time.monotonic() - start
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({"report": str(out / "report.json"), "completed": report["completed"]}))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/policies/pi05/inference.json")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    cfg = read_settings(args.config)
    model, tokenizer, _, hashes = prepare(cfg, args.offline)
    hashes["libero_assets"] = prepare_environment(cfg, args.offline)
    evaluate(cfg, model, tokenizer, hashes)


if __name__ == "__main__":
    main()
