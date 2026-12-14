"""Pinned, offline-capable PI0.5 inference. No robot/control dependencies or commands."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from linker_lerobot.policy_checkpoint import load_policy, load_processors

ROOT = Path(__file__).resolve().parents[3]
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
TOKENIZER_OPTIONAL_FILES = ("tokenizer.model", "added_tokens.json", "config.json")
IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
DATA_FILES = (
    "meta/info.json",
    "meta/tasks.parquet",
    "meta/episodes/chunk-000/file-000.parquet",
    "data/chunk-000/file-000.parquet",
    *(f"videos/{key}/chunk-000/file-000.mp4" for key in IMAGE_KEYS),
)


@dataclass
class Settings:
    model_id: str
    model_revision: str | None
    model_sha256: str | None
    checkpoint_path: str | None
    observations_path: str | None
    device: str
    dtype: str
    compile_model: bool
    warmup_runs: int
    benchmark_runs: int
    seed: int
    sample_frames: list[int]
    dataset_id: str
    dataset_revision: str | None
    tokenizer_id: str
    tokenizer_revision: str
    tokenizer_path: str | None
    dataset_root: str | None = None
    session_config: str | None = None
    native_alignment: bool = True
    num_inference_steps: int | None = None
    service_host: str = "127.0.0.1"
    service_port: int = 8081
    request_timeout_s: float = 10.0
    service_fps: int = 30
    libero_suite: str = "libero_spatial"
    libero_task_ids: list[int] = field(default_factory=lambda: [0])
    libero_episodes: int = 2
    libero_device: str = "cuda"
    libero_cpu_threads: int = 6
    libero_assets_revision: str = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
    libero_gl: str = "egl"
    libero_egl_vendor: str | None = None

    def validate(self):
        if self.num_inference_steps is not None and (
            type(self.num_inference_steps) is not int or self.num_inference_steps < 1
        ):
            raise ValueError("num_inference_steps must be a positive integer")
        if not self.libero_task_ids or any(type(i) is not int or i < 0 for i in self.libero_task_ids):
            raise ValueError("libero_task_ids must contain nonnegative integers")
        if self.libero_suite not in {
            "libero_spatial",
            "libero_object",
            "libero_goal",
            "libero_10",
            "libero_90",
        }:
            raise ValueError("Unknown LIBERO suite")
        if any(type(v) is not int or v < 1 for v in (self.libero_episodes, self.libero_cpu_threads)):
            raise ValueError("LIBERO episode and thread counts must be positive integers")
        if self.libero_device != "cpu" and not re.fullmatch(r"cuda(?::\d+)?", self.libero_device):
            raise ValueError("libero_device must be cpu or a CUDA device")
        if self.libero_gl not in {"egl", "osmesa", "glfw"}:
            raise ValueError("libero_gl must be egl, osmesa or glfw")
        for name in ("model_revision", "dataset_revision", "tokenizer_revision", "libero_assets_revision"):
            if name == "model_revision" and self.checkpoint_path:
                continue
            if name == "dataset_revision" and (self.dataset_root or self.observations_path):
                continue
            if not isinstance(getattr(self, name), str) or not re.fullmatch(
                r"[0-9a-f]{40}", getattr(self, name)
            ):
                raise ValueError(f"{name} must be an immutable 40-character Hub revision")
        if self.model_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", self.model_sha256):
            raise ValueError("model_sha256 must be a SHA256 digest or null for a local checkpoint")
        if self.dtype not in ("bfloat16", "float32") or not re.fullmatch(r"cuda(?::\d+)?", self.device):
            raise ValueError("Supported settings: CUDA device and bfloat16/float32 dtype")
        for name, minimum in (("warmup_runs", 1), ("benchmark_runs", 1), ("seed", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if type(self.compile_model) is not bool:
            raise ValueError("compile_model must be a boolean")
        if type(self.native_alignment) is not bool:
            raise ValueError("native_alignment must be a boolean")
        if self.service_host not in ("127.0.0.1", "localhost"):
            raise ValueError("The recorded-input service supports loopback connections only")
        if type(self.service_port) is not int or not 1 <= self.service_port <= 65535:
            raise ValueError("service_port must be an integer in [1,65535]")
        if type(self.service_fps) is not int or self.service_fps < 1:
            raise ValueError("service_fps must be a positive integer")
        for name in ("request_timeout_s",):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < float("inf"):
                raise ValueError(f"{name} must be finite and positive")
        if not self.sample_frames or any(type(i) is not int or i < 0 for i in self.sample_frames):
            raise ValueError("sample_frames must contain nonnegative frame indices")
        if len(set(self.sample_frames)) != len(self.sample_frames):
            raise ValueError("sample_frames must not contain duplicates")
        if self.observations_path and self.dataset_root:
            raise ValueError("Choose observations_path or dataset_root, not both")
        if not self.observations_path and not self.dataset_root and self.dataset_id != "lerobot/libero":
            raise ValueError(
                "Built-in samples support lerobot/libero; supply observations_path for other data"
            )


def read_settings(path: Path) -> Settings:
    from linker_lerobot.config_paths import resolve_config_path

    path = resolve_config_path(path)
    cfg = Settings(**json.loads(path.read_text()))
    cfg.validate()
    for name in (
        "checkpoint_path",
        "observations_path",
        "tokenizer_path",
        "libero_egl_vendor",
        "dataset_root",
        "session_config",
    ):
        value = getattr(cfg, name)
        if value is not None:
            local = Path(value).expanduser()
            setattr(cfg, name, str((path.parent / local).resolve()))
    return cfg


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_files(directory: Path, names) -> None:
    for name in names:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing required asset: {directory / name}")


def snapshot(repo_id, revision, names, offline, repo_type="model") -> Path:
    from huggingface_hub import snapshot_download

    result = Path(
        snapshot_download(
            repo_id,
            revision=revision,
            repo_type=repo_type,
            allow_patterns=list(names),
            local_files_only=offline,
            max_workers=2,
        )
    )
    require_files(result, names)
    return result


def prepare(cfg: Settings, offline: bool):
    # Resolve access to the small tokenizer before downloading the 7.5 GB checkpoint.
    if cfg.tokenizer_path:
        tokenizer = Path(cfg.tokenizer_path)
        require_files(tokenizer, TOKENIZER_FILES)
    else:
        try:
            tokenizer = snapshot(cfg.tokenizer_id, cfg.tokenizer_revision, TOKENIZER_FILES, offline)
        except Exception as exc:
            raise RuntimeError(
                "Tokenizer unavailable. Obtain access at https://huggingface.co/google/paligemma-3b-pt-224 "
                "and run hf auth login in your model Conda environment, or set tokenizer_path to your existing "
                "authorized tokenizer directory in the config. Offline mode requires prepared assets."
            ) from exc
    if cfg.checkpoint_path:
        model = Path(cfg.checkpoint_path)
        require_files(model, MODEL_FILES)
    else:
        # Discover exported state-file names from small metadata first. A bare
        # base model without task statistics must fail before a huge download.
        metadata = tuple(name for name in MODEL_FILES if name != "model.safetensors")
        model = snapshot(cfg.model_id, cfg.model_revision, metadata, offline)
        states = processor_state_files(model)
        if states:
            model = snapshot(cfg.model_id, cfg.model_revision, (*metadata, *states), offline)
        load_processors(cfg, model, tokenizer, device="cpu")
        model = snapshot(cfg.model_id, cfg.model_revision, (*MODEL_FILES, *states), offline)
    print("Verifying asset hashes...", flush=True)
    weight_hash = sha256(model / "model.safetensors")
    if cfg.model_sha256 and weight_hash != cfg.model_sha256:
        raise ValueError("Model SHA256 mismatch; inference was not started")
    load_processors(cfg, model, tokenizer, device="cpu")
    files = {f"model/{name}": model / name for name in (*MODEL_FILES, *processor_state_files(model))}
    files.update(
        {
            f"tokenizer/{name}": tokenizer / name
            for name in (*TOKENIZER_FILES, *TOKENIZER_OPTIONAL_FILES)
            if (tokenizer / name).is_file()
        }
    )
    if cfg.observations_path:
        data = Path(cfg.observations_path)
        files["observations.npz"] = data
    elif cfg.dataset_root:
        data = Path(cfg.dataset_root)
        require_files(data, ("meta/info.json", "meta/tasks.parquet"))
        files.update({f"dataset/{name}": data / name for name in ("meta/info.json", "meta/tasks.parquet")})
    else:
        if cfg.checkpoint_path:
            raise ValueError(
                "Local checkpoints require observations_path or dataset_root; LIBERO samples are not a fallback"
            )
        data = snapshot(cfg.dataset_id, cfg.dataset_revision, DATA_FILES, offline, "dataset")
        files.update({f"dataset/{name}": data / name for name in DATA_FILES})
    hashes = {
        name: weight_hash if name == "model/model.safetensors" else sha256(path)
        for name, path in files.items()
    }
    return model, tokenizer, data, hashes


def read_observations(cfg: Settings, data: Path):
    """Return raw CHW RGB [0,1] samples, states and task strings; never fabricated sensor data."""
    import numpy as np

    if cfg.dataset_root:
        from linker_lerobot.scripts.policy_samples import read_local_observations

        return read_local_observations(cfg, data)
    if cfg.observations_path:
        with np.load(data, allow_pickle=False) as archive:
            result = {name: archive[name] for name in archive.files}
        validate_observations(result)
        return result
    import av
    import pyarrow.parquet as pq

    rows = pq.read_table(data / "data/chunk-000/file-000.parquet").to_pylist()
    rows = {row["frame_index"]: row for row in rows if row["episode_index"] == 0}
    selected = [rows[i] for i in cfg.sample_frames]
    tasks = pq.read_table(data / "meta/tasks.parquet").to_pandas()
    episode = pq.read_table(data / "meta/episodes/chunk-000/file-000.parquet").to_pylist()[0]
    if episode["episode_index"] != 0:
        raise ValueError("Sample shard does not start at episode 0")
    result = {
        "observation.state": np.asarray([r["observation.state"] for r in selected], dtype=np.float32),
        "task": np.asarray([tasks.index[tasks.task_index == r["task_index"]][0] for r in selected]),
        "frame_index": np.asarray(cfg.sample_frames),
    }
    for key in IMAGE_KEYS:
        if episode[f"videos/{key}/chunk_index"] != 0 or episode[f"videos/{key}/file_index"] != 0:
            raise ValueError(f"Episode 0 moved out of the pinned video shard: {key}")
        timestamps = [r["timestamp"] + episode[f"videos/{key}/from_timestamp"] for r in selected]
        images = {}
        with av.open(str(data / f"videos/{key}/chunk-000/file-000.mp4")) as container:
            for frame in container.decode(video=0):
                for i, timestamp in enumerate(timestamps):
                    if abs(float(frame.time) - timestamp) < 0.01:
                        images[i] = (
                            frame.to_ndarray(format="rgb24").transpose(2, 0, 1).astype(np.float32) / 255
                        )
                if len(images) == len(timestamps):
                    break
        if len(images) != len(timestamps):
            raise ValueError(f"Video/state alignment failed for {key}: found {len(images)}/{len(timestamps)}")
        result[key] = np.stack([images[i] for i in range(len(timestamps))])
    validate_observations(result)
    return result


def validate_observations(samples):
    import numpy as np

    state = samples["observation.state"]
    if state.dtype.kind != "f" or state.ndim != 2 or not len(state) or not np.isfinite(state).all():
        raise ValueError("observation.state must have finite shape [samples, state_dim]")
    tasks = samples["task"]
    if tasks.shape != (len(state),) or tasks.dtype.kind not in "US" or not all(str(t).strip() for t in tasks):
        raise ValueError("task must contain one nonempty text string per sample")
    images = {k: v for k, v in samples.items() if k.startswith("observation.images.")}
    if not images:
        raise ValueError("At least one observation.images.* array is required")
    for key, value in images.items():
        if (
            value.dtype.kind != "f"
            or value.ndim != 4
            or value.shape[:2] != (len(state), 3)
            or not np.isfinite(value).all()
            or value.min() < 0
            or value.max() > 1
        ):
            raise ValueError(f"{key} must be finite RGB float data in [0,1], shape [samples,3,H,W]")


def processor_state_files(model):
    names = set()
    for filename in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for step in json.loads((model / filename).read_text())["steps"]:
            state = step.get("state_file")
            if state:
                if not isinstance(state, str) or Path(state).name != state:
                    raise ValueError(f"Processor state must be inside the checkpoint: {state}")
                names.add(state)
    return sorted(names)


def hardware(cfg):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; check the NVIDIA driver and nvidia-smi")
    index = torch.device(cfg.device).index
    torch.cuda.set_device(torch.cuda.current_device() if index is None else index)
    if cfg.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16")
    properties = torch.cuda.get_device_properties(cfg.device)
    try:
        torch.ones(1, device=cfg.device).mul_(2)
        sample = torch.ones(
            (32, 32), device=cfg.device, dtype=torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
        )
        product = sample @ sample
        if not torch.isfinite(product).all():
            raise RuntimeError("Nonfinite CUDA matrix multiplication")
        if cfg.native_alignment:
            from lerobot.policies.pi05.native_alignment.xla_tanh import tanh

            if not torch.isfinite(tanh(product.float())).all():
                raise RuntimeError("Nonfinite native alignment kernel result")
        torch.cuda.synchronize()
    except RuntimeError as exc:
        raise RuntimeError("The installed Torch/CUDA build cannot execute on this GPU") from exc
    # An installed CUDA toolkit is unnecessary; the locked Torch wheel supplies its runtime.
    return {
        "gpu": properties.name,
        "total_vram_gib": properties.total_memory / 2**30,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "compute_capability": f"{properties.major}.{properties.minor}",
        "python": sys.version.split()[0],
    }


class InferenceRuntime:
    """One strict checkpoint load, for the recorded-input benchmark."""

    def __init__(self, cfg, model, tokenizer):
        import torch

        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        self.policy, self.pre, self.post = load_policy(cfg, model, tokenizer)
        torch.cuda.synchronize()
        self.load_seconds = time.perf_counter() - started
        self.loaded_allocated_gib = torch.cuda.memory_allocated() / 2**30
        self.startup_memory = {
            "allocated_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_peak_gib": torch.cuda.max_memory_reserved() / 2**30,
        }
        # Release inactive startup allocations once, outside the inference loop.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.loaded_reserved_gib = torch.cuda.memory_reserved() / 2**30
        config = self.policy.config
        self.shape = (1, config.chunk_size, config.output_features["action"].shape[0])
        self.noise_shape = (1, config.chunk_size, config.max_action_dim)
        self.contract = {
            "implementation": "lerobot.pi05",
            "native_alignment": bool(config.native_alignment),
            "camera_order": list(config.image_features),
            "state_dim": config.input_features["observation.state"].shape[0],
            "action_dim": self.shape[-1],
            "chunk_size": config.chunk_size,
            "max_action_dim": config.max_action_dim,
            "num_inference_steps": config.num_inference_steps,
            "image_resolution": list(config.image_resolution),
            "input_image_keys": sorted(config.image_features),
            "empty_cameras": config.empty_cameras,
        }

    def memory_report(self):
        import torch

        free, total = torch.cuda.mem_get_info()
        return {
            "startup_memory": self.startup_memory,
            "loaded_allocated_gib": self.loaded_allocated_gib,
            "loaded_reserved_gib": self.loaded_reserved_gib,
            "inference_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "inference_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "card_used_gib_at_report": (total - free) / 2**30,
            "peak_allocated_gib": max(
                self.startup_memory["allocated_peak_gib"], torch.cuda.max_memory_allocated() / 2**30
            ),
            "peak_reserved_gib": max(
                self.startup_memory["reserved_peak_gib"], torch.cuda.max_memory_reserved() / 2**30
            ),
        }

    def validate(self, samples):
        validate_observations(samples)
        if samples["observation.state"].shape[1] != self.contract["state_dim"]:
            raise ValueError(f"Checkpoint expects state dimension {self.contract['state_dim']}")
        actual = {k for k in samples if k.startswith("observation.images.")}
        expected = set(self.contract["input_image_keys"])
        required = {k for k in expected if not k.startswith("observation.images.empty_camera_")}
        if not required <= actual or actual - expected:
            raise ValueError(f"Image feature mismatch: required {required}, got {actual}")

    def infer(self, samples, index, noise):
        import torch

        self.validate(samples)
        noise = torch.as_tensor(noise, device=self.cfg.device)
        if tuple(noise.shape) != self.noise_shape or not torch.isfinite(noise).all():
            raise ValueError(f"noise must be finite with shape {self.noise_shape}")
        observation = {
            key: torch.from_numpy(value[index].copy())
            for key, value in samples.items()
            if key.startswith("observation.")
        }
        observation["task"] = str(samples["task"][index])
        with torch.inference_mode():
            torch.cuda.synchronize()
            start = time.perf_counter()
            batch = self.pre(observation)
            torch.cuda.synchronize()
            ready = time.perf_counter()
            action = self.policy.predict_action_chunk(batch, noise=noise.clone())
            torch.cuda.synchronize()
            predicted = time.perf_counter()
            action = self.post(action)
            torch.cuda.synchronize()
            finished = time.perf_counter()
            if tuple(action.shape) != self.shape or not torch.isfinite(action).all():
                raise ValueError(f"Invalid action chunk: {tuple(action.shape)}, expected {self.shape}")
            return action.float().cpu().numpy(), {
                "preprocess_ms": (ready - start) * 1000,
                "model_ms": (predicted - ready) * 1000,
                "postprocess_ms": (finished - predicted) * 1000,
                "total_ms": (finished - start) * 1000,
            }


def sample_noise(cfg, count, chunk_size, max_action_dim):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
    return torch.randn((count, chunk_size, max_action_dim), generator=generator)


def benchmark(cfg, model, tokenizer, samples, hashes, machine, reference):
    import numpy as np
    import torch

    if cfg.benchmark_runs < len(samples["task"]):
        raise ValueError("benchmark_runs must cover every input sample")
    baseline = None
    if reference:
        report = json.loads((reference / "report.json").read_text())
        if hashes != report["asset_sha256"] or asdict(cfg) != asdict(Settings(**report["settings"])):
            raise ValueError("Reference assets/settings differ; use the original configuration")
        with np.load(reference / "inputs.npz", allow_pickle=False) as frozen:
            if set(frozen.files) != set(samples) or any(
                not np.array_equal(frozen[k], v) for k, v in samples.items()
            ):
                raise ValueError("Reference observations changed")
        with np.load(reference / "actions.npz", allow_pickle=False) as archive:
            baseline = {key: archive[key] for key in archive.files}
    runtime = InferenceRuntime(cfg, model, tokenizer)
    runtime.validate(samples)
    noise = sample_noise(cfg, len(samples["task"]), *runtime.noise_shape[1:])
    if baseline is not None and not np.array_equal(noise.numpy(), baseline["noise"]):
        raise ValueError("Reference noise changed")
    gpu_noise = noise.to(cfg.device)
    timings, outputs = [], []

    def infer(index):
        return runtime.infer(samples, index, gpu_noise[index : index + 1])

    with torch.inference_mode():
        _, cold_timing = infer(0)
        for i in range(1, cfg.warmup_runs):
            infer(i % len(samples["task"]))
        for i in range(cfg.benchmark_runs):
            action, timing = infer(i % len(samples["task"]))
            timings.append(timing)
            if i < len(samples["task"]):
                outputs.append(action)
            print(f"Inference {i + 1}/{cfg.benchmark_runs}: {timing['total_ms']:.1f} ms", flush=True)
    actions = np.concatenate(outputs)
    comparison = None
    if baseline is not None:
        np.testing.assert_allclose(actions, baseline["actions"], rtol=1e-5, atol=1e-5)
        comparison = {
            "passed": True,
            "max_abs_error": float(np.max(np.abs(actions - baseline["actions"]))),
            "reference": str(reference),
            "atol": 1e-5,
            "rtol": 1e-5,
        }
    out = ROOT / "outputs/pi05" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir(parents=True)
    np.savez_compressed(out / "inputs.npz", **samples)
    np.savez_compressed(out / "actions.npz", actions=actions, noise=noise.numpy())
    stats = {
        key: {
            "p50": float(np.percentile([t[key] for t in timings], 50)),
            "p95": float(np.percentile([t[key] for t in timings], 95)),
        }
        for key in timings[0]
    }
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError):
        # Source archives have no Git metadata; the source/lock hashes still identify this run.
        git_head, dirty = None, None
    report = {
        "settings": asdict(cfg),
        "hardware": machine,
        "asset_sha256": hashes,
        "git_head": git_head,
        "git_dirty": dirty,
        "dependency_lock_sha256": sha256(ROOT / "scripts/pi05-requirements.lock"),
        "source_sha256": sha256(Path(__file__)),
        "packages": {
            name: importlib.metadata.version(name) for name in ("transformers", "safetensors", "lerobot")
        },
        "strict_weight_load": True,
        "implementation": "lerobot.pi05",
        "model_source_sha256": sha256(ROOT / "src/lerobot/policies/pi05/modeling_pi05.py"),
        "cold_inference_ms": cold_timing,
        "model_contract": runtime.contract,
        "action_shape": list(actions.shape),
        "finite_actions": True,
        "load_seconds": runtime.load_seconds,
        **runtime.memory_report(),
        "latency_ms": stats,
        "individual_timings": timings,
        "reference_comparison": comparison,
        "scope": "Recorded-input inference only; no simulator task-success or physical robot validation",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "report": str(out / "report.json"),
                "latency_ms": stats,
                "peak_allocated_gib": report["peak_allocated_gib"],
                "comparison": comparison,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("check", "prepare", "benchmark", "serve", "client"),
        nargs="?",
        default="benchmark",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/policies/pi05/inference.json")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--manifest", type=Path, help="prepare: write resolved config paths to this JSON")
    parser.add_argument("--session-config", type=Path, help="Session template to resolve during prepare")
    parser.add_argument(
        "--reference", type=Path, help="Compare inputs/noise/actions against a previous run directory"
    )
    parser.add_argument(
        "--rtc-compare", action="store_true", help="benchmark: paired offline RTC on/off replay"
    )
    args = parser.parse_args()
    if args.rtc_compare and (args.command != "benchmark" or args.reference):
        parser.error("--rtc-compare requires benchmark and cannot use --reference")
    if args.reference and args.command != "benchmark":
        parser.error("--reference is only valid with benchmark")
    if args.manifest and (args.command != "prepare" or not args.session_config):
        parser.error("--manifest requires prepare --session-config")
    cfg = read_settings(args.config)
    if args.session_config:
        if args.command != "prepare":
            parser.error("--session-config is only valid with prepare")
        cfg.session_config = str(args.session_config.resolve())
    if args.command == "client":
        from linker_lerobot.scripts.pi05_service import recorded_client

        recorded_client(cfg, args.offline)
        return
    machine = None
    # Serving initializes CUDA on its persistent model worker. Even the small
    # hardware-check GEMM must not create an extra main-thread cuBLAS workspace.
    if args.command not in {"prepare", "serve"}:
        machine = hardware(cfg)
        print(json.dumps(machine, indent=2), flush=True)
    if args.command == "check":
        return
    model, tokenizer, data, hashes = prepare(cfg, args.offline)
    samples = read_observations(cfg, data)
    if args.command == "prepare":
        if cfg.session_config:
            from linker_lerobot.scripts.pi05_service import prepare_session_config

            session, service = prepare_session_config(cfg, model, tokenizer, samples, hashes)
            if args.manifest:
                args.manifest.parent.mkdir(parents=True, exist_ok=True)
                args.manifest.write_text(
                    json.dumps({"session_config": str(session), "service_config": str(service)}, indent=2)
                    + "\n"
                )
        print(f"Assets verified. Ready: {len(samples['task'])} recorded observations.")
        return
    if args.command == "serve":
        from linker_lerobot.scripts.pi05_service import serve

        serve(cfg, model, tokenizer, samples, hashes, machine)
        return
    if args.rtc_compare:
        from linker_lerobot.scripts.pi05_rtc_benchmark import compare_rtc

        compare_rtc(cfg, model, tokenizer, samples, hashes, machine)
    else:
        benchmark(cfg, model, tokenizer, samples, hashes, machine, args.reference)


if __name__ == "__main__":
    main()
