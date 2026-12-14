"""Offline dataset preprocessor: crop + resize raw camera images to produce a
training dataset, copying all other fields (action, reward, done, state, ...)
unchanged, while honoring the review manifest (delete / move episodes).

Records are collected at full camera resolution (image_preprocessing=null in
env_config.json). This script bakes the ROI crop + resize into a NEW dataset so
the policy trains on exactly the pixels it will see, while the raw dataset stays
untouched for future re-cropping.

It consumes the outputs of `review_dataset.py`:
  - review_decisions.json : per (scene, episode) keep / delete / move:<scene>
  - roi.json              : crop_params_dict + resize_size

Reads:  <src_root>/<cat>   (repo_id "<repo_id>_<cat>", raw HxW images)
Writes: <dst_root>/<cat>  (repo_id "<repo_id>_<cat>", cropped+resized images),
        aggregating each target scene from its kept episodes plus any episodes
        moved into it from other scenes.

Example:
    python -m lerobot.rl.preprocess_dataset \\
        --src_root data/push_lego_raw \\
        --dst_root data/push_lego_train \\
        --repo_id your-org/so101_push_lego
    # crop/resize come from <src_root>/roi.json unless overridden with --crop/--resize
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as F

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES

CATS = ["success", "near_success", "failure"]


def _parse_crop(s: str) -> tuple[str, tuple[int, int, int, int]]:
    """'observation.images.top=131,20,240,493' -> (key, (top,left,height,width))."""
    key, vals = s.split("=")
    t, l, h, w = (int(x) for x in vals.split(","))
    return key, (t, l, h, w)


def _load_roi(path: Path):
    """Return (crop_params: dict[key->(t,l,h,w)], resize_size: (H,W)) or (None, None)."""
    if not path.is_file():
        return None, None
    data = json.loads(path.read_text())
    crop = {k: tuple(int(x) for x in v) for k, v in data.get("crop_params_dict", {}).items()}
    rs = data.get("resize_size")
    resize = (int(rs[0]), int(rs[1])) if rs else None
    return crop, resize


def _load_decisions(path: Path) -> dict:
    """Return {scene: {ep_index(int): action}}. Missing file -> all keep."""
    decisions = {c: {} for c in CATS}
    if path.is_file():
        data = json.loads(path.read_text())
        for c in CATS:
            decisions[c] = {int(k): v for k, v in data.get(c, {}).items()}
        print(f"Loaded review decisions from {path}")
    else:
        print(f"No decisions file at {path} — keeping every episode.")
    return decisions


def _clear_category_outputs(dst_root: Path) -> None:
    """Remove only generated category directories, preserving raw data and all/."""
    for target in CATS:
        dst_dir = dst_root / target
        if dst_dir.exists():
            print(f"[{target}] --force: removing existing output {dst_dir}")
            shutil.rmtree(dst_dir)


def _new_features(src: LeRobotDataset, image_keys, rh, rw) -> dict:
    default_keys = set(DEFAULT_FEATURES)
    feats = {}
    for k, ft in src.meta.features.items():
        if k in default_keys:
            continue
        if k in image_keys:
            c = ft["shape"][0]  # channel-first (C, H, W)
            feats[k] = {"dtype": ft["dtype"], "shape": (c, rh, rw), "names": ft.get("names")}
        else:
            # Tuple-ify: features loaded from info.json have list shapes, but
            # add_frame validates against value.shape (a tuple); list != tuple.
            shape = tuple(ft["shape"])
            names = ft.get("names")
            # Drop the trailing gripper dim from action (4 -> 3). The author's
            # TD3+BC / TD3 architecture uses a 3-D continuous action (delta_x/y/z)
            # with continuous_action_dim = output_features[ACTION].shape[0] = 3.
            # The recorded gripper channel is constant (unused for push tasks);
            # keeping it would mismatch the policy's action head at train time.
            if k == "action" and shape == (4,):
                shape = (3,)
                if isinstance(names, dict):
                    names = {n: i for n, i in names.items() if n != "gripper"}
            feats[k] = {"dtype": ft["dtype"], "shape": shape, "names": names}
    return feats


def _copy_episode(src: LeRobotDataset, ep: int, dst: LeRobotDataset, image_keys, copy_keys,
                  crop_params, resize_size, idx_to_task):
    info = src.meta.episodes[ep]
    g0, g1 = int(info["dataset_from_index"]), int(info["dataset_to_index"])
    for gi in range(g0, g1):
        item = src[gi]
        frame = {}
        for k in image_keys:
            img = item[k]  # CHW float[0,1]
            if k in crop_params:
                img = F.crop(img, *crop_params[k])
            img = F.resize(img, list(resize_size), antialias=True)
            frame[k] = img.clamp(0.0, 1.0)
        for k in copy_keys:
            v = item[k]
            v = v.numpy() if torch.is_tensor(v) else np.asarray(v)
            exp = dst.meta.features[k]["dtype"]
            if exp not in ("image", "video", "string"):
                v = v.astype(exp)
                # Drop the trailing gripper channel so action matches the 3-D
                # continuous policy head (see _new_features). Must slice BEFORE the
                # reshape below, which targets the destination's (3,) shape.
                if k == "action" and v.shape[-1] == 4:
                    v = v[..., :3]
                # Indexing src[gi] squeezes 1-element features to scalars (shape ()),
                # but add_frame validates against the declared shape (e.g. (1,) for
                # next.reward/next.done/discrete_penalty). Reshape to match; element
                # count is identical so this is a no-op for already-correct shapes.
                v = v.reshape(dst.meta.features[k]["shape"])
            frame[k] = v
        ti = item["task_index"]
        frame["task"] = idx_to_task[int(ti.item() if torch.is_tensor(ti) else ti)]
        dst.add_frame(frame)
    dst.save_episode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src_root", required=True, help="Base dir holding raw <cat>/ datasets")
    ap.add_argument("--dst_root", required=True, help="Base dir to write processed <cat>/ datasets")
    ap.add_argument("--repo_id", required=True, help="Base repo id (categories append _success etc.)")
    ap.add_argument("--crop", action="append", default=[],
                    help="key=top,left,height,width (repeatable). Overrides roi.json.")
    ap.add_argument("--resize", default=None, help="H,W. Overrides roi.json.")
    ap.add_argument("--decisions", default=None, help="Path to review_decisions.json (default <src_root>/)")
    ap.add_argument("--roi", default=None, help="Path to roi.json (default <src_root>/)")
    ap.add_argument("--image_writer_threads", type=int, default=4)
    ap.add_argument(
        "--force",
        action="store_true",
        help="Remove existing success/near_success/failure outputs before rebuilding",
    )
    args = ap.parse_args()

    src_root = Path(args.src_root).expanduser()
    dst_root = Path(args.dst_root).expanduser()

    # Resolve crop/resize: CLI overrides roi.json.
    roi_path = Path(args.roi).expanduser() if args.roi else src_root / "roi.json"
    roi_crop, roi_resize = _load_roi(roi_path)
    crop_params = dict(_parse_crop(c) for c in args.crop) if args.crop else (roi_crop or {})
    if args.resize:
        rh, rw = (int(x) for x in args.resize.split(","))
    elif roi_resize:
        rh, rw = roi_resize
    else:
        raise SystemExit("No resize given: provide --resize H,W or a roi.json with resize_size.")
    resize_size = (rh, rw)

    decisions = _load_decisions(Path(args.decisions).expanduser() if args.decisions else src_root / "review_decisions.json")

    print(f"crop_params = {crop_params}")
    print(f"resize_size = {resize_size}\n")

    # Load all source scenes and build target assignment: which (src_cat, ep) go
    # to which output scene (after delete/move).
    src_ds = {}
    for cat in CATS:
        d = src_root / cat
        if d.is_dir():
            try:
                ds = LeRobotDataset(f"{args.repo_id}_{cat}", root=d)
                if ds.meta.total_episodes > 0:
                    src_ds[cat] = ds
            except Exception as e:
                print(f"[{cat}] skip load: {e}")

    if not src_ds:
        raise SystemExit(f"No source datasets found under {src_root}")

    assignment = {c: [] for c in CATS}  # target_cat -> list[(src_cat, ep)]
    n_del = 0
    for cat, ds in src_ds.items():
        for ep in range(ds.meta.total_episodes):
            action = decisions[cat].get(ep, "keep")
            if action == "delete":
                n_del += 1
                continue
            target = action.split(":", 1)[1] if str(action).startswith("move:") else cat
            if target not in CATS:
                raise SystemExit(f"Bad move target '{target}' for {cat} ep {ep}")
            assignment[target].append((cat, ep))
    print(f"Deleting {n_del} episode(s). Target counts: "
          + ", ".join(f"{c}={len(assignment[c])}" for c in CATS) + "\n")

    # Feature schema is shared across scenes; derive from any source.
    ref = next(iter(src_ds.values()))
    image_keys = list(ref.meta.camera_keys)
    new_features = _new_features(ref, image_keys, rh, rw)
    copy_keys = [k for k in new_features if k not in image_keys]

    if args.force:
        _clear_category_outputs(dst_root)

    for target in CATS:
        items = assignment[target]
        if not items:
            continue
        dst_dir = dst_root / target
        if dst_dir.exists():
            raise FileExistsError(
                f"[{target}] destination {dst_dir} already exists — refusing to overwrite. "
                f"Remove it or choose a different --dst_root."
            )
        dst = LeRobotDataset.create(
            f"{args.repo_id}_{target}", ref.fps, root=dst_dir, use_videos=True,
            image_writer_threads=args.image_writer_threads, image_writer_processes=0,
            features=new_features,
        )
        for i, (src_cat, ep) in enumerate(items):
            src = src_ds[src_cat]
            idx_to_task = {int(idx): t for t, idx in src.meta.tasks["task_index"].items()}
            _copy_episode(src, ep, dst, image_keys, copy_keys, crop_params, resize_size, idx_to_task)
            tag = f" (moved from {src_cat})" if src_cat != target else ""
            print(f"[{target}] {i + 1}/{len(items)}  src={src_cat} ep{ep}{tag}")
        dst.stop_image_writer()
        dst.finalize()
        print(f"[{target}] wrote {len(items)} episodes -> {dst_dir}\n")

    print("Done. Training dataset written to", dst_root)


if __name__ == "__main__":
    main()
