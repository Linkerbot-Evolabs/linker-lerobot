"""Interactive ROI selector: pick the crop rectangle on a real recorded frame
(or a live camera frame) and print the crop params in the exact format the
preprocessor / pipeline expects: [top, left, height, width].

Drag a box, press ENTER/SPACE to confirm (C to cancel). The script prints the
crop params and shows the crop+resize preview.

From a recorded raw dataset (recommended — uses the actual recorded framing):
    python -m lerobot.rl.select_roi \
        --root data/push_lego_0729 \
        --repo_id your-org/so101_push_lego --cat success --episode 0

From the live camera by stable path:
    python -m lerobot.rl.select_roi \
        --camera /dev/v4l/by-id/usb-Wed_Camera_Wed_Camera_20240420112206-video-index0
"""

import argparse
from pathlib import Path

import numpy as np


def _frame_from_dataset(root, repo_id, cat, episode, image_key) -> tuple[np.ndarray, str]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(f"{repo_id}_{cat}", root=Path(root).expanduser() / cat)
    if image_key is None:
        image_key = ds.meta.camera_keys[0]
    g0 = int(ds.meta.episodes[episode]["dataset_from_index"])
    img = ds[g0][image_key]  # CHW float[0,1] torch
    img = (img.numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)  # HWC RGB
    return img, image_key


def _frame_from_camera(device_path) -> tuple[np.ndarray, str]:
    import cv2

    cap = cv2.VideoCapture(str(device_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {device_path}")
    # Grab a few frames to let auto-exposure settle.
    frame = None
    for _ in range(10):
        ok, frame = cap.read()
    cap.release()
    if frame is None:
        raise RuntimeError(f"No frame from camera {device_path}")
    # cv2 gives BGR; convert to RGB for consistency with dataset frames.
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "observation.images.top"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="Base dir holding raw <cat>/ datasets")
    ap.add_argument("--repo_id", help="Base repo id")
    ap.add_argument("--cat", default="success")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--image_key", default=None, help="Defaults to first camera key")
    ap.add_argument("--camera", default=None, help="Device path to grab a live frame instead")
    ap.add_argument("--resize", default="128,128", help="H,W for the preview")
    args = ap.parse_args()

    import cv2

    if args.camera is not None:
        img_rgb, image_key = _frame_from_camera(args.camera)
    else:
        if not (args.root and args.repo_id):
            ap.error("Provide --root and --repo_id (dataset mode) or --camera (live mode).")
        img_rgb, image_key = _frame_from_dataset(args.root, args.repo_id, args.cat, args.episode, args.image_key)

    h, w = img_rgb.shape[:2]
    print(f"frame: key={image_key} size={w}x{h} (WxH)")
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    print("Drag a box, then ENTER/SPACE to confirm (C to cancel).")
    x, y, bw, bh = cv2.selectROI("select ROI", img_bgr, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("select ROI")
    if bw == 0 or bh == 0:
        print("No ROI selected.")
        return

    # cv2 ROI is (x=left, y=top, w=width, h=height). Pipeline wants [top,left,height,width].
    top, left, height, width = int(y), int(x), int(bh), int(bw)
    rh, rw = (int(v) for v in args.resize.split(","))

    print("\n===== crop params =====")
    print(f"  [top, left, height, width] = [{top}, {left}, {height}, {width}]")
    print("\nFor preprocess_dataset.py:")
    print(f"  --crop {image_key}={top},{left},{height},{width} --resize {rh},{rw}")
    print("\nFor env_config.json image_preprocessing.crop_params_dict:")
    print(f'  "{image_key}": [{top}, {left}, {height}, {width}]')

    # Preview: crop + resize.
    crop = img_bgr[top:top + height, left:left + width]
    preview = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA)
    cv2.imshow(f"crop+resize {rw}x{rh} (any key to close)", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
