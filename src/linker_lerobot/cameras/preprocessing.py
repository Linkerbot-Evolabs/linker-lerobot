"""RGB geometry shared by training conversion and deployed policies."""

import cv2
import numpy as np


def letterbox_square(image: np.ndarray, size: int) -> np.ndarray:
    """Match the collection training view: area downsampling and centered zero padding."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected RGB HWC uint8")
    if type(size) is not int or size <= 0 or min(image.shape[:2]) <= 0:
        raise ValueError("Image dimensions and target size must be positive")
    h, w = image.shape[:2]
    scale = size / max(h, w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(
        image, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    x, y = (size - width) // 2, (size - height) // 2
    canvas[y : y + height, x : x + width] = resized
    return canvas


def crop_resize_tensor(image, crop, resize):
    """The same CHW float crop/resize kernel for dataset processing and policy inputs."""
    import torchvision.transforms.functional as tvf

    if crop is not None:
        if len(crop) != 4 or any(type(v) is not int for v in crop) or min(crop[2:]) <= 0:
            raise ValueError("crop must be integer [x, y, width, height] with positive size")
        x, y, width, height = crop
        image = tvf.crop(image, y, x, height, width)
    if resize is not None:
        if len(resize) != 2 or any(type(v) is not int or v <= 0 for v in resize):
            raise ValueError("resize must be positive integer [width, height]")
        image = tvf.resize(image, [resize[1], resize[0]], antialias=True)
    return image


def image_pipeline(semantics):
    """Compile recorded geometry into per-camera operations; unknown chains fail closed."""
    pre = semantics["preprocessing"]
    final = {key: value["shape"] for key, value in semantics["images"].items()}
    source = pre.get("source_images")
    operations = pre.get("operations", [])
    if source is None:
        if operations or pre.get("image_resize_mode") == "letterbox":
            raise ValueError("Recorded image preprocessing lacks source geometry")
        source = final
    plans, current = {}, {}
    for key, shape in source.items():
        if len(shape) != 3 or shape[2] != 3 or any(type(v) is not int or v <= 0 for v in shape):
            raise ValueError("Invalid preprocessing source image geometry")
        plans[key] = [{"operation": "source", "shape": list(shape)}]
        current[key] = list(shape)
    mode = pre.get("image_resize_mode")
    if mode not in (None, "letterbox"):
        raise ValueError(f"Unknown recorded image preprocessing: {mode}")
    if mode == "letterbox":
        size = pre.get("image_size")
        if type(size) is not int or size <= 0:
            raise ValueError("Recorded letterbox size is missing")
        for key in current:
            plans[key].append({"operation": "letterbox", "size": size})
            current[key] = [size, size, 3]
    metadata_only = {
        "resample",
        "trim",
        "trim_episode",
        "delete_episodes",
        "split",
        "refresh_annotations",
        "merge",
        "remove_features",
        "fk_augment",
        "v30_to_v21",
    }
    for operation in operations:
        name, parameters = operation.get("operation"), operation.get("parameters", {})
        if name in metadata_only:
            continue
        if name != "crop_resize":
            raise ValueError(f"Unsupported recorded preprocessing operation: {name}")
        if (
            parameters.get("version") != 1
            or parameters.get("interpolation") != "bilinear"
            or parameters.get("antialias") is not True
            or parameters.get("padding") != "zero_outside_bounds"
        ):
            raise ValueError("Unsupported crop/resize implementation")
        inputs, outputs = parameters.get("input_images"), parameters.get("output_images")
        if not inputs or not outputs:
            raise ValueError("Recorded crop/resize lacks source/output geometry")
        crop, resize = parameters.get("crop"), parameters.get("resize")
        if crop is None and resize is None:
            raise ValueError("Recorded crop/resize has no transform")
        for size, length, label in ((crop, 4, "crop"), (resize, 2, "resize")):
            if size is not None and (
                len(size) != length or any(type(v) is not int for v in size) or min(size[-2:]) <= 0
            ):
                raise ValueError(f"Invalid recorded {label}")
        cameras = parameters.get("cameras")
        if not isinstance(cameras, list) or len(cameras) != len(set(cameras)) or not cameras:
            raise ValueError("Recorded crop/resize requires explicit camera keys")
        for key in cameras:
            if key not in current or inputs.get(key) != current[key]:
                raise ValueError("Recorded image transform chain has mismatched input geometry")
            height, width = current[key][:2]
            if crop is not None:
                width, height = crop[2:]
            if resize is not None:
                width, height = resize
            shape = [height, width, 3]
            if outputs.get(key) != shape:
                raise ValueError("Recorded image transform output geometry differs from parameters")
            plans[key].append({"operation": name, "crop": crop, "resize": resize})
            current[key] = shape
    if any(current.get(key) != shape for key, shape in final.items()):
        raise ValueError("Final preprocessing geometry differs from training images")
    return {key: plans[key] for key in final}


def replay_image_pipeline(image, operations):
    if image.dtype != np.uint8 or image.ndim != 3 or list(image.shape) != operations[0]["shape"]:
        raise ValueError("Live camera geometry differs from the recorded preprocessing input")
    result = image
    for operation in operations[1:]:
        if operation["operation"] == "letterbox":
            result = letterbox_square(result, operation["size"])
        elif operation["operation"] == "crop_resize":
            import torch

            tensor = torch.from_numpy(np.array(result, copy=True)).permute(2, 0, 1).float() / 255.0
            tensor = crop_resize_tensor(tensor, operation["crop"], operation["resize"])
            result = (tensor.clamp(0, 1).permute(1, 2, 0) * 255.0).round().to(torch.uint8).numpy()
        else:
            raise ValueError("Unsupported compiled image operation")
    return np.array(result, copy=True)
