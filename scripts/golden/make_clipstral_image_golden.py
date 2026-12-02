"""Clipstral (Mistral Multimodal Embed) image preprocessing golden data for the Swift port.

Runs the publisher's own transform (image_transforms.py of the pinned model snapshot: keep_ratio, cv2 INTER_AREA,
CLIP normalization) on the synthetic fixtures in Tests/Fixtures/images at 448 px (images) and 224 px (video
frames), and records per case the target size, the SHA-256 of PIL's decoded RGB source, of the resized [0, 1]
float32 image (HWC, little endian; cv2.resize output) and of the normalized float32 tensor (CHW). Two extra
fixtures cover OpenCV's integer-scale fast path (896 x 448) and the same-size copy (448 x 336).

Usage (venv with numpy pillow opencv-python-headless torch torchvision):
    python -I scripts/golden/make_clipstral_image_golden.py <model snapshot dir> Tests/Fixtures/images
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

snapshot, out = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("image_transforms", snapshot / "image_transforms.py")
transforms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transforms)


def sha(array, dtype):
    return hashlib.sha256(np.ascontiguousarray(array, dtype).tobytes()).hexdigest()


def picture(w, h):
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x * 255 // max(w - 1, 1), y * 255 // max(h - 1, 1), ((x // 7 + y // 5) % 2) * 200 + 20], -1)
    img[h // 3: h // 2, w // 4: w // 2] = [250, 10, 10]
    return Image.fromarray(img.astype(np.uint8), "RGB")


picture(896, 448).save(out / "even_896x448.png", optimize=True)
picture(448, 336).save(out / "same_448x336.png", optimize=True)

FILES = ["up_320x240.png", "down_1600x1200.png", "tiny_1x1.png", "strip_3000x10.png", "tall_10x3000.png",
         "odd_47x1000.png", "exact_960x672.png", "noise_97x61.png", "noise_401x299.jpg", "rgb_97x61_s2_b.jpg",
         "rgb_301x3_s0_p.jpg", "grey_b.jpg", "even_896x448.png", "same_448x336.png"]
records = []
for name in FILES:
    src = Image.open(out / name)
    src.load()
    src = src.convert("RGB")
    rgb = np.asarray(src)
    for size in (448, 224):
        transform = transforms.build_transform("keep_ratio", size, use_cv2_resize=True)
        tensor = transform(src).numpy()  # [3, H, W] normalized
        h, w = tensor.shape[1:]
        unit = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div(255)  # _to_float_tensor
        resized = transforms._cv2_resize(unit, h, w).permute(1, 2, 0).numpy()  # HWC
        mean = np.asarray(transforms.IMAGE_MEAN, np.float32)[:, None, None]
        std = np.asarray(transforms.IMAGE_STD, np.float32)[:, None, None]
        assert np.array_equal((resized.transpose(2, 0, 1) - mean) / std, tensor)
        records.append({"file": name, "size": size, "source_width": rgb.shape[1], "source_height": rgb.shape[0],
                        "source_sha256": sha(rgb, np.uint8), "width": int(w), "height": int(h),
                        "resized_sha256": sha(resized, "<f4"), "normalized_sha256": sha(tensor, "<f4")})

(out / "clipstral-golden.json").write_text(json.dumps({
    "generator": f"mistralai/Mistral-Multimodal-Embed-1B image_transforms.py "
                 f"(sha256 {hashlib.sha256((snapshot / 'image_transforms.py').read_bytes()).hexdigest()[:16]}), opencv-python {cv2.__version__}, torch {torch.__version__}, "
                 f"Pillow {Image.__version__}, numpy {np.__version__}",
    "cases": records}, indent=1) + "\n")
print(len(records), "cases", file=sys.stderr)
