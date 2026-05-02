#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the SHARP Core ML package on one image and export a .ply."
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to .mlpackage/.mlmodelc.")
    parser.add_argument("--input", type=Path, required=True, help="Input image path.")
    parser.add_argument("--output", type=Path, required=True, help="Output .ply path.")
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(".external/ml-sharp"),
        help="apple/ml-sharp checkout, used only for PLY postprocessing helpers.",
    )
    parser.add_argument(
        "--compute-unit",
        choices=("all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"),
        default="cpu_and_gpu",
    )
    parser.add_argument("--image-size", type=int, default=1536)
    return parser.parse_args()


def compute_unit(ct_module, name: str):
    return {
        "all": ct_module.ComputeUnit.ALL,
        "cpu_only": ct_module.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct_module.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct_module.ComputeUnit.CPU_AND_NE,
    }[name]


def exif_float(exif: Image.Exif, tag: int) -> float | None:
    value = exif.get(tag)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def focal_length_px(path: Path, width: int, height: int) -> float:
    with Image.open(path) as image:
        exif = image.getexif()
        f_35mm = exif_float(exif, 41989)  # FocalLengthIn35mmFilm
        if f_35mm is None or f_35mm < 1.0:
            f_35mm = exif_float(exif, 37386)  # FocalLength
            if f_35mm is None:
                f_35mm = 30.0
            if f_35mm < 10.0:
                f_35mm *= 8.4
    return f_35mm * math.sqrt(width * width + height * height) / math.sqrt(36 * 36 + 24 * 24)


def load_rgb_for_sharp(path: Path, image_size: int) -> tuple[np.ndarray, int, int, float]:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        f_px = focal_length_px(path, width, height)
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        image_np = np.asarray(image, dtype=np.float32) / 255.0

    # Core ML input follows the converted model: NCHW RGB float32.
    image_nchw = np.transpose(image_np, (2, 0, 1))[None, ...].astype(np.float32)
    return image_nchw, width, height, f_px


def main() -> None:
    args = parse_args()
    repo_src = args.repo_dir / "src"
    if not repo_src.is_dir():
        raise FileNotFoundError(f"Could not find ml-sharp src directory: {repo_src}")
    if not args.model.exists():
        raise FileNotFoundError(f"Could not find Core ML model: {args.model}")
    if not args.input.is_file():
        raise FileNotFoundError(f"Could not find input image: {args.input}")

    sys.path.insert(0, str(repo_src))
    from sharp.utils.gaussians import Gaussians3D, save_ply, unproject_gaussians

    image, width, height, f_px = load_rgb_for_sharp(args.input, args.image_size)
    disparity_factor = np.array([f_px / width], dtype=np.float32)

    print(f"[example] loading model: {args.model}")
    model = ct.models.MLModel(str(args.model), compute_units=compute_unit(ct, args.compute_unit))

    print(f"[example] running prediction on {args.input}")
    prediction = model.predict(
        {
            "image": image,
            "disparity_factor": disparity_factor,
        }
    )

    gaussians_ndc = Gaussians3D(
        mean_vectors=torch.from_numpy(prediction["mean_vectors"]).float(),
        singular_values=torch.from_numpy(prediction["singular_values"]).float(),
        quaternions=torch.from_numpy(prediction["quaternions"]).float(),
        colors=torch.from_numpy(prediction["colors"]).float(),
        opacities=torch.from_numpy(prediction["opacities"]).float(),
    )

    intrinsics = torch.tensor(
        [
            [f_px, 0.0, width / 2.0, 0.0],
            [0.0, f_px, height / 2.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= args.image_size / width
    intrinsics_resized[1] *= args.image_size / height

    print("[example] unprojecting Gaussians and writing PLY")
    gaussians = unproject_gaussians(
        gaussians_ndc,
        torch.eye(4, dtype=torch.float32),
        intrinsics_resized,
        (args.image_size, args.image_size),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_ply(gaussians, f_px, (height, width), args.output)
    print(f"[example] wrote {args.output}")


if __name__ == "__main__":
    main()
