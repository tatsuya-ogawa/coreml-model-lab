#!/usr/bin/env python3
"""Run DA3 Python API once and print output shapes for conversion planning."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="depth-anything/DA3-SMALL")
    parser.add_argument("--input", required=True)
    parser.add_argument("--image-size", type=int, default=504)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="runs/api-small")
    parser.add_argument("--export-format", default="mini_npz-depth_vis")
    return parser.parse_args()


def describe_array(name: str, value: object) -> None:
    if value is None:
        return
    array = np.asarray(value)
    finite = array[np.isfinite(array)] if np.issubdtype(array.dtype, np.number) else array
    if np.issubdtype(array.dtype, np.number) and finite.size > 0:
        print(
            f"{name}: shape={array.shape} dtype={array.dtype} "
            f"min={float(np.nanmin(array)):.6f} max={float(np.nanmax(array)):.6f}"
        )
    else:
        print(f"{name}: shape={array.shape} dtype={array.dtype}")


def main() -> None:
    from depth_anything_3.api import DepthAnything3

    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    model = DepthAnything3.from_pretrained(args.model_id).to(args.device)
    prediction = model.inference(
        [args.input],
        process_res=args.image_size,
        export_dir=args.output_dir,
        export_format=args.export_format,
    )

    for name in ("processed_images", "depth", "conf", "extrinsics", "intrinsics", "sky"):
        describe_array(name, getattr(prediction, name, None))

    aux = getattr(prediction, "aux", None)
    if aux:
        print("aux keys:", sorted(aux.keys()))


if __name__ == "__main__":
    main()
