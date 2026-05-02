#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply Core ML weight compression to an existing mlprogram package."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input .mlpackage path.")
    parser.add_argument("--output", type=Path, required=True, help="Output .mlpackage path.")
    parser.add_argument(
        "--compression",
        choices=(
            "linear-int8",
            "linear-int4",
            "palettize-8",
            "palettize-4",
            "palettize-4-uniform",
        ),
        required=True,
    )
    parser.add_argument(
        "--compute-unit",
        choices=("all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"),
        default="cpu_and_gpu",
    )
    return parser.parse_args()


def resolve_compute_unit(name: str):
    return {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }[name]


def compress_model(model: ct.models.MLModel, compression: str) -> ct.models.MLModel:
    if compression == "linear-int8":
        config = cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(dtype="int8"))
        return cto.linear_quantize_weights(model, config)
    if compression == "linear-int4":
        config = cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(dtype="int4"))
        return cto.linear_quantize_weights(model, config)
    if compression == "palettize-8":
        config = cto.OptimizationConfig(
            global_config=cto.OpPalettizerConfig(mode="kmeans", nbits=8)
        )
        return cto.palettize_weights(model, config)
    if compression == "palettize-4":
        config = cto.OptimizationConfig(
            global_config=cto.OpPalettizerConfig(mode="kmeans", nbits=4)
        )
        return cto.palettize_weights(model, config)
    if compression == "palettize-4-uniform":
        config = cto.OptimizationConfig(
            global_config=cto.OpPalettizerConfig(mode="uniform", nbits=4)
        )
        return cto.palettize_weights(model, config)
    raise ValueError(f"Unsupported compression: {compression}")


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if args.output.exists():
        shutil.rmtree(args.output)

    print(f"[sharp-coreml] loading {args.input}")
    model = ct.models.MLModel(
        str(args.input),
        skip_model_load=True,
        compute_units=resolve_compute_unit(args.compute_unit),
    )
    print(f"[sharp-coreml] applying compression: {args.compression}")
    compressed = compress_model(model, args.compression)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compressed.save(str(args.output))
    print(f"[sharp-coreml] saved {args.output}")


if __name__ == "__main__":
    main()
