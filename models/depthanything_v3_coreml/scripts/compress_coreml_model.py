#!/usr/bin/env python3
"""Apply Core ML weight compression to an existing mlprogram package."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any


COMPRESSION_CHOICES = (
    "linear-int8",
    "linear-int4",
    "palettize-4-uniform",
    "palettize-4-kmeans",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compression", choices=COMPRESSION_CHOICES, required=True)
    parser.add_argument("--weight-threshold", type=int, default=2048)
    parser.add_argument("--int4-block-size", type=int, default=32)
    parser.add_argument("--no-overwrite", action="store_true")
    return parser.parse_args()


def compress_model(
    mlmodel: Any,
    *,
    compression: str,
    weight_threshold: int = 2048,
    int4_block_size: int = 32,
) -> Any:
    import coremltools.optimize as cto

    if compression == "linear-int8":
        op_config = cto.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            weight_threshold=weight_threshold,
        )
        config = cto.coreml.OptimizationConfig(global_config=op_config)
        return cto.coreml.linear_quantize_weights(mlmodel, config=config)

    if compression == "linear-int4":
        op_config = cto.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int4",
            granularity="per_block",
            block_size=int4_block_size,
            weight_threshold=weight_threshold,
        )
        config = cto.coreml.OptimizationConfig(global_config=op_config)
        return cto.coreml.linear_quantize_weights(mlmodel, config=config)

    if compression == "palettize-4-uniform":
        op_config = cto.coreml.OpPalettizerConfig(
            mode="uniform",
            nbits=4,
            weight_threshold=weight_threshold,
        )
        config = cto.coreml.OptimizationConfig(global_config=op_config)
        return cto.coreml.palettize_weights(mlmodel, config=config)

    if compression == "palettize-4-kmeans":
        op_config = cto.coreml.OpPalettizerConfig(
            mode="kmeans",
            nbits=4,
            weight_threshold=weight_threshold,
        )
        config = cto.coreml.OptimizationConfig(global_config=op_config)
        return cto.coreml.palettize_weights(mlmodel, config=config)

    raise ValueError(f"Unsupported compression mode: {compression}")


def load_model(path: Path) -> Any:
    import coremltools as ct

    return ct.models.MLModel(str(path), skip_model_load=True)


def save_model(mlmodel: Any, output: Path, overwrite: bool) -> None:
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"{output} exists. Remove it or omit --no-overwrite.")
        if output.is_dir():
            shutil.rmtree(output)
        else:
            output.unlink()
    output.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output))


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    print(f"Loading {input_path}")
    mlmodel = load_model(input_path)
    print(f"Applying {args.compression}")
    compressed = compress_model(
        mlmodel,
        compression=args.compression,
        weight_threshold=args.weight_threshold,
        int4_block_size=args.int4_block_size,
    )
    save_model(compressed, output_path, overwrite=not args.no_overwrite)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
