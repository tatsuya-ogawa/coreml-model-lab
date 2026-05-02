#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


class SharpCoreMLWrapper(nn.Module):
    def __init__(self, predictor: nn.Module) -> None:
        super().__init__()
        self.predictor = predictor

    def forward(
        self,
        image: torch.Tensor,
        disparity_factor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gaussians = self.predictor(image, disparity_factor)
        return (
            gaussians.mean_vectors,
            gaussians.singular_values,
            gaussians.quaternions,
            gaussians.colors,
            gaussians.opacities,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Apple's SHARP PyTorch checkpoint to a Core ML mlpackage."
    )
    parser.add_argument("--repo-dir", type=Path, required=True, help="apple/ml-sharp checkout.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="SHARP .pt checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="Output .mlpackage path.")
    parser.add_argument(
        "--minimum-deployment-target",
        default="iOS17",
        help="coremltools target enum name, such as iOS17 or macOS14.",
    )
    parser.add_argument("--precision", choices=("float16", "float32"), default="float16")
    parser.add_argument(
        "--compute-unit",
        choices=("all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"),
        default="cpu_and_gpu",
    )
    parser.add_argument("--trace-device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--image-size", type=int, default=1536)
    parser.add_argument("--disparity-factor", type=float, default=1.0)
    parser.add_argument(
        "--compression",
        choices=(
            "none",
            "linear-int8",
            "linear-int4",
            "palettize-8",
            "palettize-4",
            "palettize-4-uniform",
        ),
        default="none",
        help="Optional Core ML weight compression. This is not FP8/FP4 activation compute.",
    )
    parser.add_argument(
        "--skip-model-load",
        choices=("0", "1"),
        default="1",
        help="Set to 1 to avoid Core ML runtime compilation/loading during conversion.",
    )
    return parser.parse_args()


def resolve_coreml_target(ct, name: str):
    if not hasattr(ct.target, name):
        available = sorted(
            value for value in dir(ct.target) if value.startswith(("iOS", "macOS", "watchOS", "tvOS"))
        )
        raise ValueError(
            f"Unknown Core ML deployment target '{name}'. Available examples: "
            + ", ".join(available[-12:])
        )
    return getattr(ct.target, name)


def resolve_compute_unit(ct, name: str):
    return {
        "all": ct.ComputeUnit.ALL,
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_gpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }[name]


def main() -> None:
    args = parse_args()
    repo_src = args.repo_dir / "src"
    if not repo_src.is_dir():
        raise FileNotFoundError(f"Could not find ml-sharp src directory: {repo_src}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Could not find checkpoint: {args.checkpoint}")

    sys.path.insert(0, str(repo_src))

    import coremltools as ct
    from sharp.models import PredictorParams, create_predictor

    if args.trace_device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS tracing requested, but torch.backends.mps is not available.")

    device = torch.device(args.trace_device)
    torch.set_grad_enabled(False)

    print("[sharp-coreml] loading SHARP model")
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval().to(device)

    wrapper = SharpCoreMLWrapper(predictor).eval().to(device)
    image = torch.rand(1, 3, args.image_size, args.image_size, dtype=torch.float32, device=device)
    disparity_factor = torch.tensor([args.disparity_factor], dtype=torch.float32, device=device)

    print("[sharp-coreml] tracing PyTorch model")
    traced = torch.jit.trace(wrapper, (image, disparity_factor), strict=False, check_trace=False)
    traced.eval()

    output_names = [
        "mean_vectors",
        "singular_values",
        "quaternions",
        "colors",
        "opacities",
    ]
    with torch.no_grad():
        traced_outputs = traced(image, disparity_factor)
    for name, tensor in zip(output_names, traced_outputs):
        print(f"[sharp-coreml] traced output {name}: {tuple(tensor.shape)}")

    compute_precision = ct.precision.FLOAT16 if args.precision == "float16" else ct.precision.FLOAT32
    minimum_deployment_target = resolve_coreml_target(ct, args.minimum_deployment_target)

    print("[sharp-coreml] running coremltools conversion")
    mlmodel = ct.convert(
        traced,
        source="pytorch",
        convert_to="mlprogram",
        minimum_deployment_target=minimum_deployment_target,
        compute_units=resolve_compute_unit(ct, args.compute_unit),
        compute_precision=compute_precision,
        skip_model_load=args.skip_model_load == "1",
        inputs=[
            ct.TensorType(name="image", shape=image.shape, dtype=np.float32),
            ct.TensorType(name="disparity_factor", shape=disparity_factor.shape, dtype=np.float32),
        ],
        outputs=[ct.TensorType(name=name) for name in output_names],
    )

    if args.compression != "none":
        import coremltools.optimize.coreml as cto

        print(f"[sharp-coreml] applying weight compression: {args.compression}")
        if args.compression == "linear-int8":
            config = cto.OptimizationConfig(
                global_config=cto.OpLinearQuantizerConfig(dtype="int8")
            )
            mlmodel = cto.linear_quantize_weights(mlmodel, config)
        elif args.compression == "linear-int4":
            config = cto.OptimizationConfig(
                global_config=cto.OpLinearQuantizerConfig(dtype="int4")
            )
            mlmodel = cto.linear_quantize_weights(mlmodel, config)
        elif args.compression == "palettize-8":
            config = cto.OptimizationConfig(
                global_config=cto.OpPalettizerConfig(mode="kmeans", nbits=8)
            )
            mlmodel = cto.palettize_weights(mlmodel, config)
        elif args.compression == "palettize-4":
            config = cto.OptimizationConfig(
                global_config=cto.OpPalettizerConfig(mode="kmeans", nbits=4)
            )
            mlmodel = cto.palettize_weights(mlmodel, config)
        elif args.compression == "palettize-4-uniform":
            config = cto.OptimizationConfig(
                global_config=cto.OpPalettizerConfig(mode="uniform", nbits=4)
            )
            mlmodel = cto.palettize_weights(mlmodel, config)
        else:
            raise ValueError(f"Unhandled compression: {args.compression}")

    mlmodel.author = "Apple ml-sharp, converted with coremltools"
    mlmodel.license = "See apple/ml-sharp LICENSE and LICENSE_MODEL."
    mlmodel.short_description = (
        "SHARP Gaussian predictor. Input image is RGB NCHW float32 in [0, 1], "
        "resized to the traced square resolution. disparity_factor is f_px / original_width."
    )
    mlmodel.input_description["image"] = (
        "RGB tensor, shape [1, 3, image_size, image_size], values in [0, 1]."
    )
    mlmodel.input_description["disparity_factor"] = (
        "Single float tensor containing focal_length_px / original_image_width."
    )
    mlmodel.output_description["mean_vectors"] = "Predicted Gaussian means in SHARP NDC space."
    mlmodel.output_description["singular_values"] = "Predicted Gaussian scales."
    mlmodel.output_description["quaternions"] = "Predicted Gaussian orientations."
    mlmodel.output_description["colors"] = "Predicted Gaussian colors in linear RGB."
    mlmodel.output_description["opacities"] = "Predicted Gaussian opacities."

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(args.output))
    print(f"[sharp-coreml] saved {args.output}")


if __name__ == "__main__":
    main()
