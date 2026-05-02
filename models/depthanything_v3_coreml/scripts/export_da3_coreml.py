#!/usr/bin/env python3
"""Export Depth Anything 3 depth-only Core ML mlprogram models.

This script intentionally converts only the torch model forward pass. Image I/O,
resize, normalization, visualization, and 3D exports stay outside the Core ML
model so Swift can benchmark the deployable path directly.
"""

from __future__ import annotations

import argparse
import json
import shutil
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch


DEPTH_LAYOUTS = {"bnhw1", "bn1hw", "b1hw", "bhw1", "bhw"}
CONF_LAYOUTS = {"bnhw", "bnhw1", "bn1hw", "b1hw", "bhw1", "bhw"}


class DepthOnlyWrapper(torch.nn.Module):
    """Wrap DA3's internal model as image NCHW -> depth map."""

    def __init__(
        self,
        da3_model: torch.nn.Module,
        depth_layout: str,
        include_confidence: bool,
        conf_layout: str | None,
        ref_view_strategy: str,
    ) -> None:
        super().__init__()
        if depth_layout not in DEPTH_LAYOUTS:
            raise ValueError(f"Unsupported depth layout: {depth_layout}")
        if include_confidence and conf_layout not in CONF_LAYOUTS:
            raise ValueError(f"Unsupported confidence layout: {conf_layout}")
        self.da3_model = da3_model
        self.depth_layout = depth_layout
        self.include_confidence = include_confidence
        self.conf_layout = conf_layout
        self.ref_view_strategy = ref_view_strategy

    def forward(self, image: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        image = image.unsqueeze(1)
        output = self.da3_model(
            image,
            None,
            None,
            [],
            False,
            False,
            self.ref_view_strategy,
        )
        depth = self._extract_depth(output["depth"])
        if not self.include_confidence:
            return depth
        conf = self._extract_conf(output["depth_conf"])
        return depth, conf

    def _extract_depth(self, depth: torch.Tensor) -> torch.Tensor:
        if self.depth_layout == "bnhw1":
            return depth[:, 0, :, :, 0]
        if self.depth_layout == "bn1hw":
            return depth[:, 0, 0, :, :]
        if self.depth_layout == "b1hw":
            return depth[:, 0, :, :]
        if self.depth_layout == "bhw1":
            return depth[:, :, :, 0]
        return depth

    def _extract_conf(self, conf: torch.Tensor) -> torch.Tensor:
        if self.conf_layout == "bnhw":
            return conf[:, 0, :, :]
        if self.conf_layout == "bnhw1":
            return conf[:, 0, :, :, 0]
        if self.conf_layout == "bn1hw":
            return conf[:, 0, 0, :, :]
        if self.conf_layout == "b1hw":
            return conf[:, 0, :, :]
        if self.conf_layout == "bhw1":
            return conf[:, :, :, 0]
        return conf


class MetricDepthWrapper(DepthOnlyWrapper):
    """Wrap DA3Metric as image NCHW + focal pixels -> metric depth in meters."""

    def __init__(
        self,
        da3_model: torch.nn.Module,
        depth_layout: str,
        ref_view_strategy: str,
        metric_scale_factor: float,
    ) -> None:
        super().__init__(
            da3_model=da3_model,
            depth_layout=depth_layout,
            include_confidence=False,
            conf_layout=None,
            ref_view_strategy=ref_view_strategy,
        )
        self.metric_scale_factor = metric_scale_factor

    def forward(self, image: torch.Tensor, focal_pixels: torch.Tensor) -> torch.Tensor:
        raw_depth = super().forward(image)
        focal = focal_pixels.reshape(1, 1, 1).to(dtype=raw_depth.dtype, device=raw_depth.device)
        return raw_depth * (focal / self.metric_scale_factor)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="depth-anything/DA3-SMALL")
    parser.add_argument("--image-size", type=int, default=504)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--output", default="dist/DA3SmallDepth.mlpackage")
    parser.add_argument("--input-name", default="image")
    parser.add_argument("--focal-input-name", default="focal_pixels")
    parser.add_argument("--target", default="iOS17")
    parser.add_argument("--precision", choices=["float16", "float32"], default="float16")
    parser.add_argument(
        "--compute-unit",
        choices=["cpu_only", "cpu_and_gpu", "cpu_and_ne", "all"],
        default="cpu_and_gpu",
    )
    parser.add_argument(
        "--compression",
        choices=["none", "linear-int8", "linear-int4", "palettize-4-uniform", "palettize-4-kmeans"],
        default="none",
    )
    parser.add_argument("--include-confidence", action="store_true")
    parser.add_argument("--metric-depth", action="store_true")
    parser.add_argument("--metric-scale-factor", type=float, default=300.0)
    parser.add_argument("--disable-sky-postprocess", action="store_true")
    parser.add_argument("--ref-view-strategy", default="saddle_balanced")
    parser.add_argument("--trace-check", action="store_true")
    parser.add_argument("--no-overwrite", action="store_true")
    parser.add_argument("--weight-threshold", type=int, default=2048)
    parser.add_argument("--int4-block-size", type=int, default=32)
    args = parser.parse_args()
    if args.metric_depth and args.include_confidence:
        parser.error("--metric-depth and --include-confidence cannot be combined")
    return args


def target_from_name(ct: Any, name: str) -> Any:
    normalized = name.replace(".", "_")
    if not hasattr(ct.target, normalized):
        available = sorted(attr for attr in dir(ct.target) if attr.startswith(("iOS", "macOS")))
        raise ValueError(f"Unsupported target {name!r}. Available targets include: {', '.join(available)}")
    return getattr(ct.target, normalized)


def compute_unit_from_name(ct: Any, name: str) -> Any:
    mapping = {
        "cpu_only": "CPU_ONLY",
        "cpu_and_gpu": "CPU_AND_GPU",
        "cpu_and_ne": "CPU_AND_NE",
        "all": "ALL",
    }
    return getattr(ct.ComputeUnit, mapping[name])


def precision_from_name(ct: Any, name: str) -> Any:
    if name == "float16":
        return ct.precision.FLOAT16
    return ct.precision.FLOAT32


def detect_depth_layout(tensor: torch.Tensor) -> str:
    shape = tuple(tensor.shape)
    if tensor.ndim == 5:
        if shape[-1] == 1:
            return "bnhw1"
        if shape[2] == 1:
            return "bn1hw"
    if tensor.ndim == 4:
        if shape[1] == 1:
            return "b1hw"
        if shape[-1] == 1:
            return "bhw1"
    if tensor.ndim == 3:
        return "bhw"
    raise ValueError(f"Cannot infer depth output layout from shape {shape}")


def detect_conf_layout(tensor: torch.Tensor) -> str:
    shape = tuple(tensor.shape)
    if tensor.ndim == 5:
        if shape[-1] == 1:
            return "bnhw1"
        if shape[2] == 1:
            return "bn1hw"
    if tensor.ndim == 4:
        if shape[1] == 1:
            return "b1hw"
        return "bnhw"
    if tensor.ndim == 3:
        return "bhw"
    raise ValueError(f"Cannot infer confidence output layout from shape {shape}")


def load_depth_anything(model_id: str) -> torch.nn.Module:
    model_path = Path(model_id)
    if model_path.exists():
        return load_depth_anything_from_local_dir(model_path)

    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(model_id).to("cpu")
    model.eval()
    return model.model.eval()


def load_depth_anything_from_local_dir(model_dir: Path) -> torch.nn.Module:
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    from depth_anything_3.cfg import create_object

    config_path = model_dir / "config.json"
    weights_path = model_dir / "model.safetensors"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing local Hugging Face config: {config_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing local Hugging Face weights: {weights_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if "config" not in payload:
        raise KeyError(f"{config_path} does not contain a 'config' object")

    model = create_object(OmegaConf.create(payload["config"]))
    state_dict = load_file(str(weights_path), device="cpu")
    state_dict = {
        key.removeprefix("model."): value
        for key, value in state_dict.items()
    }
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    allowed_missing = [
        key for key in missing
        if key.startswith("head.scratch.output_conv2_aux.")
    ]
    if unexpected or len(allowed_missing) != len(missing):
        raise RuntimeError(
            "Could not load DA3 weights cleanly. "
            f"missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    if missing:
        print(
            "Warning: ignoring missing auxiliary ray-head normalization weights: "
            f"{missing[:8]}"
        )
    return model.to("cpu").eval()


def probe_model(
    da3_model: torch.nn.Module,
    example: torch.Tensor,
    include_confidence: bool,
    ref_view_strategy: str,
) -> tuple[str, str | None]:
    with torch.inference_mode():
        output = da3_model(
            example.unsqueeze(1),
            None,
            None,
            [],
            False,
            False,
            ref_view_strategy,
        )
    if "depth" not in output:
        raise KeyError(f"DA3 model output does not contain 'depth'. Keys: {sorted(output.keys())}")
    depth_layout = detect_depth_layout(output["depth"])
    conf_layout = None
    if include_confidence:
        if "depth_conf" not in output:
            raise KeyError(
                "--include-confidence was set, but DA3 output does not contain 'depth_conf'. "
                f"Keys: {sorted(output.keys())}"
            )
        conf_layout = detect_conf_layout(output["depth_conf"])
    print("Probe output keys:", sorted(output.keys()))
    print("Probe depth shape:", tuple(output["depth"].shape), "layout:", depth_layout)
    if include_confidence:
        print("Probe confidence shape:", tuple(output["depth_conf"].shape), "layout:", conf_layout)
    return depth_layout, conf_layout


def freeze_backbone_positional_embedding(
    da3_model: torch.nn.Module,
    height: int,
    width: int,
) -> None:
    """Precompute DINOv2 positional embedding to avoid bicubic upsample in Core ML."""
    backbone = getattr(da3_model, "backbone", None)
    vision_transformer = getattr(backbone, "pretrained", None)
    if vision_transformer is None or not hasattr(vision_transformer, "interpolate_pos_encoding"):
        return

    num_patches = (height // vision_transformer.patch_size) * (width // vision_transformer.patch_size)
    dummy_tokens = torch.zeros(
        (1, num_patches + 1, vision_transformer.embed_dim),
        dtype=vision_transformer.pos_embed.dtype,
    )
    with torch.inference_mode():
        fixed_pos_embed = vision_transformer.interpolate_pos_encoding(
            dummy_tokens,
            height,
            width,
        ).detach()

    vision_transformer.register_buffer(
        "_coreml_fixed_pos_embed",
        fixed_pos_embed,
        persistent=False,
    )
    grid_h = height // vision_transformer.patch_size
    grid_w = width // vision_transformer.patch_size
    y_coords = torch.arange(grid_h)
    x_coords = torch.arange(grid_w)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
    fixed_positions = torch.stack((yy, xx), dim=-1).reshape(1, grid_h * grid_w, 2)
    vision_transformer.register_buffer(
        "_coreml_fixed_positions",
        fixed_positions,
        persistent=False,
    )

    def fixed_interpolate_pos_encoding(self: torch.nn.Module, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        return self._coreml_fixed_pos_embed.to(dtype=x.dtype, device=x.device)

    def fixed_position_getter(batch_size: int, grid_height: int, grid_width: int, device: torch.device) -> torch.Tensor:
        return vision_transformer._coreml_fixed_positions.to(device=device).expand(
            batch_size,
            -1,
            -1,
        ).clone()

    vision_transformer.interpolate_pos_encoding = types.MethodType(
        fixed_interpolate_pos_encoding,
        vision_transformer,
    )
    vision_transformer.position_getter = fixed_position_getter


def patch_backbone_camera_token_assignment(da3_model: torch.nn.Module) -> None:
    backbone = getattr(da3_model, "backbone", None)
    vision_transformer = getattr(backbone, "pretrained", None)
    if vision_transformer is None:
        return

    from depth_anything_3.model.reference_view_selector import (
        reorder_by_reference,
        restore_original_order,
        select_reference_view,
    )
    from depth_anything_3.utils.constants import THRESH_FOR_REF_SELECTION
    from depth_anything_3.utils.logger import logger

    def fixed_get_intermediate_layers_not_chunked(
        self: torch.nn.Module,
        x: torch.Tensor,
        n: int | list[int] = 1,
        export_feat_layers: list[int] | None = None,
        **kwargs: Any,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor]]:
        export_feat_layers = [] if export_feat_layers is None else export_feat_layers
        B, S, _, H, W = x.shape
        x = self.prepare_tokens_with_masks(x)
        output, total_block_len, aux_output = [], len(self.blocks), []
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        pos, pos_nodiff = self._prepare_rope(B, S, H, W, x.device)
        local_x = x

        b_idx = None
        for i, blk in enumerate(self.blocks):
            if i < self.rope_start or self.rope is None:
                g_pos, l_pos = None, None
            else:
                g_pos = pos_nodiff
                l_pos = pos

            if (
                self.alt_start != -1
                and i == self.alt_start - 1
                and x.shape[1] >= THRESH_FOR_REF_SELECTION
                and kwargs.get("cam_token", None) is None
            ):
                strategy = kwargs.get("ref_view_strategy", "saddle_balanced")
                logger.info(f"Selecting reference view using strategy: {strategy}")
                b_idx = select_reference_view(x, strategy=strategy)
                x = reorder_by_reference(x, b_idx)
                local_x = reorder_by_reference(local_x, b_idx)

            if self.alt_start != -1 and i == self.alt_start:
                if kwargs.get("cam_token", None) is not None:
                    logger.info("Using camera conditions provided by the user")
                    cam_token = kwargs.get("cam_token")
                elif S == 1:
                    cam_token = self.camera_token[:, :1].expand(B, 1, -1)
                else:
                    ref_token = self.camera_token[:, :1].expand(B, -1, -1)
                    src_token = self.camera_token[:, 1:].expand(B, S - 1, -1)
                    cam_token = torch.cat([ref_token, src_token], dim=1)
                x = torch.cat([cam_token.unsqueeze(2), x[:, :, 1:]], dim=2)

            if self.alt_start != -1 and i >= self.alt_start and i % 2 == 1:
                x = self.process_attention(
                    x,
                    blk,
                    "global",
                    pos=g_pos,
                    attn_mask=kwargs.get("attn_mask", None),
                )
            else:
                x = self.process_attention(x, blk, "local", pos=l_pos)
                local_x = x

            if i in blocks_to_take:
                out_x = torch.cat([local_x, x], dim=-1) if self.cat_token else x
                if (
                    x.shape[1] >= THRESH_FOR_REF_SELECTION
                    and self.alt_start != -1
                    and b_idx is not None
                ):
                    out_x = restore_original_order(out_x, b_idx)
                output.append((out_x[:, :, 0], out_x))
            if i in export_feat_layers:
                aux_output.append(x)
        return output, aux_output

    vision_transformer._get_intermediate_layers_not_chunked = types.MethodType(
        fixed_get_intermediate_layers_not_chunked,
        vision_transformer,
    )


def patch_head_positional_embedding(da3_model: torch.nn.Module) -> None:
    head = getattr(da3_model, "head", None)
    if head is None or not hasattr(head, "_add_pos_embed"):
        return

    original_add_pos_embed = head._add_pos_embed
    pos_embed_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}

    def fixed_add_pos_embed(
        self: torch.nn.Module,
        x: torch.Tensor,
        W: int,
        H: int,
        ratio: float = 0.1,
    ) -> torch.Tensor:
        key = (int(x.shape[1]), int(x.shape[-2]), int(x.shape[-1]), str(ratio))
        if key not in pos_embed_cache:
            with torch.inference_mode():
                zeros = torch.zeros(
                    (1, x.shape[1], x.shape[-2], x.shape[-1]),
                    dtype=torch.float32,
                    device=x.device,
                )
                pos_embed_cache[key] = original_add_pos_embed(zeros, W, H, ratio).detach().cpu()
        pos_embed = pos_embed_cache[key].to(dtype=x.dtype, device=x.device)
        if pos_embed.shape[0] != x.shape[0]:
            pos_embed = pos_embed.expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    head._add_pos_embed = types.MethodType(fixed_add_pos_embed, head)


def maybe_disable_sky_postprocess(da3_model: torch.nn.Module, disable: bool) -> None:
    if not disable or not hasattr(da3_model, "_process_mono_sky_estimation"):
        return

    def passthrough_sky(self: torch.nn.Module, output: Any) -> Any:
        return output

    da3_model._process_mono_sky_estimation = types.MethodType(passthrough_sky, da3_model)


def convert_to_coreml(
    traced_model: torch.jit.ScriptModule,
    args: argparse.Namespace,
    height: int,
    width: int,
) -> Any:
    import coremltools as ct

    inputs = [
        ct.TensorType(
            name=args.input_name,
            shape=(1, 3, height, width),
            dtype=np.float32,
        )
    ]
    if args.metric_depth:
        inputs.append(
            ct.TensorType(
                name=args.focal_input_name,
                shape=(1,),
                dtype=np.float32,
            )
        )

    output_name = "metric_depth" if args.metric_depth else "depth"
    outputs = [ct.TensorType(name=output_name)]
    if args.include_confidence:
        outputs.append(ct.TensorType(name="confidence"))

    mlmodel = ct.convert(
        traced_model,
        source="pytorch",
        inputs=inputs,
        outputs=outputs,
        convert_to="mlprogram",
        minimum_deployment_target=target_from_name(ct, args.target),
        compute_precision=precision_from_name(ct, args.precision),
        compute_units=compute_unit_from_name(ct, args.compute_unit),
        skip_model_load=True,
    )
    mlmodel.short_description = f"Depth Anything 3 depth-only export from {args.model_id}"
    mlmodel.input_description[args.input_name] = (
        "RGB tensor in NCHW layout, normalized with ImageNet mean/std."
    )
    if args.metric_depth:
        mlmodel.input_description[args.focal_input_name] = (
            "Average camera focal length in processed-image pixels."
        )
        mlmodel.output_description["metric_depth"] = "Metric depth in meters with shape [1, H, W]."
    else:
        mlmodel.output_description["depth"] = "Depth map with shape [1, H, W]."
    if args.include_confidence:
        mlmodel.output_description["confidence"] = "Confidence map with shape [1, H, W]."
    mlmodel.user_defined_metadata["depth_anything_3_model_id"] = args.model_id
    mlmodel.user_defined_metadata["image_height"] = str(height)
    mlmodel.user_defined_metadata["image_width"] = str(width)
    mlmodel.user_defined_metadata["compute_units_requested"] = args.compute_unit
    mlmodel.user_defined_metadata["precision_requested"] = args.precision
    mlmodel.user_defined_metadata["metric_depth"] = str(bool(args.metric_depth))
    if args.metric_depth:
        mlmodel.user_defined_metadata["metric_scale_factor"] = str(args.metric_scale_factor)
    return mlmodel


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


def apply_optional_compression(mlmodel: Any, args: argparse.Namespace) -> Any:
    if args.compression == "none":
        return mlmodel
    from compress_coreml_model import compress_model

    return compress_model(
        mlmodel,
        compression=args.compression,
        weight_threshold=args.weight_threshold,
        int4_block_size=args.int4_block_size,
    )


def main() -> None:
    args = parse_args()
    height = args.height or args.image_size
    width = args.width or args.image_size
    output = Path(args.output)

    print(f"Loading {args.model_id} on CPU")
    da3_model = load_depth_anything(args.model_id)
    freeze_backbone_positional_embedding(da3_model, height, width)
    patch_backbone_camera_token_assignment(da3_model)
    patch_head_positional_embedding(da3_model)
    maybe_disable_sky_postprocess(da3_model, args.disable_sky_postprocess)
    example = torch.zeros((1, 3, height, width), dtype=torch.float32)

    depth_layout, conf_layout = probe_model(
        da3_model,
        example,
        args.include_confidence,
        args.ref_view_strategy,
    )
    if args.metric_depth:
        wrapper = MetricDepthWrapper(
            da3_model=da3_model,
            depth_layout=depth_layout,
            ref_view_strategy=args.ref_view_strategy,
            metric_scale_factor=args.metric_scale_factor,
        ).eval()
        trace_inputs = (
            example,
            torch.tensor([300.0], dtype=torch.float32),
        )
    else:
        wrapper = DepthOnlyWrapper(
            da3_model=da3_model,
            depth_layout=depth_layout,
            include_confidence=args.include_confidence,
            conf_layout=conf_layout,
            ref_view_strategy=args.ref_view_strategy,
        ).eval()
        trace_inputs = example

    print("Tracing depth-only wrapper")
    with torch.inference_mode():
        traced = torch.jit.trace(
            wrapper,
            trace_inputs,
            strict=False,
            check_trace=args.trace_check,
        )
        traced = torch.jit.freeze(traced.eval())

    print("Converting to Core ML mlprogram")
    mlmodel = convert_to_coreml(traced, args, height, width)
    mlmodel = apply_optional_compression(mlmodel, args)
    save_model(mlmodel, output, overwrite=not args.no_overwrite)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
