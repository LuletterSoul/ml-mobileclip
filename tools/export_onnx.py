#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2024 Apple Inc. All Rights Reserved.
#
"""
Export FastViTHD-Opt (or other MobileCLIP vision encoders) to ONNX.

Usage:
    # Export vision encoder only (default, 256×256)
    python tools/export_onnx.py --model fastvithd_opt --output fastvithd_opt.onnx

    # Export at 512×512 with dynamic spatial dims
    python tools/export_onnx.py --model fastvithd_opt --image-size 512 --dynamic-spatial --output fastvithd_opt_512.onnx

    # Export full CLIP model (vision + text)
    python tools/export_onnx.py --model fastvithd_opt --export-clip --clip-config mobileclip/configs/fastvithd_opt.json --output fastvithd_opt_clip.onnx

    # Export with checkpoint
    python tools/export_onnx.py --model fastvithd_opt --checkpoint path/to/ckpt.pt --output fastvithd_opt.onnx

    # Validate exported model
    python tools/export_onnx.py --model fastvithd_opt --output fastvithd_opt.onnx --validate
"""

import argparse
import copy
import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure project root is in path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# ONNX-friendly replacement for LocalWindowAttn.forward
# ---------------------------------------------------------------------------
# Tensor.unfold is poorly supported in ONNX (opset < 18).  We replace it
# with F.unfold (im2col) which maps to a well-supported ONNX op.
# einsum is rewritten as explicit matmul for broader runtime compatibility.
# ---------------------------------------------------------------------------

def _lwa_forward_onnx(self, x: torch.Tensor) -> torch.Tensor:
    """ONNX-exportable forward for LocalWindowAttn.

    Replaces Tensor.unfold with F.unfold (im2col) and einsum with matmul.
    """
    B, C, H, W = x.shape
    ws = self.window_size
    nh = self.num_heads
    hd = self.head_dim
    N = H * W
    ws2 = ws * ws

    # Q, K, V via shared 1×1 conv
    qkv = self.qkv(x)  # (B, 3C, H, W)
    q, k, v = qkv.chunk(3, dim=1)  # each (B, C, H, W)

    # --- Extract local windows via F.unfold (ONNX-friendly im2col) ---
    # F.unfold extracts sliding local blocks: (B, C, H, W) → (B, C*ws*ws, N)
    k_unf = F.unfold(
        F.pad(k, [self.pad] * 4, mode="constant", value=0),
        kernel_size=ws, stride=1,
    )  # (B, C*ws2, N)
    v_unf = F.unfold(
        F.pad(v, [self.pad] * 4, mode="constant", value=0),
        kernel_size=ws, stride=1,
    )  # (B, C*ws2, N)

    # Reshape for multi-head attention
    q = q.reshape(B, nh, hd, N).permute(0, 1, 3, 2)          # (B, nh, N, hd)
    k_unf = k_unf.reshape(B, nh, hd, ws2, N).permute(0, 1, 4, 2, 3)  # (B, nh, N, hd, ws2)
    v_unf = v_unf.reshape(B, nh, hd, ws2, N).permute(0, 1, 4, 3, 2)  # (B, nh, N, ws2, hd)

    # Attention scores: (B, nh, N, 1, hd) @ (B, nh, N, hd, ws2) → (B, nh, N, 1, ws2)
    attn = torch.matmul(q.unsqueeze(3) * self.scale, k_unf)  # (B, nh, N, 1, ws2)
    attn = attn.squeeze(3)  # (B, nh, N, ws2)
    attn = attn + self.rel_pos_bias.unsqueeze(0).unsqueeze(2)
    attn = attn.softmax(dim=-1)

    # Weighted sum: (B, nh, N, 1, ws2) @ (B, nh, N, ws2, hd) → (B, nh, N, 1, hd)
    out = torch.matmul(attn.unsqueeze(3), v_unf)  # (B, nh, N, 1, hd)
    out = out.squeeze(3)  # (B, nh, N, hd)
    out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
    out = self.out_proj(out)
    return out


def patch_model_for_onnx(model: nn.Module) -> nn.Module:
    """Replace LocalWindowAttn.forward with ONNX-exportable version."""
    from mobileclip.modules.image.fastvithd_opt import LocalWindowAttn

    for module in model.modules():
        if isinstance(module, LocalWindowAttn):
            import types
            module.forward = types.MethodType(_lwa_forward_onnx, module)
    return model


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def build_vision_encoder(model_name: str, image_size: int, checkpoint: str = None):
    """Instantiate vision encoder via timm registry."""
    from mobileclip.modules.common.mobileone import reparameterize_model

    # Ensure models are registered
    import mobileclip.models  # noqa: F401
    from timm.models import create_model

    model = create_model(model_name, num_classes=0)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu")
        if "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        model.load_state_dict(ckpt, strict=False)

    model = reparameterize_model(model)
    model.eval()
    return model


def build_clip_model(config_path: str, checkpoint: str = None):
    """Instantiate full CLIP model."""
    from mobileclip import create_model_and_transforms

    config_name = os.path.splitext(os.path.basename(config_path))[0]
    model, _, _ = create_model_and_transforms(
        config_name, pretrained=checkpoint, reparameterize=True
    )
    model.eval()
    return model


def export_onnx(
    model: nn.Module,
    dummy_input: torch.Tensor,
    output_path: str,
    input_names: list,
    output_names: list,
    dynamic_axes: dict = None,
    opset_version: int = 14,
):
    """Export model to ONNX."""
    print(f"Exporting to {output_path} (opset {opset_version})...")

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
    )

    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Exported: {output_path} ({file_size:.1f} MB)")


def validate_onnx(onnx_path: str, model: nn.Module, dummy_input: torch.Tensor, atol: float = 1e-4):
    """Validate ONNX model output matches PyTorch."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("WARNING: onnxruntime not installed, skipping validation.")
        print("  Install with: pip install onnxruntime")
        return False

    # PyTorch reference
    with torch.no_grad():
        if isinstance(dummy_input, tuple):
            pt_out = model(*dummy_input)
        else:
            pt_out = model(dummy_input)

    if isinstance(pt_out, tuple):
        pt_out = pt_out[0]
    pt_out = pt_out.numpy()

    # ONNX Runtime inference
    sess = ort.InferenceSession(onnx_path)
    input_name = sess.get_inputs()[0].name
    if isinstance(dummy_input, tuple):
        inp = dummy_input[0].numpy()
    else:
        inp = dummy_input.numpy()
    ort_out = sess.run(None, {input_name: inp})[0]

    # Compare
    max_diff = abs(pt_out - ort_out).max()
    mean_diff = abs(pt_out - ort_out).mean()
    match = max_diff < atol

    status = "PASS" if match else "FAIL"
    print(f"Validation {status}: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f} (atol={atol})")
    return match


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Export MobileCLIP models to ONNX")
    parser.add_argument("--model", type=str, default="fastvithd_opt",
                        help="timm model name for vision encoder")
    parser.add_argument("--image-size", type=int, default=256,
                        help="Input image resolution")
    parser.add_argument("--output", type=str, required=True,
                        help="Output ONNX file path")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--opset", type=int, default=14,
                        help="ONNX opset version (default: 14)")
    parser.add_argument("--dynamic-spatial", action="store_true",
                        help="Enable dynamic H/W axes (for variable resolution)")
    parser.add_argument("--dynamic-batch", action="store_true",
                        help="Enable dynamic batch axis")
    parser.add_argument("--validate", action="store_true",
                        help="Validate ONNX output against PyTorch")
    parser.add_argument("--atol", type=float, default=1e-4,
                        help="Absolute tolerance for validation")
    parser.add_argument("--export-clip", action="store_true",
                        help="Export full CLIP model (vision + text)")
    parser.add_argument("--clip-config", type=str, default=None,
                        help="Path to CLIP config JSON (required with --export-clip)")
    args = parser.parse_args()

    if args.export_clip:
        # Full CLIP export
        if args.clip_config is None:
            parser.error("--clip-config is required when using --export-clip")

        model = build_clip_model(args.clip_config, args.checkpoint)
        model = patch_model_for_onnx(model)

        dummy_image = torch.randn(1, 3, args.image_size, args.image_size)
        dummy_text = torch.randint(0, 49408, (1, 77))

        # Export image encoder
        img_path = args.output.replace(".onnx", "_image.onnx")
        img_model = model.image_encoder
        dynamic_axes = {}
        if args.dynamic_batch:
            dynamic_axes["image"] = {0: "batch"}
            dynamic_axes["features"] = {0: "batch"}

        export_onnx(
            img_model, dummy_image, img_path,
            input_names=["image"], output_names=["features"],
            dynamic_axes=dynamic_axes if dynamic_axes else None,
            opset_version=args.opset,
        )

        # Export text encoder
        txt_path = args.output.replace(".onnx", "_text.onnx")
        txt_model = model.text_encoder
        txt_dynamic = {}
        if args.dynamic_batch:
            txt_dynamic["text"] = {0: "batch"}
            txt_dynamic["features"] = {0: "batch"}

        export_onnx(
            txt_model, dummy_text, txt_path,
            input_names=["text"], output_names=["features"],
            dynamic_axes=txt_dynamic if txt_dynamic else None,
            opset_version=args.opset,
        )
        print(f"CLIP exported: {img_path}, {txt_path}")

    else:
        # Vision encoder only
        model = build_vision_encoder(args.model, args.image_size, args.checkpoint)
        model = patch_model_for_onnx(model)

        dummy_input = torch.randn(1, 3, args.image_size, args.image_size)

        dynamic_axes = {}
        if args.dynamic_batch:
            dynamic_axes["image"] = {0: "batch"}
            dynamic_axes["features"] = {0: "batch"}
        if args.dynamic_spatial:
            dynamic_axes.setdefault("image", {})[2] = "height"
            dynamic_axes["image"][3] = "width"

        export_onnx(
            model, dummy_input, args.output,
            input_names=["image"], output_names=["features"],
            dynamic_axes=dynamic_axes if dynamic_axes else None,
            opset_version=args.opset,
        )

        if args.validate:
            validate_onnx(args.output, model, dummy_input, atol=args.atol)


if __name__ == "__main__":
    main()
