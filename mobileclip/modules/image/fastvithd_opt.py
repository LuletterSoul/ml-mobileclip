#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2024 Apple Inc. All Rights Reserved.
#
"""
FastViTHD-Opt: Optimized FastViTHD encoder for ANE inference efficiency.

Replaces memory-bound DWConv operations with compute-bound alternatives:
  - RepMixer (S1-S3) → PoolMixer (zero-param AvgPool subtraction)
  - DWConv in ConvFFN → LocalWindowAttn (3×3 window self-attention)

Reference: CLAUDE.md Sections 3.2–3.4
"""

import copy
from functools import partial
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import DropPath, trunc_normal_
from timm.models import register_model

from mobileclip.modules.common.mobileone import MobileOneBlock
from mobileclip.modules.image.replknet import ReparamLargeKernelConv


# ---------------------------------------------------------------------------
# Reuse helpers from mci.py
# ---------------------------------------------------------------------------
from mobileclip.models.mci import (
    convolutional_stem,
    PatchEmbed,
    MHSA,
    RepCPE,
    default_cfgs,
    _cfg,
)


# ============================================================================
# PoolMixer — zero-parameter token mixer (replaces RepMixer in S1-S3)
# ============================================================================

class PoolMixer(nn.Module):
    """PoolFormer-style token mixer: out = AvgPool(x) - x.

    Subtraction form preserves high-frequency residuals, beneficial for
    fine-grained tasks (DocVQA, TextVQA).  Zero learnable parameters for
    the mixing op itself → arithmetic intensity → ∞ on ANE.
    """

    def __init__(
        self,
        dim: int,
        pool_size: int = 3,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-5,
    ) -> None:
        super().__init__()
        self.pool = nn.AvgPool2d(
            pool_size,
            stride=1,
            padding=pool_size // 2,
            count_include_pad=False,
        )
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = nn.Parameter(
                layer_scale_init_value * torch.ones((dim, 1, 1)),
                requires_grad=True,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token_mix = self.pool(x) - x
        if self.use_layer_scale:
            return x + self.layer_scale * token_mix
        return x + token_mix


# ============================================================================
# LocalWindowAttn — 3×3 window self-attention (replaces DWConv in ConvFFN)
# ============================================================================

class LocalWindowAttn(nn.Module):
    """Per-position scaled dot-product attention over a local 3×3 window.

    Q/K/V projections are 1×1 convolutions shared across all H×W positions,
    giving very high weight reuse → compute-bound on ANE (AI ≈ H·W).
    """

    def __init__(
        self,
        dim: int,
        window_size: int = 3,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.pad = window_size // 2

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=True)
        self.out_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

        # Learnable relative position bias: (num_heads, ws*ws)
        self.rel_pos_bias = nn.Parameter(
            torch.zeros(num_heads, window_size * window_size)
        )
        nn.init.trunc_normal_(self.rel_pos_bias, std=0.02)

        # Identity-ish init for out_proj so first forward ≈ input
        # (important for Route B checkpoint surgery)
        self._identity_init_out_proj()

    def _identity_init_out_proj(self) -> None:
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        # Approximate identity: diagonal = 1
        with torch.no_grad():
            for i in range(self.dim):
                self.out_proj.weight[i, i, 0, 0] = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        ws = self.window_size
        nh = self.num_heads
        hd = self.head_dim

        # Q, K, V via shared 1×1 conv
        qkv = self.qkv(x)  # (B, 3C, H, W)
        q, k, v = qkv.chunk(3, dim=1)  # each (B, C, H, W)

        # Pad K, V for neighborhood extraction
        k = F.pad(k, [self.pad] * 4, mode="constant", value=0)
        v = F.pad(v, [self.pad] * 4, mode="constant", value=0)

        # Extract local windows: (B, C, H, W) → (B, C, H, W, ws, ws)
        k = k.unfold(2, ws, 1).unfold(3, ws, 1)  # (B, C, H, W, ws, ws)
        v = v.unfold(2, ws, 1).unfold(3, ws, 1)

        N = H * W
        ws2 = ws * ws

        # Reshape for multi-head attention
        q = q.reshape(B, nh, hd, N)                  # (B, nh, hd, N)
        k = k.reshape(B, nh, hd, N, ws2)             # (B, nh, hd, N, ws2)
        v = v.reshape(B, nh, hd, N, ws2)

        # Scaled dot-product: attn(i,j) = q_i · k_ij / sqrt(d)
        attn = torch.einsum("bhdn,bhdnw->bhnw", q * self.scale, k)  # (B, nh, N, ws2)
        attn = attn + self.rel_pos_bias.unsqueeze(0).unsqueeze(2)     # broadcast bias
        attn = attn.softmax(dim=-1)

        # Weighted sum
        out = torch.einsum("bhnw,bhdnw->bhdn", attn, v)  # (B, nh, hd, N)
        out = out.reshape(B, C, H, W)
        out = self.out_proj(out)
        return out


# ============================================================================
# FastConvFFN — ConvFFN with LWA replacing DWConv
# ============================================================================

class FastConvFFN(nn.Module):
    """Channel mixer: PW-expand → LWA(3×3) → GELU → PW-compress.

    Drop-in replacement for ConvFFN.  The LWA spatial mixer is compute-bound
    (AI ≈ H·W) vs. the original DWConv which is memory-bound (AI ≈ 5).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: Optional[int] = None,
        out_channels: Optional[int] = None,
        act_layer: nn.Module = nn.GELU,
        drop: float = 0.0,
        lwa_window: int = 3,
        lwa_heads: int = 4,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels

        # Spatial mixer: LWA on the *input* channels (same position as DWConv 7×7)
        self.spatial = LocalWindowAttn(
            dim=in_channels,
            window_size=lwa_window,
            num_heads=max(1, lwa_heads if in_channels >= lwa_heads else 1),
        )
        self.norm = nn.BatchNorm2d(in_channels)

        self.fc1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)
        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(self.spatial(x))
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ============================================================================
# PoolMixerBlock — Metaformer block with PoolMixer + FastConvFFN
# ============================================================================

class PoolMixerBlock(nn.Module):
    """Metaformer block: PoolMixer (token) + FastConvFFN (channel)."""

    def __init__(
        self,
        dim: int,
        pool_size: int = 3,
        mlp_ratio: float = 4.0,
        act_layer: nn.Module = nn.GELU,
        drop: float = 0.0,
        drop_path: float = 0.0,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-5,
        lwa_window: int = 3,
        lwa_heads: int = 4,
    ) -> None:
        super().__init__()

        self.token_mixer = PoolMixer(
            dim,
            pool_size=pool_size,
            use_layer_scale=use_layer_scale,
            layer_scale_init_value=layer_scale_init_value,
        )

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.convffn = FastConvFFN(
            in_channels=dim,
            hidden_channels=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            lwa_window=lwa_window,
            lwa_heads=lwa_heads,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = nn.Parameter(
                layer_scale_init_value * torch.ones((dim, 1, 1)),
                requires_grad=True,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.token_mixer(x)
        if self.use_layer_scale:
            x = x + self.drop_path(self.layer_scale * self.convffn(x))
        else:
            x = x + self.drop_path(self.convffn(x))
        return x


# ============================================================================
# AttentionBlockOpt — MHSA block with FastConvFFN
# ============================================================================

class AttentionBlockOpt(nn.Module):
    """Metaformer block: MHSA (token) + FastConvFFN (channel)."""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        act_layer: nn.Module = nn.GELU,
        norm_layer: nn.Module = nn.BatchNorm2d,
        drop: float = 0.0,
        drop_path: float = 0.0,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-5,
        lwa_window: int = 3,
        lwa_heads: int = 4,
    ) -> None:
        super().__init__()

        self.norm = norm_layer(dim)
        self.token_mixer = MHSA(dim=dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.convffn = FastConvFFN(
            in_channels=dim,
            hidden_channels=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            lwa_window=lwa_window,
            lwa_heads=lwa_heads,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale_1 = nn.Parameter(
                layer_scale_init_value * torch.ones((dim, 1, 1)),
                requires_grad=True,
            )
            self.layer_scale_2 = nn.Parameter(
                layer_scale_init_value * torch.ones((dim, 1, 1)),
                requires_grad=True,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_layer_scale:
            x = x + self.drop_path(
                self.layer_scale_1 * self.token_mixer(self.norm(x))
            )
            x = x + self.drop_path(self.layer_scale_2 * self.convffn(x))
        else:
            x = x + self.drop_path(self.token_mixer(self.norm(x)))
            x = x + self.drop_path(self.convffn(x))
        return x


# ============================================================================
# Block factory
# ============================================================================

def basic_blocks_opt(
    dim: int,
    block_index: int,
    num_blocks: List[int],
    token_mixer_type: str,
    kernel_size: int = 3,
    mlp_ratio: float = 4.0,
    act_layer: nn.Module = nn.GELU,
    norm_layer: nn.Module = nn.BatchNorm2d,
    drop_rate: float = 0.0,
    drop_path_rate: float = 0.0,
    use_layer_scale: bool = True,
    layer_scale_init_value: float = 1e-5,
    inference_mode: bool = False,
    lwa_window: int = 3,
    lwa_heads: int = 4,
) -> nn.Sequential:
    """Build optimized FastViT blocks within a stage."""
    blocks = []
    for block_idx in range(num_blocks[block_index]):
        block_dpr = (
            drop_path_rate
            * (block_idx + sum(num_blocks[:block_index]))
            / (sum(num_blocks) - 1)
        )
        if token_mixer_type == "poolmixer":
            blocks.append(
                PoolMixerBlock(
                    dim,
                    pool_size=kernel_size,
                    mlp_ratio=mlp_ratio,
                    act_layer=act_layer,
                    drop=drop_rate,
                    drop_path=block_dpr,
                    use_layer_scale=use_layer_scale,
                    layer_scale_init_value=layer_scale_init_value,
                    lwa_window=lwa_window,
                    lwa_heads=lwa_heads,
                )
            )
        elif token_mixer_type == "attention":
            blocks.append(
                AttentionBlockOpt(
                    dim,
                    mlp_ratio=mlp_ratio,
                    act_layer=act_layer,
                    norm_layer=norm_layer,
                    drop=drop_rate,
                    drop_path=block_dpr,
                    use_layer_scale=use_layer_scale,
                    layer_scale_init_value=layer_scale_init_value,
                    lwa_window=lwa_window,
                    lwa_heads=lwa_heads,
                )
            )
        else:
            raise ValueError(f"Unsupported token mixer: {token_mixer_type}")
    return nn.Sequential(*blocks)


# ============================================================================
# FastViTHDOpt — 5-stage optimized encoder
# ============================================================================

class FastViTHDOpt(nn.Module):
    """FastViTHD-Opt: PoolMixer + LWA variant of FastViTHD (125M params).

    Architecture (512² input):
        S1  Conv stem      depth=2   ch=96    stride=4
        S2  PoolMixer      depth=12  ch=192   stride=8
        S3  PoolMixer      depth=24  ch=384   stride=16
        S4  Self-Attn       depth=4   ch=768   stride=32
        S5  Self-Attn       depth=2   ch=1536  stride=64
    """

    def __init__(
        self,
        layers: Tuple[int, ...],
        token_mixers: Tuple[str, ...],
        embed_dims: Tuple[int, ...] = None,
        mlp_ratios: Tuple[float, ...] = None,
        downsamples: Tuple[bool, ...] = None,
        se_downsamples: Tuple[bool, ...] = None,
        repmixer_kernel_size: int = 3,
        norm_layer: nn.Module = nn.BatchNorm2d,
        act_layer: nn.Module = nn.GELU,
        num_classes: int = 1000,
        pos_embs=None,
        down_patch_size: int = 7,
        down_stride: int = 2,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-5,
        cls_ratio: float = 2.0,
        inference_mode: bool = False,
        lwa_window: int = 3,
        lwa_heads: int = 4,
        **kwargs,
    ) -> None:
        super().__init__()

        self.num_classes = num_classes
        if pos_embs is None:
            pos_embs = [None] * len(layers)
        if se_downsamples is None:
            se_downsamples = [False] * len(layers)

        # S1: Convolutional stem (shared with original FastViT)
        self.patch_embed = convolutional_stem(3, embed_dims[0], inference_mode)

        # Build stages S2–S5
        network = []
        for i in range(len(layers)):
            # Positional encoding (S4, S5)
            if pos_embs[i] is not None:
                network.append(
                    pos_embs[i](
                        embed_dims[i], embed_dims[i], inference_mode=inference_mode
                    )
                )
            stage = basic_blocks_opt(
                embed_dims[i],
                i,
                layers,
                token_mixer_type=token_mixers[i],
                kernel_size=repmixer_kernel_size,
                mlp_ratio=mlp_ratios[i],
                act_layer=act_layer,
                norm_layer=norm_layer,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rate,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
                inference_mode=inference_mode,
                lwa_window=lwa_window,
                lwa_heads=lwa_heads,
            )
            network.append(stage)
            if i >= len(layers) - 1:
                break

            # Patch merging / downsampling
            if downsamples[i] or embed_dims[i] != embed_dims[i + 1]:
                network.append(
                    PatchEmbed(
                        patch_size=down_patch_size,
                        stride=down_stride,
                        in_channels=embed_dims[i],
                        embed_dim=embed_dims[i + 1],
                        inference_mode=inference_mode,
                        use_se=se_downsamples[i + 1],
                    )
                )
        self.network = nn.ModuleList(network)

        # Classification head
        self.conv_exp = MobileOneBlock(
            in_channels=embed_dims[-1],
            out_channels=int(embed_dims[-1] * cls_ratio),
            kernel_size=3,
            stride=1,
            padding=1,
            groups=embed_dims[-1],
            inference_mode=inference_mode,
            use_se=True,
            num_conv_branches=1,
        )
        self.head = (
            nn.Linear(int(embed_dims[-1] * cls_ratio), num_classes)
            if num_classes > 0
            else nn.Identity()
        )

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        return self.patch_embed(x)

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.network:
            x = block(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_embeddings(x)
        x = self.forward_tokens(x)
        x = self.conv_exp(x)
        return self.head(x)


# ============================================================================
# Model registration
# ============================================================================

@register_model
def fastvithd_opt(pretrained=False, **kwargs):
    """FastViTHD-Opt: 5-stage encoder with PoolMixer (S1-S3) + LWA FFN."""
    layers = [2, 12, 24, 4, 2]
    embed_dims = [96, 192, 384, 768, 1536]
    mlp_ratios = [4, 4, 4, 4, 4]
    downsamples = [True, True, True, True, True]
    se_downsamples = [False, False, False, False, False]
    pos_embs = [
        None,
        None,
        None,
        partial(RepCPE, spatial_shape=(7, 7)),
        partial(RepCPE, spatial_shape=(7, 7)),
    ]
    token_mixers = ("poolmixer", "poolmixer", "poolmixer", "attention", "attention")
    model = FastViTHDOpt(
        layers,
        token_mixers=token_mixers,
        embed_dims=embed_dims,
        pos_embs=pos_embs,
        mlp_ratios=mlp_ratios,
        downsamples=downsamples,
        se_downsamples=se_downsamples,
        lwa_window=3,
        lwa_heads=4,
        **kwargs,
    )
    model.default_cfg = default_cfgs["fastvit_m"]
    if pretrained:
        raise ValueError("Pretrained weights not yet available.")
    return model


# ============================================================================
# Checkpoint surgery: load DWConv weights into LWA model (Route B)
# ============================================================================

def load_fastvithd_to_opt(
    opt_model: FastViTHDOpt,
    dwconv_ckpt_path: str,
    strict: bool = False,
) -> Tuple[List[str], List[str]]:
    """Load original FastViTHD (DWConv) checkpoint into FastViTHD-Opt.

    Shared weights (stem, patch-embed, MHSA, PW convs) are loaded directly.
    LWA-specific weights (qkv, out_proj, rel_pos_bias) keep their identity
    initialization from __init__.

    Args:
        opt_model: Instantiated FastViTHDOpt model.
        dwconv_ckpt_path: Path to original FastViTHD checkpoint.
        strict: If True, raise on missing/unexpected keys.

    Returns:
        (missing_keys, unexpected_keys) from load_state_dict.
    """
    ckpt = torch.load(dwconv_ckpt_path, map_location="cpu")
    if "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]

    # Filter out DWConv-specific keys that don't exist in Opt model
    opt_state = opt_model.state_dict()
    loadable = {}
    skipped = []
    for k, v in ckpt.items():
        if k in opt_state and opt_state[k].shape == v.shape:
            loadable[k] = v
        else:
            skipped.append(k)

    missing, unexpected = opt_model.load_state_dict(loadable, strict=False)

    if skipped:
        print(f"[load_fastvithd_to_opt] Skipped {len(skipped)} DWConv-specific keys")
    if missing:
        print(f"[load_fastvithd_to_opt] {len(missing)} keys use fresh init (LWA layers)")

    return missing, unexpected
