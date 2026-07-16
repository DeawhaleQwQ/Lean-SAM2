# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
from functools import partial
from typing import List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from iopath.common.file_io import g_pathmgr

from sam2.modeling.backbones.utils import (
    PatchEmbed,
    window_partition,
    window_unpartition,
)

from sam2.modeling.sam2_utils import DropPath, MLP

from sam2.modeling.merge import merge_helper

from sam2.modeling.merge import merge_helper  # 顶部要有这行



import math
from sam2.modeling.merge import merge_helper  # 顶部要有

def build_toma_ops_batchfirst(
    x: torch.Tensor,
    drop_ratio: float = 0.3,
    num_tiles: int = 64,
    dst_selection: str = "local_tile_wise_facility",
):
    """
    在 (B, L, C) 的 token 维上做 ToMA 的 merge/unmerge 封装。

    x: (B, L, C) —— 这里对应 H*W 展平后的空间 token
    返回: merge_fn, unmerge_fn

    merge_fn:  (x: (B, L, C)) -> (x_merged: (B, L', C), dst_idx, extra)
    unmerge_fn: (x_merged: (B, L', C)) -> (x_recovered: (B, L, C))
    """
    B, L, C = x.shape

    # 需要“删掉”的 token 数
    r = int(L * drop_ratio)
    
    

    # 边界：不剪或剪光，直接 identity
    if r <= 0 or r >= L:
        def merge_fn(y: torch.Tensor):
            return y, None, None

        def unmerge_fn(y: torch.Tensor):
            return y

        return merge_fn, unmerge_fn

    # 尝试把 L 看成 H*W 且 H=W
    H = int(math.sqrt(L))
    if H * H != L:
        # 安全起见：不是正方形，直接不做 ToMA
        def merge_fn(y: torch.Tensor):
            return y, None, None

        def unmerge_fn(y: torch.Tensor):
            return y

        return merge_fn, unmerge_fn

    # -------- 关键：选择一个“合法”的 grid_size --------
    # num_patches = grid_size^2
    # 约束：
    #   1) H % grid_size == 0  → tile 对齐
    #   2) grid_size^2 <= min(num_tiles, r, L)
    max_tiles = min(num_tiles, r, L)
    max_grid = int(math.sqrt(max_tiles))

    grid_size = 1
    for g in range(max_grid, 0, -1):
        if (H % g == 0) and (g * g <= max_tiles):
            grid_size = g
            break

    num_patches = grid_size * grid_size

    # 可选：调试时可以打开下面这一行看看各层情况
    # print(f"[Hiera-ToMA] L={L}, H={H}, r={r}, num_tiles={num_tiles} -> grid={grid_size}, num_patches={num_patches}")

    merge_fn, unmerge_fn = merge_helper(
        x=x,
        r=r,
        num_of_tiles=num_patches,
        dst_selection=dst_selection,
        merge_scheduler=None,
        key_word="image",
        rope_emb=None,
        attention_scale=1000.0,
    )
    return merge_fn, unmerge_fn



def do_pool(x: torch.Tensor, pool: nn.Module, norm: nn.Module = None) -> torch.Tensor:
    if pool is None:
        return x
    # (B, H, W, C) -> (B, C, H, W)
    x = x.permute(0, 3, 1, 2)
    x = pool(x)
    # (B, C, H', W') -> (B, H', W', C)
    x = x.permute(0, 2, 3, 1)
    if norm:
        x = norm(x)

    return x


class MultiScaleAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        num_heads: int,
        q_pool: nn.Module = None,
        # ★ 新增：ToMA 超参
        use_toma: bool = False,
        toma_drop_ratio: float = 0.5,
        toma_num_tiles: int = 64,
        toma_dst_selection: str = "local_tile_wise_facility",
    ):
        super().__init__()

        self.dim = dim
        self.dim_out = dim_out
        self.num_heads = num_heads
        self.q_pool = q_pool
        self.qkv = nn.Linear(dim, dim_out * 3)
        self.proj = nn.Linear(dim_out, dim_out)

        # ★ 存 ToMA 配置
        self.use_toma = use_toma
        self.toma_drop_ratio = toma_drop_ratio
        self.toma_num_tiles = toma_num_tiles
        self.toma_dst_selection = toma_dst_selection


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        # qkv with shape (B, H * W, 3, nHead, C_head)
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1)
        # q, k, v with shape (B, H * W, nheads, C_head)
        q, k, v = torch.unbind(qkv, 2)

        # ============================================
        # ★ ToMA 分支：只在没有 q_pool 的 block 上启用
        #   （q_pool 表示 stage 变化，下采样，Q 的分辨率不同，不好一起剪）
        # ============================================
        if (
            self.use_toma
            and self.toma_drop_ratio > 0.0
            and self.q_pool is None
        ):
            # 展平 token 维：L = H*W
            B_, L, nH, dH = q.shape
            C_total = nH * dH

            q_flat = q.reshape(B_, L, C_total)
            k_flat = k.reshape(B_, L, C_total)
            v_flat = v.reshape(B_, L, C_total)

            # 构建 merge/unmerge（用 K 的特征做 token 选择）
            merge_fn, unmerge_fn = build_toma_ops_batchfirst(
                k_flat,
                drop_ratio=self.toma_drop_ratio,
                num_tiles=self.toma_num_tiles,
                dst_selection=self.toma_dst_selection,
            )

            # 对 Q/K/V 都应用同一个 merge_fn
            merged_q, _, _ = merge_fn(q_flat)
            merged_k, _, _ = merge_fn(k_flat)
            merged_v, _, _ = merge_fn(v_flat)

            Bm, Lm, Ctot = merged_q.shape
            merged_q = merged_q.reshape(Bm, Lm, nH, dH)
            merged_k = merged_k.reshape(Bm, Lm, nH, dH)
            merged_v = merged_v.reshape(Bm, Lm, nH, dH)

            # 在压缩后的 token 上做 SDPA
            attn_out = F.scaled_dot_product_attention(
                merged_q.transpose(1, 2),  # (B, nH, Lm, dH)
                merged_k.transpose(1, 2),
                merged_v.transpose(1, 2),
            )
            attn_out = attn_out.transpose(1, 2)  # (B, Lm, nH, dH)
            attn_out = attn_out.reshape(Bm, Lm, Ctot)

            # 用 ToMA 的 unmerge 把 token 数恢复回 L = H*W
            attn_out = unmerge_fn(attn_out)  # (B, L, Ctot)
            attn_out = attn_out.reshape(B, H, W, Ctot)

            x = self.proj(attn_out)
            return x

        # ============================================
        # 原始路径：支持 q_pool 的多尺度注意力（不剪）
        # ============================================

        # Q pooling (for downsample at stage changes)
        if self.q_pool:
            q = do_pool(q.reshape(B, H, W, -1), self.q_pool)
            H, W = q.shape[1:3]  # downsampled shape
            q = q.reshape(B, H * W, self.num_heads, -1)

        # Torch's SDPA expects [B, nheads, H*W, C] so we transpose
        x = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
        )
        # Transpose back
        x = x.transpose(1, 2)
        x = x.reshape(B, H, W, -1)

        x = self.proj(x)

        return x



class MultiScaleBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        norm_layer: Union[nn.Module, str] = "LayerNorm",
        q_stride: Tuple[int, int] = None,
        act_layer: nn.Module = nn.GELU,
        window_size: int = 0,
    ):
        super().__init__()

        if isinstance(norm_layer, str):
            norm_layer = partial(getattr(nn, norm_layer), eps=1e-6)

        self.dim = dim
        self.dim_out = dim_out
        self.norm1 = norm_layer(dim)

        self.window_size = window_size

        self.pool, self.q_stride = None, q_stride
        if self.q_stride:
            self.pool = nn.MaxPool2d(
                kernel_size=q_stride, stride=q_stride, ceil_mode=False
            )

        self.attn = MultiScaleAttention(
            dim,
            dim_out,
            num_heads=num_heads,
            q_pool=self.pool,
            use_toma=False,
            toma_drop_ratio=0.5,
            toma_num_tiles=64,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim_out)
        self.mlp = MLP(
            dim_out,
            int(dim_out * mlp_ratio),
            dim_out,
            num_layers=2,
            activation=act_layer,
        )

        if dim != dim_out:
            self.proj = nn.Linear(dim, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x  # B, H, W, C
        x = self.norm1(x)

        # Skip connection
        if self.dim != self.dim_out:
            shortcut = do_pool(self.proj(x), self.pool)

        # Window partition
        window_size = self.window_size
        if window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, window_size)

        # Window Attention + Q Pooling (if stage change)
        x = self.attn(x)
        if self.q_stride:
            # Shapes have changed due to Q pooling
            window_size = self.window_size // self.q_stride[0]
            H, W = shortcut.shape[1:3]

            pad_h = (window_size - H % window_size) % window_size
            pad_w = (window_size - W % window_size) % window_size
            pad_hw = (H + pad_h, W + pad_w)

        # Reverse window partition
        if self.window_size > 0:
            x = window_unpartition(x, window_size, pad_hw, (H, W))

        x = shortcut + self.drop_path(x)
        # MLP
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        # print("Hiera MultiScaleBlock output shape(x):", x.shape)
        return x


class Hiera(nn.Module):
    """
    Reference: https://arxiv.org/abs/2306.00989
    """

    def __init__(
        self,
        embed_dim: int = 96,  # initial embed dim
        num_heads: int = 1,  # initial number of heads
        drop_path_rate: float = 0.0,  # stochastic depth
        q_pool: int = 3,  # number of q_pool stages
        q_stride: Tuple[int, int] = (2, 2),  # downsample stride bet. stages
        stages: Tuple[int, ...] = (2, 3, 16, 3),  # blocks per stage
        dim_mul: float = 2.0,  # dim_mul factor at stage shift
        head_mul: float = 2.0,  # head_mul factor at stage shift
        window_pos_embed_bkg_spatial_size: Tuple[int, int] = (14, 14),
        # window size per stage, when not using global att.
        window_spec: Tuple[int, ...] = (
            8,
            4,
            14,
            7,
        ),
        # global attn in these blocks
        global_att_blocks: Tuple[int, ...] = (
            12,
            16,
            20,
        ),
        weights_path=None,
        return_interm_layers=True,  # return feats from every stage
    ):
        super().__init__()

        assert len(stages) == len(window_spec)
        self.window_spec = window_spec

        depth = sum(stages)
        self.q_stride = q_stride
        self.stage_ends = [sum(stages[:i]) - 1 for i in range(1, len(stages) + 1)]
        assert 0 <= q_pool <= len(self.stage_ends[:-1])
        self.q_pool_blocks = [x + 1 for x in self.stage_ends[:-1]][:q_pool]
        self.return_interm_layers = return_interm_layers

        self.patch_embed = PatchEmbed(
            embed_dim=embed_dim,
        )
        # Which blocks have global att?
        self.global_att_blocks = global_att_blocks

        # Windowed positional embedding (https://arxiv.org/abs/2311.05613)
        self.window_pos_embed_bkg_spatial_size = window_pos_embed_bkg_spatial_size
        self.pos_embed = nn.Parameter(
            torch.zeros(1, embed_dim, *self.window_pos_embed_bkg_spatial_size)
        )
        self.pos_embed_window = nn.Parameter(
            torch.zeros(1, embed_dim, self.window_spec[0], self.window_spec[0])
        )

        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, depth)
        ]  # stochastic depth decay rule

        cur_stage = 1
        self.blocks = nn.ModuleList()

        for i in range(depth):
            dim_out = embed_dim
            # lags by a block, so first block of
            # next stage uses an initial window size
            # of previous stage and final window size of current stage
            window_size = self.window_spec[cur_stage - 1]

            if self.global_att_blocks is not None:
                window_size = 0 if i in self.global_att_blocks else window_size

            if i - 1 in self.stage_ends:
                dim_out = int(embed_dim * dim_mul)
                num_heads = int(num_heads * head_mul)
                cur_stage += 1

            block = MultiScaleBlock(
                dim=embed_dim,
                dim_out=dim_out,
                num_heads=num_heads,
                drop_path=dpr[i],
                q_stride=self.q_stride if i in self.q_pool_blocks else None,
                window_size=window_size,
            )

            embed_dim = dim_out
            self.blocks.append(block)

        self.channel_list = (
            [self.blocks[i].dim_out for i in self.stage_ends[::-1]]
            if return_interm_layers
            else [self.blocks[-1].dim_out]
        )

        if weights_path is not None:
            with g_pathmgr.open(weights_path, "rb") as f:
                chkpt = torch.load(f, map_location="cpu")
            logging.info("loading Hiera", self.load_state_dict(chkpt, strict=False))

    def _get_pos_embed(self, hw: Tuple[int, int]) -> torch.Tensor:
        h, w = hw
        window_embed = self.pos_embed_window
        pos_embed = F.interpolate(self.pos_embed, size=(h, w), mode="bicubic")
        pos_embed = pos_embed + window_embed.tile(
            [x // y for x, y in zip(pos_embed.shape, window_embed.shape)]
        )
        pos_embed = pos_embed.permute(0, 2, 3, 1)
        return pos_embed

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.patch_embed(x)
        # x: (B, H, W, C)

        # Add pos embed
        x = x + self._get_pos_embed(x.shape[1:3])

        outputs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if (i == self.stage_ends[-1]) or (
                i in self.stage_ends and self.return_interm_layers
            ):
                feats = x.permute(0, 3, 1, 2)
                outputs.append(feats)

        # print("Hiera output feature shapes:", [o.shape for o in outputs])

        return outputs

    def get_layer_id(self, layer_name):
        # https://github.com/microsoft/unilm/blob/master/beit/optim_factory.py#L33
        num_layers = self.get_num_layers()

        if layer_name.find("rel_pos") != -1:
            return num_layers + 1
        elif layer_name.find("pos_embed") != -1:
            return 0
        elif layer_name.find("patch_embed") != -1:
            return 0
        elif layer_name.find("blocks") != -1:
            return int(layer_name.split("blocks")[1].split(".")[1]) + 1
        else:
            return num_layers + 1

    def get_num_layers(self) -> int:
        return len(self.blocks)
