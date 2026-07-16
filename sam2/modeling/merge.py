# sam2/modeling/merge.py
# (patched for bf16/fp32 matmul mismatch)
#
# 关键修复：所有出现  A @ x / matmul / bmm 之前，都把 A / A_inv / avg_A
# cast 到 x 的 device + dtype，避免：
# RuntimeError: expected scalar type Float but found BFloat16
#
# 基于你给的 merge.py 原文件改（不改逻辑，只补 dtype/device 对齐）。
# :contentReference[oaicite:0]{index=0}

from typing import Callable, Tuple, Dict, Any

import torch
from .facility_location import local_tile_wise_facility, stripe_wise_facility
from .merge_methods import tile_attention_merge, stripe_attention_merge
from .utils import do_nothing, fold_with_indices, unfold_with_indices


# ------------------------------------------------------------
# Fixed (dst_idx, A) cache: make them constant across calls
# Keyed by (device, dtype, N, num_tiles, r_per_tile, tile_size, mode)
# ------------------------------------------------------------
_FIXED_TILE_CACHE: Dict[Any, Any] = {}


def _get_fixed_tile_pack(
    *,
    device: torch.device,
    dtype: torch.dtype,
    N: int,
    num_tiles: int,
    r_per_tile: int,
    tile_size: int,
    mode: str = "uniform",
):
    """
    Return:
      dst_idx_base: (1, num_tiles, r_per_tile)  long
      A_base:       (1, num_tiles, r_per_tile, tile_size)
      Ainv_base:    (1, num_tiles, tile_size, r_per_tile)
    """
    key = (str(device), str(dtype), N, num_tiles, r_per_tile, tile_size, mode)
    if key in _FIXED_TILE_CACHE:
        return _FIXED_TILE_CACHE[key]

    # dst: pick the first r_per_tile tokens inside each tile (deterministic)
    dst_idx_base = (
        torch.arange(r_per_tile, device=device, dtype=torch.long)
        .view(1, 1, r_per_tile)
        .expand(1, num_tiles, r_per_tile)
        .contiguous()
    )

    if mode == "onehot":
        # A is constant one-hot: each destination token copies one fixed source token
        A_base = torch.zeros(
            (1, num_tiles, r_per_tile, tile_size), device=device, dtype=dtype
        )
        # scatter along last dim (tile_size)
        A_base.scatter_(
            dim=-1,
            index=dst_idx_base.unsqueeze(-1),  # (1, num_tiles, r_per_tile, 1)
            src=torch.ones((1, num_tiles, r_per_tile, 1), device=device, dtype=dtype),
        )
        Ainv_base = A_base.transpose(-1, -2).contiguous()

    elif mode == "uniform":
        # A is constant uniform averaging over the whole tile
        A_base = torch.full(
            (1, num_tiles, r_per_tile, tile_size),
            fill_value=(1.0 / float(tile_size)),
            device=device,
            dtype=dtype,
        )
        Ainv_base = A_base.transpose(-1, -2).contiguous()
    else:
        raise ValueError(f"Unknown fixed-A mode: {mode}")

    _FIXED_TILE_CACHE[key] = (dst_idx_base, A_base, Ainv_base)
    return dst_idx_base, A_base, Ainv_base


def _align_matmul_left(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Ensure A is on the same device/dtype as x, for safe matmul:
      A @ x
    """
    if A.device != x.device or A.dtype != x.dtype:
        A = A.to(device=x.device, dtype=x.dtype)
    return A


def merge_helper(
    x: torch.Tensor,
    r: int,
    num_of_tiles: int = 64,
    dst_selection: str = "original",
    merge_scheduler=None,
    key_word=None,
    rope_emb=None,
    attention_scale: float = 1000.0,
) -> Tuple[Callable, Callable]:
    """
    通用的 ToMA merge/unmerge 构造函数。

    - 如果 merge_scheduler is None：走“纯函数模式”（SAM2 用）
    - 如果 merge_scheduler 不为 None：保持原有逻辑（Flux / scheduler 用）
    """

    B, N, C = x.shape
    x = x / x.norm(dim=-1, keepdim=True)

    # ---------------- 无 scheduler：纯函数模式（给 SAM2 用） ----------------
    if merge_scheduler is None:
        if r <= 0:
            return do_nothing, do_nothing

        with torch.no_grad():
            num_dst = N - r  # keep tokens count in ToMA notation

            # ============================================================
            # NEW: fixed dst_idx + fixed A  (no facility, no attention A)
            # dst_selection="fixed_local_tile"
            # ============================================================
            if dst_selection == "fixed_local_tile":
                # get fold meta (tile_size, flatten_idx) once
                x_reshaped, flatten_idx = fold_with_indices(x, num_of_tiles)
                # x_reshaped: (B, num_tiles, tile_size, C)
                num_tiles = x_reshaped.shape[1]
                tile_size = x_reshaped.shape[2]

                # r_per_tile like original local_tile_wise_facility: integer division
                r_per_tile = max(1, int(num_dst) // int(num_tiles))
                if r_per_tile <= 0:
                    return do_nothing, do_nothing

                # build constant dst_idx and constant A
                dst_idx_base, A_base, Ainv_base = _get_fixed_tile_pack(
                    device=x.device,
                    dtype=x.dtype,
                    N=N,
                    num_tiles=num_tiles,
                    r_per_tile=r_per_tile,
                    tile_size=tile_size,
                    mode="onehot",  # change to "uniform" if you prefer
                )

                # expand to batch
                dst_idx = dst_idx_base.expand(B, -1, -1).contiguous()
                A = A_base.expand(B, -1, -1, -1).contiguous()
                A_inv = Ainv_base.expand(B, -1, -1, -1).contiguous()

                def tile_wise_merge(x_in: torch.Tensor):
                    # x_in: (B, N, C)
                    x_fold, _ = fold_with_indices(x_in, num_of_tiles)
                    # x_fold: (B, num_tiles, tile_size, C)
                    A_ = _align_matmul_left(A, x_fold)
                    x_merged = A_ @ x_fold  # (B, num_tiles, r_per_tile, C)
                    x_merged = x_merged.reshape(B, -1, x_in.shape[-1])
                    return x_merged, dst_idx, None  # extra=None (你说 RoPE 不管)

                def tile_wise_unmerge(x_in: torch.Tensor):
                    # x_in: (B, N_reduced, C)
                    x_in = x_in.reshape(B, num_tiles, -1, x_in.shape[-1])
                    Ainv_ = _align_matmul_left(A_inv, x_in)
                    res = Ainv_ @ x_in  # (B, num_tiles, tile_size, C)
                    return unfold_with_indices(res, flatten_idx)  # (B, N, C)

                return tile_wise_merge, tile_wise_unmerge

            # ============================================================
            # 原有：local_tile_wise_facility + attention A（你之前的逻辑）
            # ============================================================
            if dst_selection == "local_tile_wise_facility":
                dst_idx = local_tile_wise_facility(
                    x[0].unsqueeze(0), num_dst, num_of_tiles
                ).repeat(B, 1, 1).to(x.device)

                avg_A, A_inv, flatten_idx = tile_attention_merge(
                    x, dst_idx, num_of_tiles, attention_scale
                )

                def tile_wise_merge(x_in: torch.Tensor):
                    x_reshaped, _ = fold_with_indices(x_in, num_of_tiles)
                    # ---- dtype/device fix ----
                    avg_A_ = _align_matmul_left(avg_A, x_reshaped)
                    x_merged = avg_A_ @ x_reshaped
                    x_merged = x_merged.reshape(B, -1, x_in.shape[-1])
                    return x_merged, dst_idx, None

                def tile_wise_unmerge(x_in: torch.Tensor):
                    num_tiles = A_inv.shape[1]
                    x_in = x_in.reshape(B, num_tiles, -1, x_in.shape[-1])
                    # ---- dtype/device fix ----
                    Ainv_ = _align_matmul_left(A_inv, x_in)
                    res = Ainv_ @ x_in
                    return unfold_with_indices(res, flatten_idx)

                return tile_wise_merge, tile_wise_unmerge

            elif dst_selection == "global_stripe_wise_facility":
                raise ValueError(
                    "dst_selection='global_stripe_wise_facility' is not implemented for merge_scheduler=None"
                )
            else:
                raise ValueError(f"Unknown dst_selection: {dst_selection}")

    # ---------------- 有 scheduler：保持 ToMA 原始逻辑（Flux 用） ----------------
    if key_word == "image":
        if_recompute_attn, if_not_merge = merge_scheduler.step_for_image()
    elif key_word == "text":
        if_recompute_attn, if_not_merge = merge_scheduler.step_for_text()
        dst_selection = "global_stripe_wise_facility"
        return False, False
    else:
        return do_nothing, do_nothing

    if if_not_merge:
        return False, False

    if r <= 0:
        return do_nothing, do_nothing

    with torch.no_grad():
        num_dst = N - r

        def select_destination():
            if dst_selection == "local_tile_wise_facility":
                dst_idx = (
                    local_tile_wise_facility(x[0].unsqueeze(0), num_dst, num_of_tiles)
                    .repeat(B, 1, 1)
                    .to(x.device)
                )
            elif dst_selection == "global_stripe_wise_facility":
                dst_idx = (
                    stripe_wise_facility(x[0].unsqueeze(0), num_dst, num_of_tiles)
                    .repeat(B, 1)
                    .to(x.device)
                )
            else:
                raise ValueError(f"Unknown dst_selection: {dst_selection}")
            return dst_idx

        if if_recompute_attn:
            if dst_selection == "local_tile_wise_facility":
                dst_idx = merge_scheduler.get_dst_idx_general(
                    select_destination, key_word
                ).to(x.device)
                A, A_inv, flatten_idx = merge_scheduler.get_A_general(
                    tile_attention_merge,
                    key_word,
                    True,
                    x,
                    dst_idx,
                    num_of_tiles,
                    attention_scale,
                )
                rope_emb, _ = fold_with_indices(rope_emb, num_of_tiles)
                image_rotary_emb = torch.gather(
                    rope_emb,
                    dim=2,
                    index=dst_idx.repeat(2, 1, 1)
                    .unsqueeze(-1)
                    .expand(-1, -1, -1, rope_emb.size(-1)),
                ).to(x.device)
                image_rotary_emb = image_rotary_emb.reshape(2, -1, rope_emb.size(-1))
                image_rotary_emb = merge_scheduler.get_rope_emb_general(
                    image_rotary_emb, key_word
                )
            elif dst_selection == "global_stripe_wise_facility":
                dst_idx = merge_scheduler.get_dst_idx_general(select_destination, key_word)
                A, A_inv = merge_scheduler.get_A_general(
                    stripe_attention_merge,
                    key_word,
                    False,
                    x,
                    dst_idx,
                    num_of_tiles,
                    attention_scale,
                )
                image_rotary_emb = torch.gather(
                    rope_emb,
                    dim=1,
                    index=dst_idx.expand(2, -1, rope_emb.size(-1)),
                )
                image_rotary_emb = merge_scheduler.get_rope_emb_general(
                    image_rotary_emb, key_word
                )
            else:
                raise ValueError(f"Unknown dst_selection: {dst_selection}")
        else:
            dst_idx = merge_scheduler.get_dst_idx_general(do_nothing, key_word, x)
            if dst_selection == "local_tile_wise_facility":
                A, A_inv, flatten_idx = merge_scheduler.get_A_general(
                    do_nothing, key_word, True, x
                )
            else:
                A, A_inv = merge_scheduler.get_A_general(do_nothing, key_word, False, x)
            image_rotary_emb = merge_scheduler.get_rope_emb_general(None, key_word)

    def merge(x_in: torch.Tensor) -> torch.Tensor:
        # ---- dtype/device fix ----
        A_ = _align_matmul_left(A, x_in)
        return torch.matmul(A_, x_in), dst_idx, image_rotary_emb

    def unmerge(x_in: torch.Tensor) -> torch.Tensor:
        # ---- dtype/device fix ----
        Ainv_ = _align_matmul_left(A_inv, x_in)
        return torch.bmm(Ainv_, x_in)

    if dst_selection == "local_tile_wise_facility":

        def tile_wise_merge(x_in: torch.Tensor) -> torch.Tensor:
            x_reshaped, _ = fold_with_indices(x_in, num_of_tiles)
            # ---- dtype/device fix ----
            A_ = _align_matmul_left(A, x_reshaped)
            x_merged = A_ @ x_reshaped
            x_merged = x_merged.reshape(B, -1, C)
            return x_merged.reshape(B, -1, C), dst_idx, image_rotary_emb

        def tile_wise_unmerge(x_in: torch.Tensor) -> torch.Tensor:
            num_tiles = A_inv.shape[1]
            x_in = x_in.reshape(B, num_tiles, -1, C)
            # ---- dtype/device fix ----
            Ainv_ = _align_matmul_left(A_inv, x_in)
            res = Ainv_ @ x_in
            unfold_x = unfold_with_indices(res, flatten_idx)
            return unfold_x

        return tile_wise_merge, tile_wise_unmerge

    return merge, unmerge
