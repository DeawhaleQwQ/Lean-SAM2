import math
import torch
from typing import Union, Tuple


def isinstance_str(x: object, cls_name: str):
    """
    Checks whether x has any class *named* cls_name in its ancestry.
    Doesn't require access to the class's implementation.

    Useful for patching!
    """
    for _cls in x.__class__.__mro__:
        if _cls.__name__ == cls_name:
            return True
    return False


def do_nothing(x: torch.Tensor, mode: str = None):
    """Identity function that returns the input unchanged."""
    return x


def mps_gather_workaround(input, dim, index):
    """Workaround for gather operation on MPS devices."""
    if input.shape[-1] == 1:
        return torch.gather(
            input.unsqueeze(-1), dim - 1 if dim < 0 else dim, index.unsqueeze(-1)
        ).squeeze(-1)
    else:
        return torch.gather(input, dim, index)


def _best_hw_factorization(N: int, prefer_close_to_square: bool = True):
    """
    Find (H, W) s.t. H*W == N.
    Default: choose factor pair closest to square (min |H-W|).
    """
    root = int(math.isqrt(N))
    best = None
    best_score = None
    for w in range(1, root + 1):
        if N % w != 0:
            continue
        h = N // w
        # normalize to H >= W (not required but stable)
        H, W = (h, w) if h >= w else (w, h)
        score = abs(H - W) if prefer_close_to_square else -W
        if best is None or score < best_score:
            best = (H, W)
            best_score = score
    if best is None:
        # N should always have at least (N,1)
        return N, 1
    return best


def _infer_hw_and_tiles(N: int, num_tiles: int):
    """
    Infer H, W and a tile grid size (tps) such that:
      - H*W == N
      - H % tps == 0 and W % tps == 0 (so tile_h, tile_w are integers)
    If the requested sqrt(num_tiles) doesn't divide, we auto-decrease tps.
    """
    tps_req = int(num_tiles ** 0.5)
    if tps_req <= 0:
        tps_req = 1

    # Start from the factor pair closest to square
    H, W = _best_hw_factorization(N, prefer_close_to_square=True)

    # Try to find a factorization that works with tps_req divisibility
    # by scanning all divisors and picking the closest-to-square among valid ones.
    best = None
    best_score = None
    root = int(math.isqrt(N))
    for w in range(1, root + 1):
        if N % w != 0:
            continue
        h = N // w
        HH, WW = (h, w) if h >= w else (w, h)

        if (HH % tps_req == 0) and (WW % tps_req == 0):
            score = abs(HH - WW)
            if best is None or score < best_score:
                best = (HH, WW)
                best_score = score

    if best is not None:
        H, W = best

    # If still not divisible, reduce tps until divisible.
    tps = tps_req
    while tps > 1 and ((H % tps != 0) or (W % tps != 0)):
        tps -= 1

    # final tiles per side
    tile_h = H // tps
    tile_w = W // tps
    eff_num_tiles = tps * tps

    return H, W, tps, tile_h, tile_w, eff_num_tiles


def fold_with_indices(x, num_tiles):
    """
    Fold the input tensor into tiles for tile-wise processing.
    Used for local tile-wise facility location / fixed_local_tile merging (image processing).

    OLD ASSUMPTION (bug): H = W = int(sqrt(N))
    NEW: infer (H, W) from N with factorization, supports rectangular grids (e.g., 64x128 for N=8192),
         and auto-adjust tile grid (tps) so H and W are divisible by tps.
    """
    B, N, C = x.shape

    H, W, tps, tile_h, tile_w, eff_num_tiles = _infer_hw_and_tiles(N, num_tiles)

    # One-time warning (avoid spam)
    warn_key = (N, num_tiles, H, W, tps)
    if not hasattr(fold_with_indices, "_warned_keys"):
        fold_with_indices._warned_keys = set()
    if warn_key not in fold_with_indices._warned_keys:
        fold_with_indices._warned_keys.add(warn_key)
        if H * W != N:
            print(f"[fold_with_indices] WARNING: inferred H*W != N? H={H}, W={W}, N={N}")
        if eff_num_tiles != num_tiles:
            print(
                f"[fold_with_indices] NOTE: num_tiles={num_tiles} -> effective_tiles={eff_num_tiles} "
                f"(tiles_per_side={tps}) for N={N} (H={H}, W={W})"
            )
        else:
            if H != W:
                print(
                    f"[fold_with_indices] NOTE: rectangular grid inferred for N={N}: H={H}, W={W}, tiles_per_side={tps}"
                )

    idx = torch.arange(N, device=x.device, dtype=torch.long).view(1, H, W, 1)

    # base strides for idx: (H*W, W, 1, 1)
    s0, s1, s2, s3 = idx.stride()

    # tile view: (1, tps, tps, tile_h, tile_w, 1)
    # strides:
    #   tile_row step: tile_h rows -> tile_h * s1
    #   tile_col step: tile_w cols -> tile_w * s2
    tile_idx = torch.as_strided(
        idx,
        (1, tps, tps, tile_h, tile_w, 1),
        (s0, tile_h * s1, tile_w * s2, s1, s2, s3),
    )

    # flatten all tiles back into length N (still a permutation of 0..N-1)
    flatten_tile_idx = tile_idx.reshape(1, N, 1).expand(B, -1, C)

    flatten_tile_x = torch.gather(x, 1, flatten_tile_idx)

    # tile_size = tile_h * tile_w
    tile_x = flatten_tile_x.reshape(B, eff_num_tiles, -1, C)

    return tile_x, flatten_tile_idx


def unfold_with_indices(x_prime, flatten_tile_idx):
    """
    Unfold the tiled tensor back to original shape.
    Used for local tile-wise facility location (image processing).
    """
    B, N, C = flatten_tile_idx.shape

    x_prime = x_prime.reshape(B, -1, C)

    restored_x = torch.zeros_like(flatten_tile_idx, dtype=x_prime.dtype)
    restored_x = restored_x.scatter(1, flatten_tile_idx, x_prime)

    return restored_x


def apply_rotary_emb(
    x: torch.Tensor,
    freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor]],
    use_real: bool = True,
    use_real_unbind_dim: int = -1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to input tensors using the given frequency tensor.
    """
    if use_real:
        cos, sin = freqs_cis  # [S, D]
        cos = cos[None, None]
        sin = sin[None, None]
        cos, sin = cos.to(x.device), sin.to(x.device)

        if use_real_unbind_dim == -1:
            x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
            x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        elif use_real_unbind_dim == -2:
            x_real, x_imag = x.reshape(*x.shape[:-1], 2, -1).unbind(-2)
            x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        else:
            raise ValueError(f"`use_real_unbind_dim={use_real_unbind_dim}` but should be -1 or -2.")

        out = (x.float() * cos + x_rotated.float() * sin).to(x.dtype)
        return out
    else:
        x_rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_cis = freqs_cis.unsqueeze(2)
        x_out = torch.view_as_real(x_rotated * freqs_cis).flatten(3)
        return x_out.type_as(x)
