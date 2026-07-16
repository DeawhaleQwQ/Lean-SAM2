# facility_location_toma.py

import math
import torch


# -----------------------------
# Representative selection mode
# -----------------------------
# "random":  随机选代表（你现在的逻辑）
# "facility": 原版子模贪心 facility location（来自 facility_location.py 的 batched_facility_location）
_REP_MODE = "random"


def set_rep_mode(mode: str) -> None:
    """
    Set representative selection mode.

    Args:
        mode: "random" or "facility"
    """
    global _REP_MODE
    if mode not in ("random", "facility"):
        raise ValueError(f"Unknown rep mode: {mode}. Use 'random' or 'facility'.")
    _REP_MODE = mode


def get_rep_mode() -> str:
    return _REP_MODE


# -----------------------------
# Two implementations
# -----------------------------
def _batched_random_reps(x: torch.Tensor, r: int) -> torch.Tensor:
    """
    随机选代表 token（不做子模贪心）。
    x: (B, N, C)
    r: 要选多少个代表 token
    return: (B, r) 代表 token 的下标
    """
    B, N, _ = x.shape
    assert 0 < r <= N, "r should be within the range (0, N]"
    scores = torch.rand(B, N, device=x.device)
    _, reps = scores.topk(k=r, dim=1)
    return reps


def _batched_facility_reps(x: torch.Tensor, r: int) -> torch.Tensor:
    """
    原版 facility location 子模贪心（从 facility_location.py 搬过来，避免额外 import / 循环依赖）。
    x: (B, N, C)
    r: number of representatives
    return: (B, r) indices
    """
    B, N, _ = x.shape
    assert 0 < r <= N, "r should be within the range (0, N]"
    device = x.device

    x = x.float()
    import torch.nn.functional as F
    x = F.normalize(x, p=2, dim=-1)

    similarity_matrix = x @ x.transpose(-1, -2)  # (B, N, N)

    row_sums = torch.sum(similarity_matrix, dim=2)
    init_v = torch.argmax(row_sums, dim=1)  # (B,)

    max_sim = torch.gather(
        similarity_matrix, 1, init_v.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, N)
    ).squeeze(1)  # (B, N)

    representatives = torch.zeros(B, r, dtype=torch.long, device=similarity_matrix.device)
    representatives[:, 0] = init_v

    for i in range(1, r):
        expanded_max_sim = max_sim.unsqueeze(1).expand(B, N, N)
        differences = torch.relu(similarity_matrix - expanded_max_sim)
        row_sums = torch.sum(differences, dim=2)
        next_v = torch.argmax(row_sums, dim=1)
        representatives[:, i] = next_v
        max_sim = torch.max(max_sim, similarity_matrix[torch.arange(B, device=device), next_v])

    return representatives


def batched_facility_location(x: torch.Tensor, r: int, mode: str = None) -> torch.Tensor:
    """
    Wrapper: choose representatives by mode.

    Args:
        mode: None -> use global _REP_MODE
              "random" or "facility"
    """
    if mode is None:
        mode = _REP_MODE
    if mode == "random":
        return _batched_random_reps(x, r)
    if mode == "facility":
        return _batched_facility_reps(x, r)
    raise ValueError(f"Unknown rep mode: {mode}")


# -----------------------------
# Your original APIs (unchanged usage)
# -----------------------------
def stripe_wise_facility(x, r, k, rep_mode: str = None):
    B, N, C = x.shape
    assert 0 < r <= N, "r should be within the range (0, N]"

    if N % k != 0:
        pad = k - N % k
        x = torch.cat([x, torch.zeros(B, pad, C, device=x.device)], dim=1)

    chunk_size = N // k
    r_per_chunk = r // k

    chunked_x = x.view(k, chunk_size, C)

    stacked_representatives = batched_facility_location(chunked_x, r_per_chunk, mode=rep_mode)
    stacked_representatives = torch.sort(stacked_representatives, dim=1).values
    representatives = stacked_representatives.view(1, k * r_per_chunk)

    remap_offset = (
        torch.arange(0, k, device=x.device).repeat_interleave(r_per_chunk).unsqueeze(0)
        * chunk_size
    )
    representatives = representatives + remap_offset
    return representatives


def _best_hw_factorization(N: int):
    root = int(math.isqrt(N))
    best = None
    best_score = None
    for w in range(1, root + 1):
        if N % w != 0:
            continue
        h = N // w
        H, W = (h, w) if h >= w else (w, h)
        score = abs(H - W)
        if best is None or score < best_score:
            best = (H, W)
            best_score = score
    if best is None:
        return N, 1
    return best


def local_tile_wise_facility(x, r, num_patches, rep_mode: str = None):
    """
    Divide tokens into regional patches and perform facility-location per patch.
    Now supports rectangular HxW.
    """
    B, HW, C = x.shape
    assert 0 < r <= HW, "r should be within the range (0, N]"

    # Original code assumes batch=1 for facility; keep behavior
    x = x[0].unsqueeze(0)

    pps_req = int(num_patches ** 0.5)
    if pps_req <= 0:
        pps_req = 1

    H, W = _best_hw_factorization(HW)

    # find a factorization that is divisible by pps_req if possible
    best = None
    best_score = None
    root = int(math.isqrt(HW))
    for w in range(1, root + 1):
        if HW % w != 0:
            continue
        h = HW // w
        HH, WW = (h, w) if h >= w else (w, h)
        if (HH % pps_req == 0) and (WW % pps_req == 0):
            score = abs(HH - WW)
            if best is None or score < best_score:
                best = (HH, WW)
                best_score = score
    if best is not None:
        H, W = best

    # auto decrease pps if needed
    pps = pps_req
    while pps > 1 and ((H % pps != 0) or (W % pps != 0)):
        pps -= 1
    eff_patches = pps * pps

    # reps per patch
    r_per_patch = max(1, int(r) // int(eff_patches))

    patch_h = H // pps
    patch_w = W // pps

    # reshape to (1, H, W, C)
    x = x.view(1, H, W, C)

    # unfold into patches
    x = x.permute(0, 3, 1, 2)  # (1, C, H, W)
    patches = x.unfold(2, patch_h, patch_h).unfold(3, patch_w, patch_w)

    stacked_patches = (
        patches.contiguous()
        .view(1, C, -1, patch_h * patch_w)
        .permute(0, 2, 3, 1)
    )

    stacked_representatives = batched_facility_location(
        stacked_patches.reshape(eff_patches, patch_h * patch_w, C),
        r_per_patch,
        mode=rep_mode,
    ).reshape(1, eff_patches, r_per_patch)

    stacked_representatives = stacked_representatives.repeat(B, 1, 1)
    return stacked_representatives
