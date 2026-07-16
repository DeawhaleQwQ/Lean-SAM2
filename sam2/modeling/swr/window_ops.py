from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from sam2.modeling.backbones.utils import (
    window_partition as _window_partition,
    window_unpartition as _window_unpartition,
)


def window_partition(
    x: torch.Tensor, window_size: int
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
    """切分 BHWC 窗口，并记录补齐尺寸和原始尺寸。"""
    windows, pad_hw = _window_partition(x, window_size)
    orig_hw = (x.shape[1], x.shape[2])
    return windows, pad_hw, orig_hw


def window_unpartition(
    windows: torch.Tensor,
    window_size: int,
    pad_hw: Tuple[int, int],
    orig_hw: Tuple[int, int],
    B: int,
) -> torch.Tensor:
    """还原 BHWC 窗口；保留 `B` 用于兼容和 batch 检查。"""
    x = _window_unpartition(windows, window_size, pad_hw, orig_hw)
    if B is not None and x.shape[0] != B:
        raise ValueError(
            f"window_unpartition batch mismatch: expected {B}, got {x.shape[0]}"
        )
    return x


def cumulative_threshold_selection(
    weights: torch.Tensor,
    threshold: float = 0.6,
    max_sel_win_num: Optional[int] = None,
) -> torch.Tensor:
    """按累计阈值选择窗口，支持 [N] 和 [B, N] 输入。"""
    if weights is None:
        return torch.empty(0, dtype=torch.long)
    if not torch.is_tensor(weights):
        weights = torch.as_tensor(weights)

    w = weights.detach().float()
    if w.ndim == 1:
        w = w.unsqueeze(0)
    elif w.ndim > 2:
        w = w.reshape(w.shape[0], -1)

    if w.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=w.device)

    B, N = w.shape
    sorted_weights, sorted_indices = torch.sort(w, dim=1, descending=True)
    cumsum = torch.cumsum(sorted_weights, dim=1)
    exceed_mask = cumsum >= float(threshold)

    has_exceed = exceed_mask.any(dim=1)
    first_exceed_pos = torch.argmax(exceed_mask.float(), dim=1)
    select_counts = torch.where(
        has_exceed,
        first_exceed_pos + 1,
        torch.full_like(first_exceed_pos, N),
    )
    if max_sel_win_num is not None:
        select_counts = torch.clamp(select_counts, max=int(max_sel_win_num))

    positions = torch.arange(N, device=w.device).unsqueeze(0)
    selection_mask = positions < select_counts.unsqueeze(1)
    selected_indices = sorted_indices[selection_mask]
    return selected_indices.to(dtype=torch.long)


def _pool_to_window_sums(
    x_4d: torch.Tensor,
    feat_hw: Tuple[int, int],
    window_size: int,
    mode: str,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """[N, 1, H, W] -> [N, num_windows]，对每个窗口区域求和。"""
    h2, w2 = int(feat_hw[0]), int(feat_hw[1])
    ws = int(window_size)
    if ws <= 0:
        raise ValueError(f"window_size must be > 0, got {ws}")

    if mode == "nearest":
        x_4d = F.interpolate(x_4d, size=(h2, w2), mode="nearest")
    else:
        x_4d = F.interpolate(x_4d, size=(h2, w2), mode=mode, align_corners=False)

    pad_h = (ws - h2 % ws) % ws
    pad_w = (ws - w2 % ws) % ws
    if pad_h > 0 or pad_w > 0:
        x_4d = F.pad(x_4d, (0, pad_w, 0, pad_h))

    hp = h2 + pad_h
    wp = w2 + pad_w
    gh = hp // ws
    gw = wp // ws

    n = x_4d.shape[0]
    pooled_sum = (
        x_4d.reshape(n, 1, gh, ws, gw, ws)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(n, gh * gw, ws * ws)
        .sum(dim=-1)
    )
    return pooled_sum.reshape(pooled_sum.shape[0], -1), (h2, w2, gh, gw)


def saliency_to_pf_window_ids(
    pt_sen_region_4d: torch.Tensor,
    feat_hw: Tuple[int, int],
    window_size: int,
    wb_theta: float,
    max_sel_win_num: Optional[int] = None,
    return_window_scores: bool = False,
):
    """提示显著图 -> PF 窗口下标。"""
    win_sums, _ = _pool_to_window_sums(
        pt_sen_region_4d.float().clamp_min(0.0),
        feat_hw=feat_hw,
        window_size=window_size,
        mode="bilinear",
    )
    if win_sums.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=pt_sen_region_4d.device)
        if return_window_scores:
            return empty, win_sums
        return empty

    selected = cumulative_threshold_selection(
        win_sums, threshold=wb_theta, max_sel_win_num=max_sel_win_num
    )
    if return_window_scores:
        return selected, win_sums
    return selected


def mask_to_window_ids(
    mask_region_4d: torch.Tensor,
    feat_hw: Tuple[int, int],
    window_size: int,
    theta_occ: float,
) -> torch.Tensor:
    """预测掩码 -> 目标窗口下标。"""
    if mask_region_4d is None or mask_region_4d.numel() == 0:
        return torch.empty(0, dtype=torch.long)

    h2, w2 = int(feat_hw[0]), int(feat_hw[1])
    ws = int(window_size)
    if ws <= 0 or h2 <= 0 or w2 <= 0:
        return torch.empty(0, dtype=torch.long, device=mask_region_4d.device)

    # 兼容按占用比例选窗
    if float(theta_occ) > 0.0:
        win_sums, _ = _pool_to_window_sums(
            mask_region_4d.float(),
            feat_hw=feat_hw,
            window_size=window_size,
            mode="nearest",
        )
        occ_thresh = float(theta_occ) * float(window_size * window_size)
        occ = win_sums > occ_thresh
        occ_any = occ.any(dim=0)
        return torch.nonzero(occ_any, as_tuple=False).reshape(-1).to(dtype=torch.long)

    masks = mask_region_4d.float()
    n, _, hm, wm = masks.shape
    gh = (h2 + ws - 1) // ws
    gw = (w2 + ws - 1) // ws
    total_windows = gh * gw

    # 合并所有候选掩码
    union_mask = torch.any(masks > 0, dim=0)[0]
    y_coords, x_coords = torch.nonzero(union_mask, as_tuple=True)
    if y_coords.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=masks.device)

    # 掩码像素 -> stage 2 token -> 窗口下标
    y_win = ((y_coords.long() * h2) // max(1, hm)) // ws
    x_win = ((x_coords.long() * w2) // max(1, wm)) // ws
    y_win = y_win.clamp_(0, gh - 1)
    x_win = x_win.clamp_(0, gw - 1)
    merged = y_win * gw + x_win
    merged = merged[(merged >= 0) & (merged < total_windows)]
    if merged.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=masks.device)
    return torch.unique(merged, sorted=True).to(dtype=torch.long)


def dilate_window_ids(
    win_ids: torch.Tensor,
    grid_hw: Tuple[int, int],
    dilation: int,
    device: torch.device,
) -> torch.Tensor:
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    if win_ids is None:
        return torch.empty(0, dtype=torch.long, device=device)
    if not torch.is_tensor(win_ids):
        win_ids = torch.as_tensor(win_ids, device=device, dtype=torch.long)
    win_ids = win_ids.to(device=device, dtype=torch.long).reshape(-1)

    total = gh * gw
    win_ids = win_ids[(win_ids >= 0) & (win_ids < total)]
    if win_ids.numel() == 0 or int(dilation) <= 0:
        return torch.unique(win_ids, sorted=True)

    grid = torch.zeros((1, 1, gh, gw), device=device, dtype=torch.float32)
    grid.view(-1)[torch.unique(win_ids)] = 1.0
    for _ in range(int(dilation)):
        grid = F.max_pool2d(grid, kernel_size=3, stride=1, padding=1)
        grid = (grid > 0).float()
    return torch.nonzero(grid.view(-1) > 0, as_tuple=False).reshape(-1).to(dtype=torch.long)
