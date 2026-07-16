from typing import Any, Dict, Iterable, Optional, Tuple

import torch

from sam2.modeling.swr.window_ops import (
    dilate_window_ids,
    mask_to_window_ids,
    saliency_to_pf_window_ids,
)


class SWRWindowSelector:
    """基础选窗：预测掩码窗口与 PF 窗口取并集。"""

    def __init__(
        self,
        window_size: int,
        wb_theta: float = 0.6,
        theta_occ: float = 0.0,
        theta_obj: float = 5.0,
        dilation: int = 0,
        max_sel_win_num: Optional[int] = None,
        use_saliency: bool = True,
        device=None,
    ):
        if window_size <= 0:
            raise ValueError(f"window_size must be > 0, got {window_size}")
        self.window_size = int(window_size)
        self.wb_theta = float(wb_theta)
        self.theta_occ = float(theta_occ)
        self.theta_obj = float(theta_obj)
        self.dilation = int(dilation)
        self.max_sel_win_num = max_sel_win_num
        self.use_saliency = bool(use_saliency)
        self.device = torch.device(device) if device is not None else None
        self.last_stats: Dict[str, Any] = {}

    def _resolve_device(self, *items):
        for it in items:
            if torch.is_tensor(it):
                return it.device
        return self.device if self.device is not None else torch.device("cpu")

    def _coerce_mask_4d(self, x, device: torch.device) -> Optional[torch.Tensor]:
        if x is None:
            return None
        if isinstance(x, (list, tuple)):
            parts = [self._coerce_mask_4d(v, device) for v in x]
            parts = [p for p in parts if p is not None]
            if not parts:
                return None
            return torch.cat(parts, dim=0)
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        x = x.detach().to(device=device, dtype=torch.float32)

        if x.ndim == 2:  # 单张 [H, W] 掩码
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 3:  # N 张 [H, W] 掩码
            x = x.unsqueeze(1)
        elif x.ndim == 4:
            # 合并 batch 和候选掩码维
            b, m, h, w = x.shape
            x = x.reshape(b * m, 1, h, w)
        else:
            return None
        return x

    def _coerce_saliency_4d(self, x, device: torch.device) -> Optional[torch.Tensor]:
        if x is None:
            return None
        if isinstance(x, (list, tuple)):
            parts = [self._coerce_saliency_4d(v, device) for v in x]
            parts = [p for p in parts if p is not None]
            if not parts:
                return None
            return torch.cat(parts, dim=0)
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        x = x.detach().to(device=device, dtype=torch.float32)

        if x.ndim == 1:
            n = int(x.numel())
            side = int(round(n**0.5))
            if side * side != n:
                return None
            x = x.view(1, 1, side, side)
        elif x.ndim == 2:
            x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 3:
            # [N, H, W] 或 [1, H, W]
            x = x.unsqueeze(1)
        elif x.ndim == 4:
            # 通道平均
            if x.shape[1] != 1:
                x = x.mean(dim=1, keepdim=True)
        else:
            return None
        return x

    def _coerce_obj_scores(
        self, obj_scores, device: torch.device
    ) -> Optional[torch.Tensor]:
        if obj_scores is None:
            return None
        if isinstance(obj_scores, torch.Tensor):
            t = obj_scores.detach().to(device=device, dtype=torch.float32).reshape(-1)
            return t if t.numel() > 0 else None
        if isinstance(obj_scores, Iterable) and not isinstance(obj_scores, (str, bytes)):
            vals = []
            for it in obj_scores:
                if it is None:
                    continue
                if torch.is_tensor(it):
                    if it.numel() == 0:
                        continue
                    vals.append(float(it.detach().float().reshape(-1)[0].item()))
                else:
                    vals.append(float(it))
            if not vals:
                return None
            return torch.tensor(vals, device=device, dtype=torch.float32)
        return torch.tensor([float(obj_scores)], device=device, dtype=torch.float32)

    def _grid_meta(self, feat_hw_stage2: Tuple[int, int]) -> Tuple[int, int, int, int]:
        h2, w2 = int(feat_hw_stage2[0]), int(feat_hw_stage2[1])
        ws = self.window_size
        hp = ((h2 + ws - 1) // ws) * ws
        wp = ((w2 + ws - 1) // ws) * ws
        gh = hp // ws
        gw = wp // ws
        return h2, w2, gh, gw

    def select(
        self,
        mask_region,
        pt_sen_region,
        feat_hw_stage2: Tuple[int, int],
        obj_scores=None,
    ) -> Optional[torch.Tensor]:
        device = self._resolve_device(mask_region, pt_sen_region, obj_scores)
        h2, w2, gh, gw = self._grid_meta(feat_hw_stage2)
        total_windows = gh * gw

        mask_4d = self._coerce_mask_4d(mask_region, device=device)
        sal_4d = self._coerce_saliency_4d(pt_sen_region, device=device)
        score_t = self._coerce_obj_scores(obj_scores, device=device)

        if mask_4d is None and sal_4d is None:
            full = torch.arange(total_windows, device=device, dtype=torch.long)
            self.last_stats = {
                "feat_hw_stage2": (h2, w2),
                "window_size": self.window_size,
                "WB_theta": self.wb_theta,
                "total_windows": total_windows,
                "num_pred": 0,
                "num_salient": 0,
                "num_selected": total_windows,
                "mask_empty": True,
                "low_conf": False,
                "use_saliency_now": False,
                "mask_win_id": torch.empty(0, dtype=torch.long, device=device),
                "PF_win_id": torch.empty(0, dtype=torch.long, device=device),
                "pf_window_scores": torch.empty((0, total_windows), dtype=torch.float32, device=device),
                "obj_scores": torch.empty(0, dtype=torch.float32, device=device),
            }
            # 启动帧选择全部窗口
            return full

        mask_win_id = (
            mask_to_window_ids(
                mask_region_4d=mask_4d,
                feat_hw=(h2, w2),
                window_size=self.window_size,
                theta_occ=self.theta_occ,
            )
            if mask_4d is not None
            else torch.empty(0, dtype=torch.long, device=device)
        )

        mask_empty = mask_win_id.numel() == 0
        low_conf = False
        use_saliency_now = self.use_saliency and sal_4d is not None
        if use_saliency_now:
            # 空掩码或低置信时启用 PF 分支
            if score_t is not None and score_t.numel() > 0:
                low_conf = bool(torch.any(score_t < self.theta_obj).item())
            use_saliency_now = bool(mask_empty or low_conf)

        if use_saliency_now:
            pf_win_id, pf_window_scores = saliency_to_pf_window_ids(
                pt_sen_region_4d=sal_4d,
                feat_hw=(h2, w2),
                window_size=self.window_size,
                wb_theta=self.wb_theta,
                max_sel_win_num=self.max_sel_win_num,
                return_window_scores=True,
            )
        else:
            pf_win_id = torch.empty(0, dtype=torch.long, device=device)
            pf_window_scores = torch.empty((0, total_windows), dtype=torch.float32, device=device)

        if mask_win_id.numel() == 0 and pf_win_id.numel() == 0:
            # 无选窗信号时选择全部窗口
            sel = torch.arange(total_windows, dtype=torch.long, device=device)
        else:
            sel = torch.unique(torch.cat([mask_win_id, pf_win_id], dim=0), sorted=True)
            if self.dilation > 0:
                sel = dilate_window_ids(
                    sel, grid_hw=(gh, gw), dilation=self.dilation, device=device
                )
                sel = torch.unique(sel, sorted=True)

        self.last_stats = {
            "feat_hw_stage2": (h2, w2),
            "window_size": self.window_size,
            "WB_theta": self.wb_theta,
            "total_windows": total_windows,
            "num_pred": int(mask_win_id.numel()),
            "num_salient": int(pf_win_id.numel()),
            "num_selected": int(sel.numel()),
            "mask_empty": bool(mask_empty),
            "low_conf": bool(low_conf),
            "use_saliency_now": bool(use_saliency_now),
            "mask_win_id": mask_win_id,
            "PF_win_id": pf_win_id,
            "pf_window_scores": pf_window_scores,
            "obj_scores": score_t if score_t is not None else torch.empty(0, dtype=torch.float32, device=device),
        }
        return sel
