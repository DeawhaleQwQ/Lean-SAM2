import contextlib
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from sam2.modeling.backbones.image_encoder_toma import ImageEncoder
from sam2.modeling.swr.window_ops import window_partition, window_unpartition

try:
    from sam2.modeling.backbones.bypass_modeling import (
        BottleneckAdapter as _RefBottleneckAdapter,
        ConvBottleneckAdapter as _RefConvBottleneckAdapter,
    )
except Exception:
    _RefBottleneckAdapter = None
    _RefConvBottleneckAdapter = None


class _FallbackBottleneckAdapter(nn.Module):
    """备用瓶颈旁路。"""

    def __init__(self, input_dim: int, bottleneck_dim: int, dropout: float = 0.1):
        super().__init__()
        self.down_project = nn.Linear(input_dim, bottleneck_dim)
        self.up_project = nn.Linear(bottleneck_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.norm = nn.LayerNorm(normalized_shape=input_dim, eps=1e-6)

        nn.init.kaiming_normal_(
            self.down_project.weight, mode="fan_in", nonlinearity="relu"
        )
        nn.init.normal_(self.up_project.weight, std=1e-3)
        nn.init.zeros_(self.down_project.bias)
        nn.init.zeros_(self.up_project.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.down_project(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.up_project(x)
        return x + residual


class _FallbackConvBottleneckAdapter(nn.Module):
    def __init__(self, input_dim: int, bottleneck_dim: int, dropout: float = 0.1):
        super().__init__()
        self.down_project = nn.Linear(input_dim, bottleneck_dim)
        self.depthwise_conv = nn.Conv2d(
            bottleneck_dim,
            bottleneck_dim,
            kernel_size=3,
            padding=1,
            groups=bottleneck_dim,
        )
        self.up_project = nn.Linear(bottleneck_dim, input_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.norm = nn.LayerNorm(normalized_shape=input_dim, eps=1e-6)

        nn.init.kaiming_normal_(
            self.down_project.weight, mode="fan_in", nonlinearity="relu"
        )
        nn.init.dirac_(self.depthwise_conv.weight)
        nn.init.normal_(self.up_project.weight, std=1e-3)
        nn.init.zeros_(self.down_project.bias)
        nn.init.zeros_(self.depthwise_conv.bias)
        nn.init.zeros_(self.up_project.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.down_project(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.depthwise_conv(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.activation(x)
        x = self.dropout(x)
        x = self.up_project(x)
        return x + residual


_BottleneckAdapter = _RefBottleneckAdapter or _FallbackBottleneckAdapter
_ConvBottleneckAdapter = _RefConvBottleneckAdapter or _FallbackConvBottleneckAdapter


def _conv2d_out_dim(
    size: int, kernel: int, stride: int, padding: int, dilation: int = 1
) -> int:
    return (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


class ImageEncoderSWR(ImageEncoder):
    """TARR 图像编码器：选中窗口走原编码器，其余窗口走轻量旁路。"""

    def __init__(
        self,
        trunk: nn.Module,
        neck: nn.Module,
        scalp: int = 0,
        swr_stage_idx: int = 2,
        swr_bottleneck_ratio: float = 0.5,
        swr_final_global_layer: Optional[int] = None,
        swr_bypass_layers: Optional[Sequence[int]] = None,
        swr_replace_stage2_with_single_bypass: bool = False,
        swr_bypass_adapter_type: str = "bottleneck",
        swr_route_segments: Optional[Sequence] = None,
        swr_debug: bool = False,
    ):
        super().__init__(trunk=trunk, neck=neck, scalp=scalp)
        self.swr_stage_idx = int(swr_stage_idx)
        self.swr_bottleneck_ratio = float(swr_bottleneck_ratio)
        self.swr_debug = bool(swr_debug)

        self._swr_stage_start_idx: Optional[int] = None
        self._swr_stage_end_idx: Optional[int] = None
        self._swr_window_size: Optional[int] = None

        # 兼容旧构建代码：记录旁路挂载层
        self._swr_block_indices: List[int] = []

        # 路由层信息
        self._swr_selected_layers: List[int] = []
        self._swr_win_sel_layers: List[int] = []

        self._swr_final_global_layer: Optional[int] = (
            None if swr_final_global_layer is None else int(swr_final_global_layer)
        )
        self._swr_effective_final_layer: Optional[int] = None
        self._swr_bypass_layers_cfg = (
            None
            if swr_bypass_layers is None
            else [int(x) for x in swr_bypass_layers]
        )
        self._swr_bypass_adapter_type = str(swr_bypass_adapter_type).strip().lower()
        if self._swr_bypass_adapter_type not in {"bottleneck", "conv_bottleneck"}:
            raise ValueError(
                "Unsupported swr_bypass_adapter_type="
                f"{swr_bypass_adapter_type!r}; expected 'bottleneck' or 'conv_bottleneck'."
            )
        self._swr_route_segments = self._parse_route_segments(swr_route_segments)

        self._swr_replace_stage2_with_single_bypass = bool(
            swr_replace_stage2_with_single_bypass
        )
        self._swr_stage2_replace_start_idx: Optional[int] = None
        self._swr_stage2_replace_end_idx: Optional[int] = None
        self._swr_stage2_single_bypass: Optional[nn.Module] = None

        self._last_stage2_hw: Optional[Tuple[int, int]] = None
        self._layout_reported = False

        self._install_swr_bypass_branches()

    @property
    def swr_block_indices(self) -> List[int]:
        return list(self._swr_block_indices)

    @property
    def swr_selected_layers(self) -> List[int]:
        return list(self._swr_selected_layers)

    @property
    def swr_win_sel_layers(self) -> List[int]:
        return list(self._swr_win_sel_layers)

    @property
    def swr_final_global_layer(self) -> Optional[int]:
        return self._swr_final_global_layer

    @property
    def swr_effective_final_layer(self) -> Optional[int]:
        return self._swr_effective_final_layer

    def get_swr_window_size(self) -> Optional[int]:
        return self._swr_window_size

    @staticmethod
    def _parse_route_segments(route_segments) -> List[Tuple[int, int]]:
        if route_segments in (None, ""):
            return []
        if isinstance(route_segments, str):
            parts = [p.strip() for p in route_segments.split(",") if p.strip()]
            segments = []
            for part in parts:
                if "-" in part:
                    st_text, ed_text = part.split("-", 1)
                elif ":" in part:
                    st_text, ed_text = part.split(":", 1)
                else:
                    raise ValueError(f"Invalid SWR route segment {part!r}")
                st, ed = int(st_text), int(ed_text)
                if ed < st:
                    raise ValueError(f"Invalid SWR route segment {part!r}")
                segments.append((st, ed))
            return segments
        segments = []
        for item in route_segments:
            if isinstance(item, str):
                segments.extend(ImageEncoderSWR._parse_route_segments(item))
                continue
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"Invalid SWR route segment {item!r}")
            st, ed = int(item[0]), int(item[1])
            if ed < st:
                raise ValueError(f"Invalid SWR route segment {item!r}")
            segments.append((st, ed))
        return segments

    def _make_bypass_adapter(self, dim: int) -> nn.Module:
        bottleneck_dim = max(1, int(dim * self.swr_bottleneck_ratio))
        if self._swr_bypass_adapter_type == "bottleneck":
            return _BottleneckAdapter(input_dim=dim, bottleneck_dim=bottleneck_dim).float()
        if self._swr_bypass_adapter_type == "conv_bottleneck":
            return _ConvBottleneckAdapter(input_dim=dim, bottleneck_dim=bottleneck_dim).float()
        raise ValueError(f"Unsupported SWR bypass adapter type {self._swr_bypass_adapter_type!r}")

    @staticmethod
    def _block_supports_common(blk: nn.Module) -> bool:
        if getattr(blk, "q_stride", None) is not None:
            return False
        if getattr(blk, "dim", None) != getattr(blk, "dim_out", None):
            return False
        required = ("norm1", "attn", "drop_path", "norm2", "mlp")
        return all(hasattr(blk, x) for x in required)

    @staticmethod
    def _block_supports_window_route(blk: nn.Module) -> bool:
        return ImageEncoderSWR._block_supports_common(blk) and int(
            getattr(blk, "window_size", 0)
        ) > 0

    def _resolve_default_final_global_layer(self, num_blocks: int) -> int:
        if self._swr_final_global_layer is not None:
            return int(self._swr_final_global_layer)
        # Base+：20；Large：43
        if num_blocks >= 44:
            return 43
        if num_blocks >= 21:
            return 20
        return num_blocks - 1

    def _install_swr_bypass_branches(self):
        trunk = self.trunk
        if not hasattr(trunk, "blocks") or not hasattr(trunk, "stage_ends"):
            return
        blocks = trunk.blocks
        stage_ends = list(getattr(trunk, "stage_ends"))
        if len(stage_ends) <= self.swr_stage_idx:
            return

        if self.swr_stage_idx > 0:
            self._swr_stage_start_idx = int(stage_ends[self.swr_stage_idx - 1]) + 1
        else:
            self._swr_stage_start_idx = 0
        self._swr_stage_end_idx = int(stage_ends[self.swr_stage_idx])

        self._swr_stage2_replace_start_idx = None
        self._swr_stage2_replace_end_idx = None
        self._swr_stage2_single_bypass = None

        num_blocks = len(blocks)
        final_global = self._resolve_default_final_global_layer(num_blocks)
        final_global = max(0, min(final_global, num_blocks - 1))
        self._swr_final_global_layer = final_global

        route_segments = []
        for st, ed in self._swr_route_segments:
            st = max(0, min(int(st), num_blocks - 1))
            ed = max(0, min(int(ed), num_blocks - 1))
            if ed >= st:
                route_segments.append((st, ed))
        self._swr_route_segments = route_segments

        # 默认只在最后一个全局注意力层挂旁路
        if self._swr_bypass_layers_cfg is None:
            candidate_layers = [ed for _, ed in route_segments] if route_segments else [final_global]
        else:
            candidate_layers = sorted(set(int(x) for x in self._swr_bypass_layers_cfg))

        bypass_layers: List[int] = []
        for idx in candidate_layers:
            if idx < 0 or idx >= num_blocks:
                continue
            blk = blocks[idx]
            if not self._block_supports_common(blk):
                continue
            if not hasattr(blk, "bypass_branch"):
                dim = int(getattr(blk, "dim_out"))
                blk.bypass_branch = self._make_bypass_adapter(dim)
            bypass_layers.append(idx)

        self._swr_block_indices = bypass_layers
        if route_segments:
            bypass_layer_set = set(bypass_layers)
            route_segments = [(st, ed) for st, ed in route_segments if ed in bypass_layer_set]
            self._swr_route_segments = route_segments
        self._swr_effective_final_layer = (
            max(bypass_layers) if len(bypass_layers) > 0 else None
        )

        selected_layers: List[int] = []
        if route_segments:
            selected_set = set()
            for st, ed in route_segments:
                selected_set.update(range(st, ed + 1))
            selected_layers = sorted(
                i
                for i in selected_set
                if (0 <= i < num_blocks and self._block_supports_common(blocks[i]))
            )
        else:
            # Base+：[6, 20]；Large：[9, 43]
            sel_start = (
                None
                if self._swr_stage_start_idx is None
                else int(self._swr_stage_start_idx) + 1
            )
            sel_end = self._swr_effective_final_layer
            if sel_start is not None and sel_end is not None and sel_end >= sel_start:
                selected_layers = list(range(sel_start, sel_end + 1))
            selected_layers = [
                i
                for i in selected_layers
                if (0 <= i < num_blocks and self._block_supports_common(blocks[i]))
            ]
        self._swr_selected_layers = selected_layers

        win_sel_layers: List[int] = []
        if route_segments:
            for st, ed in route_segments:
                for i in range(st, ed + 1):
                    if 0 <= i < num_blocks and self._block_supports_window_route(blocks[i]):
                        win_sel_layers.append(i)
                        break
            win_sel_layers = sorted(set(win_sel_layers))
        elif len(selected_layers) > 0:
            # 在路由区间第一层拆分窗口
            first = selected_layers[0]
            if self._block_supports_window_route(blocks[first]):
                win_sel_layers = [first]
            else:
                for i in selected_layers:
                    if self._block_supports_window_route(blocks[i]):
                        win_sel_layers = [i]
                        break
        self._swr_win_sel_layers = win_sel_layers

        self._swr_window_size = None
        if len(self._swr_win_sel_layers) > 0:
            self._swr_window_size = int(
                getattr(blocks[self._swr_win_sel_layers[0]], "window_size", 0)
            )
        elif len(self._swr_selected_layers) > 0:
            for i in self._swr_selected_layers:
                ws = int(getattr(blocks[i], "window_size", 0))
                if ws > 0:
                    self._swr_window_size = ws
                    break

        # 实验分支：单次旁路替换 stage 2
        if self._swr_replace_stage2_with_single_bypass:
            st = self._swr_stage_start_idx
            ed = self._swr_stage_end_idx
            if st is not None and ed is not None and st + 1 <= ed:
                rep_start = st + 1
                rep_end = ed
                blk0 = blocks[rep_start]
                if self._block_supports_common(blk0):
                    dim = int(getattr(blk0, "dim_out"))
                    self._swr_stage2_single_bypass = self._make_bypass_adapter(dim)
                    self._swr_stage2_replace_start_idx = rep_start
                    self._swr_stage2_replace_end_idx = rep_end
                    if self._swr_window_size is None:
                        ws = int(getattr(blk0, "window_size", 0))
                        self._swr_window_size = ws if ws > 0 else None

        if self.swr_debug and not self._layout_reported:
            skip_layers = None
            if len(self._swr_win_sel_layers) > 0 and self._swr_effective_final_layer is not None:
                skip_layers = int(self._swr_effective_final_layer) - int(
                    self._swr_win_sel_layers[0]
                )
            print(
                f"[SWR][ImageEncoder] stage2_start={self._swr_stage_start_idx}, "
                f"stage2_end={self._swr_stage_end_idx}, "
                f"selected_layers={self._swr_selected_layers}, "
                f"win_sel_layers={self._swr_win_sel_layers}, "
                f"skip_layers={skip_layers}, "
                f"final_global_layer={self._swr_final_global_layer}, "
                f"effective_final_layer={self._swr_effective_final_layer}, "
                f"bypass_layers={self._swr_block_indices}, "
                f"route_segments={self._swr_route_segments}, "
                f"replace_stage2_single={self._swr_replace_stage2_with_single_bypass}, "
                f"replace_range=({self._swr_stage2_replace_start_idx},{self._swr_stage2_replace_end_idx}), "
                f"window_size={self._swr_window_size}, "
                f"adapter_type={self._swr_bypass_adapter_type}"
            )
            self._layout_reported = True

    def get_stage2_feature_hw(self, img_batch_or_hw) -> Optional[Tuple[int, int]]:
        if torch.is_tensor(img_batch_or_hw):
            h, w = int(img_batch_or_hw.shape[-2]), int(img_batch_or_hw.shape[-1])
        else:
            h, w = int(img_batch_or_hw[0]), int(img_batch_or_hw[1])
        est = self._estimate_stage_hw_from_input((h, w), self.swr_stage_idx)
        if est is not None:
            return est
        return self._last_stage2_hw

    def _estimate_stage_hw_from_input(
        self, input_hw: Tuple[int, int], stage_idx: int
    ) -> Optional[Tuple[int, int]]:
        trunk = self.trunk
        if not hasattr(trunk, "patch_embed") or not hasattr(trunk.patch_embed, "proj"):
            return None
        proj = trunk.patch_embed.proj
        need = ("kernel_size", "stride", "padding", "dilation")
        if not all(hasattr(proj, x) for x in need):
            return None

        h, w = input_hw
        kh, kw = proj.kernel_size
        sh, sw = proj.stride
        ph, pw = proj.padding
        dh, dw = proj.dilation
        h = _conv2d_out_dim(h, kh, sh, ph, dh)
        w = _conv2d_out_dim(w, kw, sw, pw, dw)

        if not hasattr(trunk, "stage_ends") or not hasattr(trunk, "q_pool_blocks"):
            return (h, w)
        stage_ends = list(getattr(trunk, "stage_ends"))
        if len(stage_ends) <= stage_idx:
            return (h, w)

        stage_end = int(stage_ends[stage_idx])
        q_pool_blocks = set(int(x) for x in getattr(trunk, "q_pool_blocks", []))
        q_stride = getattr(trunk, "q_stride", (2, 2))
        qh, qw = int(q_stride[0]), int(q_stride[1])
        for blk_idx in sorted(q_pool_blocks):
            if blk_idx <= stage_end:
                h = h // qh
                w = w // qw
        return (h, w)

    def _sanitize_sel_ids(
        self, sel_win_ids, num_windows_per_image: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        if sel_win_ids is None:
            return None
        if not torch.is_tensor(sel_win_ids):
            sel_win_ids = torch.as_tensor(sel_win_ids, device=device, dtype=torch.long)
        sel_win_ids = sel_win_ids.to(device=device, dtype=torch.long).reshape(-1)
        if sel_win_ids.numel() == 0:
            return torch.empty(0, device=device, dtype=torch.long)
        keep = (sel_win_ids >= 0) & (sel_win_ids < num_windows_per_image)
        sel_win_ids = torch.unique(sel_win_ids[keep], sorted=True)
        return sel_win_ids

    def _expand_sel_ids(
        self,
        sel_win_ids: Optional[torch.Tensor],
        num_windows_per_image: int,
        batch_size: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if sel_win_ids is None:
            return None
        if sel_win_ids.numel() == 0:
            return sel_win_ids
        if batch_size == 1:
            return sel_win_ids
        offsets = (
            torch.arange(batch_size, device=device, dtype=torch.long)
            * num_windows_per_image
        )[:, None]
        return (sel_win_ids[None, :] + offsets).reshape(-1)

    def _forward_block_windows_full(
        self, blk: nn.Module, windows: torch.Tensor
    ) -> torch.Tensor:
        if windows.numel() == 0:
            return windows
        shortcut = windows
        x = blk.norm1(windows)
        x = blk.attn(x)
        x = shortcut + blk.drop_path(x)
        x = x + blk.drop_path(blk.mlp(blk.norm2(x)))
        return x

    def _forward_block_global_selected(
        self, blk: nn.Module, selected_windows: torch.Tensor
    ) -> torch.Tensor:
        # 展平选中窗口，使全局注意力可以跨窗口计算
        if selected_windows.numel() == 0:
            return selected_windows

        n_win, h_win, w_win, c = selected_windows.shape
        x = selected_windows.reshape(1, n_win * h_win * w_win, 1, c)
        shortcut = x
        x = blk.norm1(x)
        x = blk.attn(x)
        x = shortcut + blk.drop_path(x)
        x = x + blk.drop_path(blk.mlp(blk.norm2(x)))
        return x.reshape(n_win, h_win, w_win, c)

    def _init_route_context(
        self,
        x: torch.Tensor,
        blk: nn.Module,
        sel_win_ids,
        window_size: Optional[int] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
        ws = int(window_size if window_size is not None else getattr(blk, "window_size", 0))
        if ws <= 0:
            return None
        batch_size = x.shape[0]
        windows, pad_hw, orig_hw = window_partition(x, ws)
        hp, wp = pad_hw
        num_windows_per_image = (hp // ws) * (wp // ws)
        total_windows = windows.shape[0]

        sel = self._sanitize_sel_ids(sel_win_ids, num_windows_per_image, windows.device)
        if sel is None or sel.numel() == 0:
            return None
        keep_ids = self._expand_sel_ids(
            sel, num_windows_per_image, batch_size, windows.device
        )
        if keep_ids is None or keep_ids.numel() == 0:
            return None
        if keep_ids.numel() >= total_windows:
            return None

        # 拆分完整编码窗口和旁路窗口
        keep_ids = torch.unique(keep_ids, sorted=True)
        keep_mask = torch.zeros(total_windows, device=windows.device, dtype=torch.bool)
        keep_mask[keep_ids] = True
        bypass_ids = torch.nonzero(~keep_mask, as_tuple=False).reshape(-1)
        if bypass_ids.numel() == 0:
            return None

        return {
            "ws": torch.tensor(ws, device=windows.device, dtype=torch.long),
            "pad_h": torch.tensor(int(pad_hw[0]), device=windows.device, dtype=torch.long),
            "pad_w": torch.tensor(int(pad_hw[1]), device=windows.device, dtype=torch.long),
            "orig_h": torch.tensor(int(orig_hw[0]), device=windows.device, dtype=torch.long),
            "orig_w": torch.tensor(int(orig_hw[1]), device=windows.device, dtype=torch.long),
            "batch_size": torch.tensor(batch_size, device=windows.device, dtype=torch.long),
            "total_windows": torch.tensor(total_windows, device=windows.device, dtype=torch.long),
            "keep_ids": keep_ids,
            "bypass_ids": bypass_ids,
            "x_sel": windows.index_select(0, keep_ids),
            "x_bg": windows.index_select(0, bypass_ids),
        }

    def _merge_route_windows(
        self, route_ctx: Dict[str, torch.Tensor], bypass_blk: Optional[nn.Module]
    ) -> torch.Tensor:
        x_sel = route_ctx["x_sel"]
        x_bg = route_ctx["x_bg"]
        # 背景窗口只经过轻量旁路
        if bypass_blk is not None and hasattr(bypass_blk, "bypass_branch"):
            x_bg = bypass_blk.bypass_branch(x_bg.float())
        if x_bg.dtype != x_sel.dtype:
            x_bg = x_bg.to(dtype=x_sel.dtype)

        total_windows = int(route_ctx["total_windows"].item())
        out_windows = torch.empty(
            (total_windows, x_sel.shape[1], x_sel.shape[2], x_sel.shape[3]),
            device=x_sel.device,
            dtype=x_sel.dtype,
        )
        # 按原窗口下标回填
        out_windows.index_copy_(0, route_ctx["keep_ids"], x_sel)
        out_windows.index_copy_(0, route_ctx["bypass_ids"], x_bg)

        ws = int(route_ctx["ws"].item())
        pad_hw = (int(route_ctx["pad_h"].item()), int(route_ctx["pad_w"].item()))
        orig_hw = (int(route_ctx["orig_h"].item()), int(route_ctx["orig_w"].item()))
        batch_size = int(route_ctx["batch_size"].item())
        return window_unpartition(out_windows, ws, pad_hw, orig_hw, B=batch_size)

    def _forward_stage2_single_bypass(self, x: torch.Tensor) -> torch.Tensor:
        if self._swr_stage2_single_bypass is None:
            return x
        ws = int(self._swr_window_size or 0)
        if ws <= 0:
            return self._swr_stage2_single_bypass(x.float()).to(dtype=x.dtype)
        batch_size = x.shape[0]
        windows, pad_hw, orig_hw = window_partition(x, ws)
        out = self._swr_stage2_single_bypass(windows.float())
        if out.dtype != windows.dtype:
            out = out.to(dtype=windows.dtype)
        return window_unpartition(out, ws, pad_hw, orig_hw, B=batch_size)

    def _forward_hiera_with_swr(self, sample: torch.Tensor, sel_win_ids) -> List[torch.Tensor]:
        trunk = self.trunk
        x = trunk.patch_embed(sample)
        x = x + trunk._get_pos_embed(x.shape[1:3])

        outputs = []
        stage_ends = list(getattr(trunk, "stage_ends"))
        stage2_end = self._swr_stage_end_idx
        self._last_stage2_hw = None

        route_enabled = sel_win_ids is not None
        if torch.is_tensor(sel_win_ids):
            route_enabled = route_enabled and sel_win_ids.numel() > 0
        elif isinstance(sel_win_ids, (list, tuple)):
            route_enabled = route_enabled and len(sel_win_ids) > 0

        route_segments = list(self._swr_route_segments)
        route_start_to_end = {int(st): int(ed) for st, ed in route_segments}
        selected_layers = self._swr_selected_layers
        selected_set = set(selected_layers)
        win_sel_set = set(self._swr_win_sel_layers)
        last_selected = selected_layers[-1] if len(selected_layers) > 0 else None

        route_ctx: Optional[Dict[str, torch.Tensor]] = None
        active_route_end: Optional[int] = None

        # 在路由区间内只推进选中窗口
        i = 0
        num_blocks = len(trunk.blocks)
        while i < num_blocks:
            i_eval = i
            blk = trunk.blocks[i]

            do_stage2_replace = (
                route_enabled
                and self._swr_replace_stage2_with_single_bypass
                and self._swr_stage2_single_bypass is not None
                and self._swr_stage2_replace_start_idx is not None
                and self._swr_stage2_replace_end_idx is not None
                and i == self._swr_stage2_replace_start_idx
            )
            if do_stage2_replace:
                x = self._forward_stage2_single_bypass(x)
                i_eval = int(self._swr_stage2_replace_end_idx)
                i = i_eval + 1
            else:
                if route_enabled and route_segments:
                    if route_ctx is None:
                        if i in route_start_to_end and self._block_supports_common(blk):
                            active_route_end = route_start_to_end[i]
                            if self._block_supports_window_route(blk):
                                route_ctx = self._init_route_context(x, blk, sel_win_ids)
                            else:
                                route_ctx = self._init_route_context(
                                    x, blk, sel_win_ids, window_size=self._swr_window_size
                                )
                            if route_ctx is None:
                                active_route_end = None
                                x = blk(x)
                            elif self._block_supports_window_route(blk):
                                route_ctx["x_sel"] = self._forward_block_windows_full(
                                    blk, route_ctx["x_sel"]
                                )
                            else:
                                route_ctx["x_sel"] = self._forward_block_global_selected(
                                    blk, route_ctx["x_sel"]
                                )
                        else:
                            x = blk(x)
                    else:
                        if active_route_end is not None and i == active_route_end:
                            if self._block_supports_window_route(blk):
                                route_ctx["x_sel"] = self._forward_block_windows_full(
                                    blk, route_ctx["x_sel"]
                                )
                                x = self._merge_route_windows(route_ctx, bypass_blk=blk)
                            else:
                                x_full = self._merge_route_windows(route_ctx, bypass_blk=blk)
                                x = blk(x_full)
                            route_ctx = None
                            active_route_end = None
                        elif self._block_supports_window_route(blk):
                            route_ctx["x_sel"] = self._forward_block_windows_full(
                                blk, route_ctx["x_sel"]
                            )
                        else:
                            route_ctx["x_sel"] = self._forward_block_global_selected(
                                blk, route_ctx["x_sel"]
                            )

                    if route_ctx is not None and active_route_end is not None and i == active_route_end:
                        x = self._merge_route_windows(route_ctx, bypass_blk=blk)
                        route_ctx = None
                        active_route_end = None
                elif route_enabled and len(selected_layers) > 0 and i in selected_set:
                    if route_ctx is None:
                        if i in win_sel_set and self._block_supports_window_route(blk):
                            route_ctx = self._init_route_context(x, blk, sel_win_ids)
                            if route_ctx is None:
                                x = blk(x)
                            else:
                                route_ctx["x_sel"] = self._forward_block_windows_full(
                                    blk, route_ctx["x_sel"]
                                )
                                if i == last_selected:
                                    x = self._merge_route_windows(route_ctx, bypass_blk=blk)
                                    route_ctx = None
                        else:
                            x = blk(x)
                    else:
                        if i == last_selected:
                            if self._block_supports_window_route(blk):
                                route_ctx["x_sel"] = self._forward_block_windows_full(
                                    blk, route_ctx["x_sel"]
                                )
                                x = self._merge_route_windows(route_ctx, bypass_blk=blk)
                            else:
                                x_full = self._merge_route_windows(route_ctx, bypass_blk=blk)
                                x = blk(x_full)
                            route_ctx = None
                        else:
                            if self._block_supports_window_route(blk):
                                route_ctx["x_sel"] = self._forward_block_windows_full(
                                    blk, route_ctx["x_sel"]
                                )
                            else:
                                route_ctx["x_sel"] = self._forward_block_global_selected(
                                    blk, route_ctx["x_sel"]
                                )
                else:
                    if route_ctx is None:
                        x = blk(x)
                    else:
                        x = self._merge_route_windows(route_ctx, bypass_blk=None)
                        route_ctx = None
                        active_route_end = None
                        x = blk(x)
                i += 1

            if stage2_end is not None and i_eval == stage2_end:
                self._last_stage2_hw = (int(x.shape[1]), int(x.shape[2]))

            if (i_eval == stage_ends[-1]) or (
                i_eval in stage_ends and getattr(trunk, "return_interm_layers", False)
            ):
                outputs.append(x.permute(0, 3, 1, 2))

        return outputs

    def bypass_train_forward(
        self, img_batch: torch.Tensor, sel_win_ids=None, force_fp32: bool = True
    ):
        """TARR 图像编码；未提供窗口时走原始编码器。"""
        can_use_swr = (
            self._swr_stage_end_idx is not None
            and len(self._swr_selected_layers) > 0
            and len(self._swr_block_indices) > 0
            and self._swr_window_size is not None
            and int(self._swr_window_size) > 0
            and hasattr(self.trunk, "patch_embed")
            and hasattr(self.trunk, "_get_pos_embed")
            and hasattr(self.trunk, "blocks")
        )

        route_enabled = sel_win_ids is not None
        if torch.is_tensor(sel_win_ids):
            route_enabled = route_enabled and sel_win_ids.numel() > 0
        elif isinstance(sel_win_ids, (list, tuple)):
            route_enabled = route_enabled and len(sel_win_ids) > 0

        if force_fp32 and torch.cuda.is_available():
            try:
                amp_ctx = torch.amp.autocast(device_type="cuda", enabled=False)
            except Exception:
                amp_ctx = torch.cuda.amp.autocast(enabled=False)
        else:
            amp_ctx = contextlib.nullcontext()

        with amp_ctx:
            if force_fp32:
                img_batch = img_batch.float()

            if can_use_swr and route_enabled:
                trunk_feats = self._forward_hiera_with_swr(img_batch, sel_win_ids)
                features, pos = self.neck(trunk_feats)
                if self.scalp > 0:
                    features, pos = features[: -self.scalp], pos[: -self.scalp]
                src = features[-1]
                return {
                    "vision_features": src,
                    "vision_pos_enc": pos,
                    "backbone_fpn": features,
                }

            # 原始编码路径
            out = self.forward(img_batch)
            if self._last_stage2_hw is None:
                self._last_stage2_hw = self.get_stage2_feature_hw(img_batch)
            return out
