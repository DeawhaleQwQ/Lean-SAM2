import math
import json
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F

from sam2.modeling.swr.window_ops import (
    _pool_to_window_sums,
    mask_to_window_ids,
    saliency_to_pf_window_ids,
)
from sam2.modeling.swr.window_selector import SWRWindowSelector
from sam2.sam2_video_predictor_topk_insurance import SAM2VideoPredictor


class SAM2VideoPredictorWithSWR(SAM2VideoPredictor):
    """TARR 推理封装：生成选窗信号并调用旁路图像编码器。"""

    def __init__(
        self,
        swr_wb_theta: float = 0.6,
        swr_tau: Optional[float] = None,  # 兼容历史配置中的旧参数名
        swr_theta_occ: float = 0.0,
        swr_theta_obj: float = 5.0,
        swr_dilation: int = 0,
        swr_dilate_mask: bool = False,
        swr_dilate_kernel_size: int = 5,
        swr_use_saliency: bool = True,
        swr_saliency_every: int = 1,
        swr_full_fallback_enable: bool = False,
        swr_full_fallback_every: int = 0,
        swr_full_fallback_on_low_conf: bool = False,
        swr_full_fallback_area_change_thr: float = 0.0,
        swr_full_fallback_exact_encoder: bool = False,
        swr_log_every: int = 0,
        swr_debug: bool = False,
        swr_force_fp32: bool = True,
        swr_window_dump_jsonl: Optional[str] = None,
        swr_anchor_rescue_enable: bool = False,
        swr_anchor_rescue_wb_theta: float = 0.5,
        swr_anchor_rescue_max_win: int = 0,
        swr_anchor_rescue_only_when_risky: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if swr_tau is not None:
            swr_wb_theta = float(swr_tau)

        self.swr_debug = bool(swr_debug)
        self.swr_log_every = int(max(0, swr_log_every))
        self.swr_use_saliency = bool(swr_use_saliency)
        self.swr_saliency_every = int(max(1, swr_saliency_every))
        self.swr_force_fp32 = bool(swr_force_fp32)
        self.swr_dilate_mask = bool(swr_dilate_mask)
        self.swr_dilate_kernel_size = int(max(1, swr_dilate_kernel_size))
        self.swr_full_fallback_enable = bool(swr_full_fallback_enable)
        self.swr_full_fallback_every = int(max(0, swr_full_fallback_every))
        self.swr_full_fallback_on_low_conf = bool(swr_full_fallback_on_low_conf)
        self.swr_full_fallback_area_change_thr = float(
            max(0.0, swr_full_fallback_area_change_thr)
        )
        self.swr_full_fallback_exact_encoder = bool(swr_full_fallback_exact_encoder)
        self.WB_theta = float(swr_wb_theta)
        self.swr_window_dump_jsonl = (
            str(swr_window_dump_jsonl) if swr_window_dump_jsonl else None
        )
        # TARR anchor 窗口补充
        self.swr_anchor_rescue_enable = bool(swr_anchor_rescue_enable)
        self.swr_anchor_rescue_wb_theta = float(swr_anchor_rescue_wb_theta)
        self.swr_anchor_rescue_max_win = int(max(0, swr_anchor_rescue_max_win))
        self.swr_anchor_rescue_only_when_risky = bool(swr_anchor_rescue_only_when_risky)
        # t-1 帧相似度，供 t 帧选窗
        self._swr_anchor_affinity_pending: List = []
        self._swr_current_context = {}

        ws = None
        if hasattr(self.image_encoder, "get_swr_window_size"):
            ws = self.image_encoder.get_swr_window_size()
        if ws is None:
            ws = self._infer_swr_window_size_from_encoder()

        self.swr_selector = SWRWindowSelector(
            window_size=int(ws),
            wb_theta=self.WB_theta,
            theta_occ=float(swr_theta_occ),
            theta_obj=float(swr_theta_obj),
            dilation=int(swr_dilation),
            use_saliency=self.swr_use_saliency,
            device=self.device,
        )

        self.mem_info = {
            "sel_win_id": None,
            "mask_region": [],
            "pt_sen_region": [],
            "obj_scores": [],
        }

        self._swr_attn_maps: List[torch.Tensor] = []
        self._swr_attn_capture_enabled = False
        self._swr_capture_this_frame = False
        self._swr_attn_hook_handles = []
        self._swr_hook_warned = False
        self._swr_image_call_idx = 0
        self._swr_setup_reported = False
        self._swr_prev_mask_area_ratio: Optional[float] = None

        self._register_swr_attn_hooks()

    @staticmethod
    def _swr_to_builtin(value):
        if value is None:
            return None
        if torch.is_tensor(value):
            t = value.detach().cpu()
            if t.numel() == 0:
                return []
            if t.numel() == 1:
                item = t.reshape(-1)[0].item()
                return int(item) if isinstance(item, int) or float(item).is_integer() else float(item)
            out = t.reshape(-1).tolist()
            return [int(x) if isinstance(x, int) or float(x).is_integer() else float(x) for x in out]
        if isinstance(value, (list, tuple)):
            return [SAM2VideoPredictorWithSWR._swr_to_builtin(x) for x in value]
        if isinstance(value, dict):
            return {
                str(k): SAM2VideoPredictorWithSWR._swr_to_builtin(v)
                for k, v in value.items()
            }
        return value

    def _dump_swr_window_selection(self, frame_idx: int, sel_win_id):
        if not self.swr_window_dump_jsonl:
            return
        st = getattr(self.swr_selector, "last_stats", {}) or {}
        context = dict(getattr(self, "_swr_current_context", {}) or {})
        record = {
            "phase": "swr_window_selected",
            "video_name": context.get("video_name"),
            "frame_idx": context.get("frame_idx", frame_idx),
            "image_call_idx": frame_idx,
            "obj_idx": context.get("obj_idx"),
            "object_id": context.get("object_id"),
            "is_init_cond_frame": context.get("is_init_cond_frame"),
            "mask_empty": bool(st.get("mask_empty", False)),
            "low_conf": bool(st.get("low_conf", False)),
            "use_saliency_now": bool(st.get("use_saliency_now", False)),
            "pf_fallback_reason": st.get("pf_fallback_reason"),
            "obj_scores": self._swr_to_builtin(st.get("obj_scores")),
            "mask_win_id": self._swr_to_builtin(st.get("mask_win_id")),
            "PF_win_id": self._swr_to_builtin(st.get("PF_win_id")),
            "W_anchor_id": self._swr_to_builtin(st.get("W_anchor_id")),
            "anchor_source_frame_indices": self._swr_to_builtin(
                st.get("anchor_source_frame_indices")
            ),
            "pf_window_scores": self._swr_to_builtin(st.get("pf_window_scores")),
            "sel_win_id": self._swr_to_builtin(sel_win_id),
            "num_selected": int(st.get("num_selected", 0) or 0),
            "num_pred": int(st.get("num_pred", 0) or 0),
            "num_salient": int(st.get("num_salient", 0) or 0),
            "num_anchor": int(st.get("num_anchor", 0) or 0),
            "total_windows": int(st.get("total_windows", 0) or 0),
            "feat_hw_stage2": self._swr_to_builtin(st.get("feat_hw_stage2")),
            "window_size": int(st.get("window_size", self.swr_selector.window_size)),
            "WB_theta": float(st.get("WB_theta", self.WB_theta)),
            "dilate_mask": bool(self.swr_dilate_mask),
            "dilate_kernel_size": int(self.swr_dilate_kernel_size),
            "tarr_delay": bool(self.tarr_delay),
            "force_full_encoder": bool(st.get("force_full_encoder", False)),
            "full_fallback_reason": st.get("full_fallback_reason"),
            "mask_area_ratio": st.get("mask_area_ratio"),
            "mask_area_rel_change": st.get("mask_area_rel_change"),
        }
        path = Path(self.swr_window_dump_jsonl)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _cache_tarr_affinity_from_new_memory(
        self,
        current_out,
        output_dict,
        frame_idx,
        obj_idx,
        is_init_cond_frame,
        run_mem_encoder,
        reverse,
    ):
        """写入 m_t 后计算 alpha_t，TARR 和 TAMP 共用。"""
        if (
            not self.swr_anchor_rescue_enable
            or bool(is_init_cond_frame)
            or not bool(run_mem_encoder)
            or not isinstance(current_out, dict)
            or not isinstance(output_dict, dict)
        ):
            return
        anchor_mgr = output_dict.get("anchor_mgr", None)
        if not isinstance(anchor_mgr, dict):
            return
        if not anchor_mgr.get("enabled", False) or not anchor_mgr.get("initialized", False):
            return
        anchor_tokens = anchor_mgr.get("anchor_tokens", None)
        memory = current_out.get("maskmem_features", None)
        if (
            not torch.is_tensor(anchor_tokens)
            or anchor_tokens.numel() == 0
            or not torch.is_tensor(memory)
            or memory.dim() != 4
            or memory.shape[0] != 1
        ):
            return

        hm, wm = int(memory.shape[-2]), int(memory.shape[-1])
        # 使用实际存储的 memory 表示
        memory_runtime = memory.to(anchor_tokens.device, non_blocking=True)
        memory_seq = memory_runtime.flatten(2).permute(2, 0, 1)
        affinity = self._compute_anchor_similarity_maxcos(memory_seq, anchor_tokens)
        if affinity is None:
            return
        affinity = affinity.detach().to(dtype=torch.float32).reshape(-1)
        if affinity.numel() != hm * wm:
            return

        # 缓存到 m_t，下一帧 TAMP 消费后删除
        if affinity.device == memory.device:
            current_out["anchor_similarity_cache"] = affinity
        else:
            current_out["anchor_similarity_cache"] = affinity.to(memory.device)

        if not self.tarr_delay:
            # 默认时序：alpha_t 直接供下一帧 TARR 使用。
            self._swr_anchor_affinity_pending.append(
                {
                    "affinity": affinity,
                    "hw": (hm, wm),
                    "source_frame_idx": int(frame_idx),
                    "obj_idx": None if obj_idx is None else int(obj_idx),
                    "reverse": bool(reverse),
                }
            )

    def _run_single_frame_inference(
        self,
        inference_state,
        obj_idx,
        output_dict,
        frame_idx,
        batch_size,
        is_init_cond_frame,
        point_inputs,
        mask_inputs,
        reverse,
        run_mem_encoder,
        prev_sam_mask_logits=None,
    ):
        obj_id = None
        try:
            obj_id = inference_state.get("obj_idx_to_id", {}).get(obj_idx)
        except Exception:
            obj_id = None
        self._swr_current_context = {
            "video_name": inference_state.get("video_name"),
            "frame_idx": int(frame_idx),
            "obj_idx": int(obj_idx) if obj_idx is not None else None,
            "object_id": int(obj_id) if obj_id is not None else None,
            "is_init_cond_frame": bool(is_init_cond_frame),
            "reverse": bool(reverse),
        }
        try:
            current_out, pred_masks = super()._run_single_frame_inference(
                inference_state=inference_state,
                obj_idx=obj_idx,
                output_dict=output_dict,
                frame_idx=frame_idx,
                batch_size=batch_size,
                is_init_cond_frame=is_init_cond_frame,
                point_inputs=point_inputs,
                mask_inputs=mask_inputs,
                reverse=reverse,
                run_mem_encoder=run_mem_encoder,
                prev_sam_mask_logits=prev_sam_mask_logits,
            )
            if not self.tarr_delay:
                # 默认路径在 m_t 写入时提前计算一次相似度，TAMP 和下一帧
                # TARR 共用这份结果。Delay 路径保留旧时序：等该 memory
                # 下一次进入 MA 时再计算，并在更后一帧交给 TARR。
                self._cache_tarr_affinity_from_new_memory(
                    current_out=current_out,
                    output_dict=output_dict,
                    frame_idx=frame_idx,
                    obj_idx=obj_idx,
                    is_init_cond_frame=is_init_cond_frame,
                    run_mem_encoder=run_mem_encoder,
                    reverse=reverse,
                )
            return current_out, pred_masks
        finally:
            self._swr_current_context = {}

    def _infer_swr_window_size_from_encoder(self) -> int:
        trunk = getattr(self.image_encoder, "trunk", None)
        if trunk is not None and hasattr(trunk, "blocks") and hasattr(trunk, "stage_ends"):
            stage_ends = list(getattr(trunk, "stage_ends"))
            if len(stage_ends) > 2:
                stage2_end = int(stage_ends[2])
                for i, blk in enumerate(trunk.blocks):
                    if i <= stage2_end:
                        continue
                    ws = int(getattr(blk, "window_size", 0))
                    if ws > 0:
                        return ws
        raise RuntimeError("Unable to infer SWR window size from image encoder")

    def _reset_swr_runtime(self):
        self.mem_info["sel_win_id"] = None
        self.mem_info["mask_region"] = []
        self.mem_info["pt_sen_region"] = []
        self.mem_info["obj_scores"] = []
        self._swr_attn_maps = []
        self._swr_attn_capture_enabled = False
        self._swr_capture_this_frame = False
        self._swr_image_call_idx = 0
        self._swr_prev_mask_area_ratio = None
        self._swr_anchor_affinity_pending = []
        self._swr_last_anchor_source_frames = []

    @torch.inference_mode()
    def init_state(self, *args, **kwargs):
        self._reset_swr_runtime()
        return super().init_state(*args, **kwargs)

    @torch.inference_mode()
    def reset_state(self, *args, **kwargs):
        out = super().reset_state(*args, **kwargs)
        self._reset_swr_runtime()
        return out

    @torch.inference_mode()
    def propagate_in_video_wj(self, *args, **kwargs):
        # 保留 official_aligned 的 wj 接口
        return self.propagate_in_video(*args, **kwargs)

    def _register_swr_attn_hooks(self):
        modules = []
        try:
            twt = self.sam_mask_decoder.transformer
            layers = list(getattr(twt, "layers", []))

            # 捕获两层 cross-attention 和最后一层 attention
            for i in range(min(2, len(layers))):
                mod = getattr(layers[i], "cross_attn_token_to_image", None)
                if mod is not None:
                    modules.append(mod)
            final_mod = getattr(twt, "final_attn_token_to_image", None)
            if final_mod is not None:
                modules.append(final_mod)
        except Exception:
            modules = []

        for module in modules:
            handle = module.register_forward_hook(self._swr_cross_attn_hook)
            self._swr_attn_hook_handles.append(handle)

    @staticmethod
    def _square_side(n: int) -> int:
        side = int(round(math.sqrt(float(n))))
        return side if side * side == int(n) else -1

    def _extract_attn_weight_map(self, output) -> Optional[torch.Tensor]:
        if not isinstance(output, (list, tuple)) or len(output) < 2:
            return None
        attn_pack = output[1]
        if not isinstance(attn_pack, (list, tuple)) or len(attn_pack) < 3:
            return None
        attn = attn_pack[2]
        if not torch.is_tensor(attn):
            return None

        t = attn.detach().float()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        if t.ndim != 4:
            return None

        # 聚合 mask decoder 的 cross-attention
        if t.shape[0] == 1:
            t = t.squeeze(0)  # [heads, Nq, Nk]
        else:
            t = t.mean(dim=0)  # [heads, Nq, Nk]
        if t.ndim != 3:
            return None
        t = t.mean(dim=(0, 1))  # 汇总后每个 key token 对应一个分数：[Nk]
        side = self._square_side(t.numel())
        if side <= 0:
            return None
        return t.reshape(1, side, side)

    def _swr_cross_attn_hook(self, module, inputs, output):
        if not self._swr_attn_capture_enabled:
            return
        try:
            sal = self._extract_attn_weight_map(output)
            if sal is not None:
                self._swr_attn_maps.append(sal)
            elif self.swr_debug and not self._swr_hook_warned:
                print("[SWR] SWR attn hook missing attn tuple; saliency disabled for this frame.")
                self._swr_hook_warned = True
        except Exception:
            if self.swr_debug and not self._swr_hook_warned:
                print("[SWR] hook parse failed once; fallback to mask-only selection.")
                self._swr_hook_warned = True

    def _aggregate_swr_attn_maps(self) -> Optional[torch.Tensor]:
        if len(self._swr_attn_maps) == 0:
            return None
        base = self._swr_attn_maps[0]
        same = [m for m in self._swr_attn_maps if tuple(m.shape) == tuple(base.shape)]
        if not same:
            return None
        return torch.stack(same, dim=0).mean(dim=0).detach()

    def _maybe_dilate_swr_mask(self, mask: torch.Tensor) -> torch.Tensor:
        if not self.swr_dilate_mask or not torch.is_tensor(mask):
            return mask.detach()

        kernel = int(max(1, self.swr_dilate_kernel_size))
        if kernel <= 1 or mask.ndim < 2:
            return mask.detach()
        if kernel % 2 == 0:
            kernel += 1

        original_shape = tuple(mask.shape)
        if mask.ndim == 2:
            work = mask[None, None]
        elif mask.ndim == 3:
            work = mask[:, None]
        elif mask.ndim == 4:
            b, m, h, w = mask.shape
            work = mask.reshape(b * m, 1, h, w)
        else:
            return mask.detach()

        # 二值掩码膨胀
        dilated = F.max_pool2d(
            (work.detach() > 0).float(),
            kernel_size=kernel,
            stride=1,
            padding=kernel // 2,
        ) > 0
        return dilated.reshape(original_shape)

    def _cache_swr_from_sam_outputs(self, sam_outputs):
        if not isinstance(sam_outputs, (tuple, list)) or len(sam_outputs) < 7:
            return
        low_res_multimasks = sam_outputs[0]
        object_score_logits = sam_outputs[6]

        if torch.is_tensor(low_res_multimasks):
            self.mem_info["mask_region"].append(
                self._maybe_dilate_swr_mask(low_res_multimasks)
            )
        if torch.is_tensor(object_score_logits):
            self.mem_info["obj_scores"].append(object_score_logits.detach())
        elif object_score_logits is not None:
            self.mem_info["obj_scores"].append(object_score_logits)

        agg = self._aggregate_swr_attn_maps()
        if agg is not None:
            self.mem_info["pt_sen_region"].append(agg)

    def _forward_sam_heads(self, *args, **kwargs):
        self._swr_attn_maps = []
        self._swr_attn_capture_enabled = bool(
            self.swr_use_saliency and self._swr_capture_this_frame
        )
        try:
            sam_outputs = super()._forward_sam_heads(*args, **kwargs)
        finally:
            self._swr_attn_capture_enabled = False
        self._cache_swr_from_sam_outputs(sam_outputs)
        return sam_outputs

    def _get_stage2_feat_hw(self, img_batch: torch.Tensor):
        if hasattr(self.image_encoder, "get_stage2_feature_hw"):
            hw = self.image_encoder.get_stage2_feature_hw(img_batch)
            if hw is not None:
                return hw
        return (self.sam_image_embedding_size, self.sam_image_embedding_size)

    def _swr_total_windows(self, feat_hw_stage2):
        h2, w2 = int(feat_hw_stage2[0]), int(feat_hw_stage2[1])
        ws = int(self.swr_selector.window_size)
        gh = (h2 + ws - 1) // ws
        gw = (w2 + ws - 1) // ws
        return gh * gw

    def _coerce_obj_scores_tensor(self, obj_scores, device: torch.device) -> torch.Tensor:
        vals = []
        if obj_scores is None:
            return torch.empty(0, dtype=torch.float32, device=device)
        if torch.is_tensor(obj_scores):
            obj_scores = [obj_scores]
        for item in obj_scores:
            if item is None:
                continue
            if torch.is_tensor(item):
                if item.numel() == 0:
                    continue
                vals.append(float(item.detach().float().reshape(-1)[0].item()))
            else:
                vals.append(float(item))
        if not vals:
            return torch.empty(0, dtype=torch.float32, device=device)
        return torch.tensor(vals, dtype=torch.float32, device=device)

    def _coerce_mask_region_4d(self, mask_region, device: torch.device) -> Optional[torch.Tensor]:
        if mask_region is None:
            return None
        if isinstance(mask_region, (list, tuple)):
            parts = [self._coerce_mask_region_4d(v, device) for v in mask_region]
            parts = [p for p in parts if p is not None]
            if not parts:
                return None
            return torch.cat(parts, dim=0)
        if not torch.is_tensor(mask_region):
            mask_region = torch.as_tensor(mask_region)
        x = mask_region.detach().to(device=device, dtype=torch.float32)
        if x.ndim == 2:
            return x.unsqueeze(0).unsqueeze(0)
        if x.ndim == 3:
            return x.unsqueeze(1)
        if x.ndim == 4:
            b, m, h, w = x.shape
            return x.reshape(b * m, 1, h, w)
        return None

    def _compute_anchor_rescue_windows(
        self, feat_hw_stage2, device, low_conf, mask_empty, mask_area_rel_change
    ):
        """anchor-memory 相似度 -> TARR 补充窗口。"""
        pending = self._swr_anchor_affinity_pending
        self._swr_anchor_affinity_pending = []
        self._swr_last_anchor_source_frames = []
        empty = torch.empty(0, dtype=torch.long, device=device)
        if not self.swr_anchor_rescue_enable or len(pending) == 0:
            return empty

        if self.swr_anchor_rescue_only_when_risky:
            risky = bool(low_conf) or bool(mask_empty)
            if (
                self.swr_full_fallback_area_change_thr > 0.0
                and mask_area_rel_change is not None
            ):
                risky = risky or (
                    float(mask_area_rel_change) > self.swr_full_fallback_area_change_thr
                )
            if not risky:
                return empty

        h2, w2 = int(feat_hw_stage2[0]), int(feat_hw_stage2[1])
        maps = []
        source_frames = []
        context = dict(getattr(self, "_swr_current_context", {}) or {})
        target_frame_idx = context.get("frame_idx", None)
        target_reverse = bool(context.get("reverse", False))
        expected_source = None
        if target_frame_idx is not None:
            frame_gap = 2 if self.tarr_delay else 1
            expected_source = int(target_frame_idx) + (
                frame_gap if target_reverse else -frame_gap
            )
        for item in pending:
            if not item:
                continue
            source_frame_idx = None
            if isinstance(item, dict):
                aff = item.get("affinity", None)
                hw = item.get("hw", None)
                source_frame_idx = item.get("source_frame_idx", None)
                item_reverse = bool(item.get("reverse", target_reverse))
                if item_reverse != target_reverse:
                    continue
                if (
                    expected_source is not None
                    and source_frame_idx is not None
                    and int(source_frame_idx) != expected_source
                ):
                    continue
            else:
                # 兼容旧 tuple 格式
                aff, hw = item
            if aff is None or hw is None:
                continue
            aff = aff.detach().to(device=device, dtype=torch.float32).reshape(-1)
            hm, wm = int(hw[0]), int(hw[1])
            if hm <= 0 or wm <= 0 or hm * wm != aff.numel():
                continue
            a4d = aff.reshape(1, 1, hm, wm)
            if (hm, wm) != (h2, w2):
                a4d = F.interpolate(
                    a4d, size=(h2, w2), mode="bilinear", align_corners=False
                )
            maps.append(a4d)
            if source_frame_idx is not None:
                source_frames.append(int(source_frame_idx))
        if len(maps) == 0:
            return empty

        self._swr_last_anchor_source_frames = sorted(set(source_frames))
        # Delay 分支按历史实现截断负相似度；默认分支保留完整 [-1, 1] 范围。
        affinity_4d = torch.stack(maps, dim=0).amax(dim=0)
        if self.tarr_delay:
            affinity_4d = affinity_4d.clamp_min_(0.0)
        ws = int(self.swr_selector.window_size)
        _, (_, _, gh, gw) = _pool_to_window_sums(
            affinity_4d, feat_hw=feat_hw_stage2, window_size=ws, mode="bilinear"
        )
        pad_h = gh * ws - h2
        pad_w = gw * ws - w2
        if pad_h > 0 or pad_w > 0:
            affinity_4d = F.pad(affinity_4d, (0, pad_w, 0, pad_h))
        win_max = (
            affinity_4d.reshape(1, 1, gh, ws, gw, ws)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(gh * gw, ws * ws)
            .amax(dim=-1)
        )
        # 窗口内最大相似度超过阈值时补回完整路径
        cand = torch.nonzero(
            win_max >= float(self.swr_anchor_rescue_wb_theta), as_tuple=False
        ).reshape(-1)
        max_win = int(self.swr_anchor_rescue_max_win or 0)
        if max_win > 0 and cand.numel() > max_win:
            top = torch.topk(win_max[cand], k=max_win).indices
            cand = cand[top]
        return cand.to(device=device, dtype=torch.long)

    def _select_windows_effsam2_aligned(self, feat_hw_stage2, device: torch.device):
        total_windows = self._swr_total_windows(feat_hw_stage2)
        empty_long = torch.empty(0, dtype=torch.long, device=device)
        empty_scores = torch.empty((0, total_windows), dtype=torch.float32, device=device)

        mask_win_id = empty_long
        pf_win_id = empty_long
        anchor_win_id = empty_long
        pf_window_scores = empty_scores
        mask_empty = True
        low_conf = False
        use_saliency_now = False
        fallback_reason = "restart_full"
        force_full_encoder = False
        full_fallback_reasons = []
        mask_area_ratio = None
        mask_area_rel_change = None

        obj_scores_t = self._coerce_obj_scores_tensor(
            self.mem_info.get("obj_scores"), device=device
        )

        if self.mem_info.get("sel_win_id", None) is None:
            # 首帧无历史信号，使用全部窗口
            sel = torch.arange(total_windows, device=device, dtype=torch.long)
        else:
            mask_region_list = self.mem_info.get("mask_region", []) or []
            if len(mask_region_list) > 0:
                pred_masks = self._coerce_mask_region_4d(mask_region_list, device=device)
                self.mem_info["mask_region"] = []
                if pred_masks is not None:
                    _, _, h_mask, w_mask = pred_masks.shape
                    masks = (pred_masks > 0).view(-1, h_mask, w_mask)
                    masks = torch.any(masks, dim=0)
                    if self.swr_dilate_mask:
                        masks = self._maybe_dilate_swr_mask(masks)
                    # 掩码区域映射为目标窗口
                    mask_area_ratio = float((masks > 0).float().mean().item())
                    if self._swr_prev_mask_area_ratio is not None:
                        prev_area = float(self._swr_prev_mask_area_ratio)
                        denom = max(prev_area, 1e-6)
                        mask_area_rel_change = float(abs(mask_area_ratio - prev_area) / denom)
                    mask_win_id = mask_to_window_ids(
                        mask_region_4d=masks[None, None].float(),
                        feat_hw=feat_hw_stage2,
                        window_size=self.swr_selector.window_size,
                        theta_occ=0.0,
                    ).to(device=device, dtype=torch.long)
                    mask_empty = mask_win_id.numel() == 0

            if obj_scores_t.numel() > 0:
                low_conf = bool(torch.any(obj_scores_t < self.swr_selector.theta_obj).item())

            if self.swr_full_fallback_enable:
                # 低置信和面积突变触发全窗口
                frame_idx = int(
                    (getattr(self, "_swr_current_context", {}) or {}).get(
                        "frame_idx", self._swr_image_call_idx
                    )
                )
                if self.swr_full_fallback_every > 0 and frame_idx > 0:
                    if frame_idx % self.swr_full_fallback_every == 0:
                        full_fallback_reasons.append(
                            f"periodic_{self.swr_full_fallback_every}"
                        )
                if self.swr_full_fallback_on_low_conf and low_conf:
                    full_fallback_reasons.append("low_object_score")
                if (
                    self.swr_full_fallback_area_change_thr > 0.0
                    and mask_area_rel_change is not None
                    and mask_area_rel_change > self.swr_full_fallback_area_change_thr
                ):
                    full_fallback_reasons.append("mask_area_change")

            if mask_empty or low_conf:
                # 掩码信号失效时补充显著性窗口
                use_saliency_now = bool(self.swr_use_saliency)
                fallback_reasons = []
                if mask_empty:
                    fallback_reasons.append("empty_mask")
                if low_conf:
                    fallback_reasons.append("low_object_score")
                fallback_reason = "+".join(fallback_reasons) if fallback_reasons else "pf_fallback"

                pt_sen_region_list = self.mem_info.get("pt_sen_region", []) or []
                if use_saliency_now and len(pt_sen_region_list) > 0:
                    pt_sen_region = torch.stack(pt_sen_region_list, dim=0).to(
                        device=device, dtype=torch.float32
                    )
                    pf_win_id, pf_window_scores = saliency_to_pf_window_ids(
                        pt_sen_region_4d=pt_sen_region,
                        feat_hw=feat_hw_stage2,
                        window_size=self.swr_selector.window_size,
                        wb_theta=self.WB_theta,
                        max_sel_win_num=None,
                        return_window_scores=True,
                    )
                self.mem_info["pt_sen_region"] = []
            else:
                fallback_reason = "mask_only"

            # 合并掩码窗口和显著性窗口
            sel = torch.unique(torch.cat([pf_win_id, mask_win_id], dim=0), sorted=True)

            # 消费上一帧相似度，并入 anchor 窗口
            if self.swr_anchor_rescue_enable:
                anchor_win_id = self._compute_anchor_rescue_windows(
                    feat_hw_stage2=feat_hw_stage2,
                    device=device,
                    low_conf=low_conf,
                    mask_empty=mask_empty,
                    mask_area_rel_change=mask_area_rel_change,
                )

            if full_fallback_reasons:
                force_full_encoder = bool(self.swr_full_fallback_exact_encoder)
                # fallback：全窗口 TARR；可选 exact baseline 编码
                sel = torch.arange(total_windows, device=device, dtype=torch.long)
            elif anchor_win_id.numel() > 0:
                sel = torch.unique(torch.cat([sel, anchor_win_id], dim=0), sorted=True)

        if mask_area_ratio is not None:
            self._swr_prev_mask_area_ratio = float(mask_area_ratio)

        self.mem_info["obj_scores"] = []
        self.mem_info["sel_win_id"] = sel
        self.swr_selector.last_stats = {
            "feat_hw_stage2": tuple(int(x) for x in feat_hw_stage2),
            "window_size": int(self.swr_selector.window_size),
            "WB_theta": float(self.WB_theta),
            "total_windows": int(total_windows),
            "num_pred": int(mask_win_id.numel()),
            "num_salient": int(pf_win_id.numel()),
            "num_anchor": int(anchor_win_id.numel()),
            "num_selected": int(sel.numel()),
            "mask_empty": bool(mask_empty),
            "low_conf": bool(low_conf),
            "use_saliency_now": bool(use_saliency_now),
            "mask_win_id": mask_win_id,
            "PF_win_id": pf_win_id,
            "W_anchor_id": anchor_win_id,
            "anchor_source_frame_indices": list(
                getattr(self, "_swr_last_anchor_source_frames", []) or []
            ),
            "pf_window_scores": pf_window_scores,
            "obj_scores": obj_scores_t,
            "pf_fallback_reason": fallback_reason,
            "force_full_encoder": bool(force_full_encoder),
            "full_fallback_reason": "+".join(full_fallback_reasons)
            if full_fallback_reasons
            else None,
            "mask_area_ratio": mask_area_ratio,
            "mask_area_rel_change": mask_area_rel_change,
        }

        # fallback 触发率统计
        if hasattr(self, "_add_module_timing_value"):
            reasons = set(full_fallback_reasons)
            self._add_module_timing_value("swr_route_frames", 1.0)
            self._add_module_timing_value(
                "swr_full_fallback_trigger_frames",
                1.0 if full_fallback_reasons else 0.0,
            )
            self._add_module_timing_value(
                "swr_full_fallback_low_conf_frames",
                1.0 if "low_object_score" in reasons else 0.0,
            )
            self._add_module_timing_value(
                "swr_full_fallback_area_change_frames",
                1.0 if "mask_area_change" in reasons else 0.0,
            )
            self._add_module_timing_value(
                "swr_full_fallback_periodic_frames",
                1.0 if any(str(r).startswith("periodic_") for r in reasons) else 0.0,
            )
            self._add_module_timing_value(
                "swr_force_full_encoder_frames",
                1.0 if force_full_encoder else 0.0,
            )
            self._add_module_timing_value("swr_low_conf_frames", 1.0 if low_conf else 0.0)
            self._add_module_timing_value("swr_mask_empty_frames", 1.0 if mask_empty else 0.0)
            self._add_module_timing_value("swr_selected_windows_sum", float(sel.numel()))
            self._add_module_timing_value("swr_total_windows_sum", float(total_windows))
        return sel

    def report_swr_setup_once(self):
        if self._swr_setup_reported:
            return
        enc = self.image_encoder
        trunk = getattr(enc, "trunk", None)
        blocks = getattr(enc, "swr_block_indices", None)
        selected_layers = getattr(enc, "swr_selected_layers", None)
        win_sel_layers = getattr(enc, "swr_win_sel_layers", None)
        final_layer = getattr(enc, "swr_final_global_layer", None)
        effective_layer = getattr(enc, "swr_effective_final_layer", None)
        replace_stage2 = getattr(enc, "_swr_replace_stage2_with_single_bypass", False)
        replace_st = getattr(enc, "_swr_stage2_replace_start_idx", None)
        replace_ed = getattr(enc, "_swr_stage2_replace_end_idx", None)
        skip_layers = None
        if (
            isinstance(win_sel_layers, (list, tuple))
            and len(win_sel_layers) > 0
            and effective_layer is not None
        ):
            skip_layers = int(effective_layer) - int(win_sel_layers[0])
        ws = self.swr_selector.window_size
        print(
            f"[SWR][Setup] predictor={self.__class__.__name__}, "
            f"image_encoder={enc.__class__.__name__}, "
            f"trunk={trunk.__class__.__name__ if trunk is not None else 'N/A'}"
        )
        print(
            f"[SWR][Setup] bypass_layers={blocks}, final_global_layer={final_layer}, "
            f"effective_final_layer={effective_layer}, "
            f"selected_layers={selected_layers}, win_sel_layers={win_sel_layers}, "
            f"skip_layers={skip_layers}, "
            f"replace_stage2_single={replace_stage2}, replace_range=({replace_st},{replace_ed}), "
            f"window_size={ws}, WB_theta={self.WB_theta}, "
            f"dilate_mask={self.swr_dilate_mask}, "
            f"dilate_kernel_size={self.swr_dilate_kernel_size}, "
            f"full_fallback_enable={self.swr_full_fallback_enable}, "
            f"full_fallback_every={self.swr_full_fallback_every}, "
            f"full_fallback_on_low_conf={self.swr_full_fallback_on_low_conf}, "
            f"full_fallback_area_change_thr={self.swr_full_fallback_area_change_thr}, "
            f"full_fallback_exact_encoder={self.swr_full_fallback_exact_encoder}, "
            f"tarr_delay={self.tarr_delay}"
        )
        self._swr_setup_reported = True

    def forward_image(self, img_batch: torch.Tensor):
        if not hasattr(self.image_encoder, "bypass_train_forward"):
            return super().forward_image(img_batch)

        frame_idx = self._swr_image_call_idx
        self._swr_capture_this_frame = bool(
            self.swr_use_saliency and (frame_idx % self.swr_saliency_every == 0)
        )

        feat_hw_stage2 = self._get_stage2_feat_hw(img_batch)
        sel_win_id = self._select_windows_effsam2_aligned(
            feat_hw_stage2=feat_hw_stage2, device=img_batch.device
        )
        self._dump_swr_window_selection(frame_idx, sel_win_id)
        st = getattr(self.swr_selector, "last_stats", {})
        sel_win_ids_for_forward = (
            None if bool(st.get("force_full_encoder", False)) else sel_win_id
        )

        timer_start = self._start_module_timer(img_batch.device)
        try:
            backbone_out = self.image_encoder.bypass_train_forward(
                img_batch,
                sel_win_ids=sel_win_ids_for_forward,
                force_fp32=bool(getattr(self, "swr_force_fp32", True)),
            )
            if self.use_high_res_features_in_sam:
                backbone_out["backbone_fpn"][0] = self.sam_mask_decoder.conv_s0(
                    backbone_out["backbone_fpn"][0]
                )
                backbone_out["backbone_fpn"][1] = self.sam_mask_decoder.conv_s1(
                    backbone_out["backbone_fpn"][1]
                )
        finally:
            self._finish_module_timer(
                "image_encoder_time_sec", timer_start, img_batch.device
            )

        if self.swr_debug and self.swr_log_every > 0 and (frame_idx % self.swr_log_every == 0):
            total = st.get("total_windows", "?")
            num_sel = st.get(
                "num_selected",
                0 if sel_win_id is None else int(torch.as_tensor(sel_win_id).numel()),
            )
            num_pred = st.get("num_pred", 0)
            num_salient = st.get("num_salient", 0)
            print(
                f"[SWR] frame={frame_idx} selected={num_sel}/{total} "
                f"(W_pred={num_pred}, W_salient={num_salient}, "
                f"full_fallback={bool(st.get('force_full_encoder', False))}, "
                f"reason={st.get('full_fallback_reason')})"
            )

        self._swr_image_call_idx += 1
        return backbone_out
