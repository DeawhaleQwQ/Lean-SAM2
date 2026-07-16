"""
运行的sam2base
"""
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import time
import warnings
from collections import deque
from pathlib import Path

import torch
import torch.distributed
import torch.nn.functional as F

from torch.nn.init import trunc_normal_

from sam2.modeling.sam.mask_decoder import MaskDecoder
from sam2.modeling.sam.prompt_encoder import PromptEncoder
from sam2.modeling.sam.transformer import TwoWayTransformer
from sam2.modeling.cross_frame_merge import (
    cfm_build_emitted_segments,
    cfm_collect_contiguous_recent_non_cond,
    cfm_make_recent_entry,
    cfm_refresh_entry_cache,
)
from sam2.modeling.sam2_utils import get_1d_sine_pe, MLP, select_closest_cond_frames

# a large negative value as a placeholder score for missing objects
NO_OBJ_SCORE = -1024.0


class SAM2Base(torch.nn.Module):
    def __init__(
        self,
        image_encoder,
        memory_attention,
        memory_encoder,
        num_maskmem=7,  # default 1 input frame + 6 previous frames
        image_size=512,
        backbone_stride=16,  # stride of the image backbone output
        sigmoid_scale_for_mem_enc=1.0,  # scale factor for mask sigmoid prob
        sigmoid_bias_for_mem_enc=0.0,  # bias factor for mask sigmoid prob
        # During evaluation, whether to binarize the sigmoid mask logits on interacted frames with clicks
        binarize_mask_from_pts_for_mem_enc=False,
        use_mask_input_as_output_without_sam=False,  # on frames with mask input, whether to directly output the input mask without using a SAM prompt encoder + mask decoder
        # The maximum number of conditioning frames to participate in the memory attention (-1 means no limit; if there are more conditioning frames than this limit,
        # we only cross-attend to the temporally closest `max_cond_frames_in_attn` conditioning frames in the encoder when tracking each frame). This gives the model
        # a temporal locality when handling a large number of annotated frames (since closer frames should be more important) and also avoids GPU OOM.
        max_cond_frames_in_attn=-1,
        # on the first frame, whether to directly add the no-memory embedding to the image feature
        # (instead of using the transformer encoder)
        directly_add_no_mem_embed=False,
        # whether to use high-resolution feature maps in the SAM mask decoder
        use_high_res_features_in_sam=False,
        # whether to output multiple (3) masks for the first click on initial conditioning frames
        multimask_output_in_sam=False,
        # the minimum and maximum number of clicks to use multimask_output_in_sam (only relevant when `multimask_output_in_sam=True`;
        # default is 1 for both, meaning that only the first click gives multimask output; also note that a box counts as two points)
        multimask_min_pt_num=1,
        multimask_max_pt_num=1,
        # whether to also use multimask output for tracking (not just for the first click on initial conditioning frames; only relevant when `multimask_output_in_sam=True`)
        multimask_output_for_tracking=False,
        # Whether to use multimask tokens for obj ptr; Only relevant when both
        # use_obj_ptrs_in_encoder=True and multimask_output_for_tracking=True
        use_multimask_token_for_obj_ptr: bool = False,
        # whether to use sigmoid to restrict ious prediction to [0-1]
        iou_prediction_use_sigmoid=False,
        # The memory bank's temporal stride during evaluation (i.e. the `r` parameter in XMem and Cutie; XMem and Cutie use r=5).
        # For r>1, the (self.num_maskmem - 1) non-conditioning memory frames consist of
        # (self.num_maskmem - 2) nearest frames from every r-th frames, plus the last frame.
        memory_temporal_stride_for_eval=1,
        # TAMP 的 memory token 保留率；
        mem_keep_ratio=1.0,
        # 提示条件下的 anchor 引导 Top-K，推理阶段生效。
        anchor_enabled=True,
        anchor_ratio=0.05,
        anchor_min_tokens=1,
        anchor_max_tokens=512,
        anchor_lambda=1.0,
        anchor_selection_strategy="topk",
        usage_anchor_fusion_mode="mul",
        tarr_delay=False,
        anchor_debug_enabled=False,
        anchor_debug_log_every=0,
        anchor_debug_dump_jsonl=None,
        enable_insurance_bank=True,
        insurance_occl_thr=0.7,
        insurance_max_frames=3,
        insurance_debug=False,
        insurance_debug_log_every=0,
        insurance_debug_dump_jsonl=None,
        enable_diversity_bank=False,
        diversity_keep_ratio=0.0,
        diversity_min_tokens=0,
        diversity_max_tokens=64,
        diversity_usage_min=0.0,
        diversity_risk_gate=False,
        diversity_risk_thr=0.0,
        diversity_debug=False,
        diversity_debug_log_every=0,
        diversity_debug_dump_jsonl=None,
        enable_cross_frame_merge=False,
        cfm_group_strategy="oldest_first",
        cfm_k_max=2,
        cfm_group_size_max=2,
        cfm_tau_frame=0.9,
        cfm_use_quality_weighted_desc=True,
        cfm_use_facility_location=False,
        cfm_dest_ratio=1.0,
        cfm_tau_merge=1.0,
        cfm_rho_newest=0.7,
        cfm_merge_reducer="attn",
        cfm_use_cache=True,
        cfm_direct_merge_all_old_tail=False,
        cfm_require_stride1=True,
        cfm_expected_obj_ptr_layout="suffix",
        cfm_disable_on_ptr_layout_mismatch=True,
        cfm_debug=False,
        cfm_debug_log_every=0,
        cfm_debug_dump_jsonl=None,
        enable_ema_history_bank=False,
        ema_history_bank_mode="global_broadcast",
        ema_history_decay=0.7,
        ema_history_fuse_rho_latest=0.7,
        ema_history_replace_old_tail_in_attn=True,
        ema_history_resident_prune=False,
        ema_history_update_policy="displaced_latest",
        ema_history_soft_gate=True,
        ema_history_score_thr=0.7,
        ema_history_score_temp=0.25,
        ema_history_score_gate="sigmoid",
        ema_history_score_beta=1.0,
        ema_history_area_gate=False,
        ema_history_area_change_thr=0.5,
        ema_history_area_temp=0.2,
        ema_history_min_area=1.0e-5,
        ema_history_debug=False,
        ema_history_debug_log_every=0,
        ema_history_debug_dump_jsonl=None,
        memory_bank_debug=False,
        dump_retained_tokens=False,
        dump_frames="",
        dump_video="",
        dump_token_dir=None,
        dump_method_name="ours",
        # whether to apply non-overlapping constraints on the object masks in the memory encoder during evaluation (to avoid/alleviate superposing masks)
        non_overlap_masks_for_mem_enc=False,
        # whether to cross-attend to object pointers from other frames (based on SAM output tokens) in the encoder
        use_obj_ptrs_in_encoder=False,
        # the maximum number of object pointers from other frames in encoder cross attention (only relevant when `use_obj_ptrs_in_encoder=True`)
        max_obj_ptrs_in_encoder=16,
        # whether to add temporal positional encoding to the object pointers in the encoder (only relevant when `use_obj_ptrs_in_encoder=True`)
        add_tpos_enc_to_obj_ptrs=True,
        # whether to add an extra linear projection layer for the temporal positional encoding in the object pointers to avoid potential interference
        # with spatial positional encoding (only relevant when both `use_obj_ptrs_in_encoder=True` and `add_tpos_enc_to_obj_ptrs=True`)
        proj_tpos_enc_in_obj_ptrs=False,
        # whether to use signed distance (instead of unsigned absolute distance) in the temporal positional encoding in the object pointers
        # (only relevant when both `use_obj_ptrs_in_encoder=True` and `add_tpos_enc_to_obj_ptrs=True`)
        use_signed_tpos_enc_to_obj_ptrs=False,
        # whether to only attend to object pointers in the past (before the current frame) in the encoder during evaluation
        # (only relevant when `use_obj_ptrs_in_encoder=True`; this might avoid pointer information too far in the future to distract the initial tracking)
        only_obj_ptrs_in_the_past_for_eval=False,
        # Whether to predict if there is an object in the frame
        pred_obj_scores: bool = False,
        # Whether to use an MLP to predict object scores
        pred_obj_scores_mlp: bool = False,
        # Only relevant if pred_obj_scores=True and use_obj_ptrs_in_encoder=True;
        # Whether to have a fixed no obj pointer when there is no object present
        # or to use it as an additive embedding with obj_ptr produced by decoder
        fixed_no_obj_ptr: bool = False,
        # Soft no object, i.e. mix in no_obj_ptr softly,
        # hope to make recovery easier if there is a mistake and mitigate accumulation of errors
        soft_no_obj_ptr: bool = False,
        use_mlp_for_obj_ptr_proj: bool = False,
        # add no obj embedding to spatial frames
        no_obj_embed_spatial: bool = False,
        # extra arguments used to construct the SAM mask decoder; if not None, it should be a dict of kwargs to be passed into `MaskDecoder` class.
        sam_mask_decoder_extra_args=None,
        compile_image_encoder: bool = False,
    ):
        super().__init__()

        # Part 1: the image backbone
        self.image_encoder = image_encoder
        # Use level 0, 1, 2 for high-res setting, or just level 2 for the default setting
        self.use_high_res_features_in_sam = use_high_res_features_in_sam
        self.num_feature_levels = 3 if use_high_res_features_in_sam else 1
        self.use_obj_ptrs_in_encoder = use_obj_ptrs_in_encoder
        self.max_obj_ptrs_in_encoder = max_obj_ptrs_in_encoder
        if use_obj_ptrs_in_encoder:
            # A conv layer to downsample the mask prompt to stride 4 (the same stride as
            # low-res SAM mask logits) and to change its scales from 0~1 to SAM logit scale,
            # so that it can be fed into the SAM mask decoder to generate a pointer.
            self.mask_downsample = torch.nn.Conv2d(1, 1, kernel_size=4, stride=4)
        self.add_tpos_enc_to_obj_ptrs = add_tpos_enc_to_obj_ptrs
        if proj_tpos_enc_in_obj_ptrs:
            assert add_tpos_enc_to_obj_ptrs  # these options need to be used together
        self.proj_tpos_enc_in_obj_ptrs = proj_tpos_enc_in_obj_ptrs
        self.use_signed_tpos_enc_to_obj_ptrs = use_signed_tpos_enc_to_obj_ptrs
        self.only_obj_ptrs_in_the_past_for_eval = only_obj_ptrs_in_the_past_for_eval

        # Part 2: memory attention to condition current frame's visual features
        # with memories (and obj ptrs) from past frames
        self.memory_attention = memory_attention
        self.hidden_dim = image_encoder.neck.d_model

        # Part 3: memory encoder for the previous frame's outputs
        self.memory_encoder = memory_encoder
        self.mem_dim = self.hidden_dim
        if hasattr(self.memory_encoder, "out_proj") and hasattr(
            self.memory_encoder.out_proj, "weight"
        ):
            # if there is compression of memories along channel dim
            self.mem_dim = self.memory_encoder.out_proj.weight.shape[0]
        self.num_maskmem = num_maskmem  # Number of memories accessible
        # Temporal encoding of the memories
        self.maskmem_tpos_enc = torch.nn.Parameter(
            torch.zeros(num_maskmem, 1, 1, self.mem_dim)
        )
        trunc_normal_(self.maskmem_tpos_enc, std=0.02)
        # a single token to indicate no memory embedding from previous frames
        self.no_mem_embed = torch.nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        self.no_mem_pos_enc = torch.nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        trunc_normal_(self.no_mem_embed, std=0.02)
        trunc_normal_(self.no_mem_pos_enc, std=0.02)
        self.directly_add_no_mem_embed = directly_add_no_mem_embed
        # Apply sigmoid to the output raw mask logits (to turn them from
        # range (-inf, +inf) to range (0, 1)) before feeding them into the memory encoder
        self.sigmoid_scale_for_mem_enc = sigmoid_scale_for_mem_enc
        self.sigmoid_bias_for_mem_enc = sigmoid_bias_for_mem_enc
        self.binarize_mask_from_pts_for_mem_enc = binarize_mask_from_pts_for_mem_enc
        self.non_overlap_masks_for_mem_enc = non_overlap_masks_for_mem_enc
        self.memory_temporal_stride_for_eval = memory_temporal_stride_for_eval
        self.mem_keep_ratio = float(mem_keep_ratio)
        self.anchor_enabled = bool(anchor_enabled)
        self.anchor_ratio = float(anchor_ratio)
        self.anchor_min_tokens = max(1, int(anchor_min_tokens))
        self.anchor_max_tokens = max(self.anchor_min_tokens, int(anchor_max_tokens))
        self.anchor_lambda = float(anchor_lambda)
        _anchor_sel = str(anchor_selection_strategy).strip().lower()
        self.anchor_selection_strategy = _anchor_sel if _anchor_sel in ("topk", "diverse") else "topk"
        self.usage_anchor_fusion_mode = self._canonicalize_usage_anchor_fusion_mode(
            usage_anchor_fusion_mode
        )
        self.tarr_delay = bool(tarr_delay)
        self.anchor_debug_enabled = bool(anchor_debug_enabled)
        self.anchor_debug_log_every = max(0, int(anchor_debug_log_every))
        self.anchor_debug_dump_jsonl = (
            None
            if anchor_debug_dump_jsonl in (None, "")
            else str(anchor_debug_dump_jsonl)
        )
        self._anchor_debug_dump_failed = False
        self.enable_insurance_bank = bool(enable_insurance_bank)
        self.insurance_occl_thr = float(insurance_occl_thr)
        self.insurance_max_frames = int(insurance_max_frames)
        self.insurance_debug = bool(insurance_debug)
        self.insurance_debug_log_every = max(0, int(insurance_debug_log_every))
        self.insurance_debug_dump_jsonl = (
            None
            if insurance_debug_dump_jsonl in (None, "")
            else str(insurance_debug_dump_jsonl)
        )
        self._insurance_debug_dump_failed = False
        self.enable_diversity_bank = bool(enable_diversity_bank)
        self.diversity_keep_ratio = float(diversity_keep_ratio)
        self.diversity_min_tokens = max(0, int(diversity_min_tokens))
        self.diversity_max_tokens = max(
            self.diversity_min_tokens, int(diversity_max_tokens)
        )
        self.diversity_usage_min = float(diversity_usage_min)
        self.diversity_risk_gate = bool(diversity_risk_gate)
        self.diversity_risk_thr = float(diversity_risk_thr)
        self.diversity_debug = bool(diversity_debug)
        self.diversity_debug_log_every = max(0, int(diversity_debug_log_every))
        self.diversity_debug_dump_jsonl = (
            None
            if diversity_debug_dump_jsonl in (None, "")
            else str(diversity_debug_dump_jsonl)
        )
        self._diversity_debug_dump_failed = False
        self.enable_cross_frame_merge = bool(enable_cross_frame_merge)
        self.cfm_group_strategy = str(cfm_group_strategy)
        self.cfm_k_max = max(0, int(cfm_k_max))
        self.cfm_group_size_max = max(2, int(cfm_group_size_max))
        self.cfm_tau_frame = float(cfm_tau_frame)
        self.cfm_use_quality_weighted_desc = bool(cfm_use_quality_weighted_desc)
        self.cfm_use_facility_location = bool(cfm_use_facility_location)
        self.cfm_dest_ratio = float(cfm_dest_ratio)
        self.cfm_tau_merge = float(cfm_tau_merge)
        self.cfm_rho_newest = float(cfm_rho_newest)
        self.cfm_merge_reducer = str(cfm_merge_reducer).strip().lower()
        if self.cfm_merge_reducer not in {"attn", "average"}:
            raise ValueError(
                f"Unsupported cfm_merge_reducer={cfm_merge_reducer!r}; expected 'attn' or 'average'."
            )
        self.cfm_use_cache = bool(cfm_use_cache)
        self.cfm_direct_merge_all_old_tail = bool(cfm_direct_merge_all_old_tail)
        self.cfm_require_stride1 = bool(cfm_require_stride1)
        self.cfm_expected_obj_ptr_layout = str(cfm_expected_obj_ptr_layout)
        self.cfm_disable_on_ptr_layout_mismatch = bool(
            cfm_disable_on_ptr_layout_mismatch
        )
        self.cfm_debug = bool(cfm_debug)
        self.cfm_debug_log_every = max(0, int(cfm_debug_log_every))
        self.cfm_debug_dump_jsonl = (
            None if cfm_debug_dump_jsonl in (None, "") else str(cfm_debug_dump_jsonl)
        )
        self._cfm_debug_dump_failed = False
        self._cfm_warned_messages = set()
        self._cfm_attention_chain_supported_cached = None
        self._cfm_attention_chain_supported_cached_for = None
        self.enable_ema_history_bank = bool(enable_ema_history_bank)
        self.ema_history_bank_mode = str(ema_history_bank_mode).strip().lower()
        if self.ema_history_bank_mode not in {
            "global_broadcast",
            "fuse_into_latest_old_tail",
        }:
            raise ValueError(
                "Unsupported ema_history_bank_mode="
                f"{ema_history_bank_mode!r}; expected 'global_broadcast' or "
                "'fuse_into_latest_old_tail'."
            )
        self.ema_history_decay = float(ema_history_decay)
        self.ema_history_decay = min(max(self.ema_history_decay, 0.0), 0.999999)
        self.ema_history_fuse_rho_latest = float(ema_history_fuse_rho_latest)
        self.ema_history_fuse_rho_latest = min(
            max(self.ema_history_fuse_rho_latest, 0.0), 1.0
        )
        self.ema_history_replace_old_tail_in_attn = bool(
            ema_history_replace_old_tail_in_attn
        )
        self.ema_history_resident_prune = bool(ema_history_resident_prune)
        self.ema_history_update_policy = str(ema_history_update_policy).strip().lower()
        if self.ema_history_update_policy not in {"displaced_latest"}:
            raise ValueError(
                "Unsupported ema_history_update_policy="
                f"{ema_history_update_policy!r}; expected 'displaced_latest'."
            )
        self.ema_history_soft_gate = bool(ema_history_soft_gate)
        self.ema_history_score_thr = float(ema_history_score_thr)
        self.ema_history_score_temp = max(float(ema_history_score_temp), 1.0e-6)
        self.ema_history_score_gate = str(ema_history_score_gate).strip().lower()
        if self.ema_history_score_gate not in {"sigmoid", "smooth_zero_sigmoid"}:
            raise ValueError(
                "Unsupported ema_history_score_gate="
                f"{ema_history_score_gate!r}; expected 'sigmoid' or "
                "'smooth_zero_sigmoid'."
            )
        self.ema_history_score_beta = max(float(ema_history_score_beta), 0.0)
        self.ema_history_area_gate = bool(ema_history_area_gate)
        self.ema_history_area_change_thr = float(ema_history_area_change_thr)
        self.ema_history_area_temp = max(float(ema_history_area_temp), 1.0e-6)
        self.ema_history_min_area = max(float(ema_history_min_area), 0.0)
        self.ema_history_debug = bool(ema_history_debug)
        self.ema_history_debug_log_every = max(0, int(ema_history_debug_log_every))
        self.ema_history_debug_dump_jsonl = (
            None
            if ema_history_debug_dump_jsonl in (None, "")
            else str(ema_history_debug_dump_jsonl)
        )
        self._ema_history_debug_dump_failed = False
        self.memory_bank_debug = bool(memory_bank_debug)
        self.dump_retained_tokens = bool(dump_retained_tokens)
        self.dump_frames = "" if dump_frames is None else str(dump_frames)
        self.dump_video = "" if dump_video is None else str(dump_video)
        self.dump_token_dir = (
            None if dump_token_dir in (None, "") else str(dump_token_dir)
        )
        self.dump_method_name = str(dump_method_name or "ours")
        self._retained_token_dump_failed = False
        self.enable_module_timing = False
        self.module_timing_sync_cuda = True
        self.reset_module_timing_stats()
        # On frames with mask input, whether to directly output the input mask without
        # using a SAM prompt encoder + mask decoder
        self.use_mask_input_as_output_without_sam = use_mask_input_as_output_without_sam
        self.multimask_output_in_sam = multimask_output_in_sam
        self.multimask_min_pt_num = multimask_min_pt_num
        self.multimask_max_pt_num = multimask_max_pt_num
        self.multimask_output_for_tracking = multimask_output_for_tracking
        self.use_multimask_token_for_obj_ptr = use_multimask_token_for_obj_ptr
        self.iou_prediction_use_sigmoid = iou_prediction_use_sigmoid

        # Part 4: SAM-style prompt encoder (for both mask and point inputs)
        # and SAM-style mask decoder for the final mask output
        self.image_size = image_size
        self.backbone_stride = backbone_stride
        self.sam_mask_decoder_extra_args = sam_mask_decoder_extra_args
        self.pred_obj_scores = pred_obj_scores
        self.pred_obj_scores_mlp = pred_obj_scores_mlp
        self.fixed_no_obj_ptr = fixed_no_obj_ptr
        self.soft_no_obj_ptr = soft_no_obj_ptr
        if self.fixed_no_obj_ptr:
            assert self.pred_obj_scores
            assert self.use_obj_ptrs_in_encoder
        if self.pred_obj_scores and self.use_obj_ptrs_in_encoder:
            self.no_obj_ptr = torch.nn.Parameter(torch.zeros(1, self.hidden_dim))
            trunc_normal_(self.no_obj_ptr, std=0.02)
        self.use_mlp_for_obj_ptr_proj = use_mlp_for_obj_ptr_proj
        self.no_obj_embed_spatial = None
        if no_obj_embed_spatial:
            self.no_obj_embed_spatial = torch.nn.Parameter(torch.zeros(1, self.mem_dim))
            trunc_normal_(self.no_obj_embed_spatial, std=0.02)

        self._build_sam_heads()
        self.max_cond_frames_in_attn = max_cond_frames_in_attn

        # Model compilation
        if compile_image_encoder:
            # Compile the forward function (not the full module) to allow loading checkpoints.
            print(
                "Image encoder compilation is enabled. First forward pass will be slow."
            )
            self.image_encoder.forward = torch.compile(
                self.image_encoder.forward,
                mode="max-autotune",
                fullgraph=True,
                dynamic=False,
            )

    @property
    def device(self):
        return next(self.parameters()).device

    def _memory_bank_log(self, msg: str):
        if getattr(self, "memory_bank_debug", False):
            print(msg)


    @staticmethod
    def _parse_retained_dump_frames(frame_text):
        if frame_text in (None, ""):
            return None
        if isinstance(frame_text, (list, tuple, set)):
            values = frame_text
        else:
            values = str(frame_text).replace(";", ",").split(",")
        out = set()
        for value in values:
            value = str(value).strip()
            if not value or value.lower() == "none":
                continue
            out.add(int(value))
        return out or None

    @staticmethod
    def _retained_idx_payload(idx_tensor):
        if idx_tensor is None:
            return None
        if not torch.is_tensor(idx_tensor):
            return [int(v) for v in idx_tensor]
        return [int(v) for v in idx_tensor.detach().cpu().reshape(-1).tolist()]

    def _retained_frame_name_for_idx(self, frame_idx):
        names = getattr(self, "_retained_dump_frame_idx_to_name", None)
        if isinstance(names, (list, tuple)) and 0 <= int(frame_idx) < len(names):
            return str(names[int(frame_idx)])
        return None

    def _retained_frame_matches(self, frame_idx):
        targets = self._parse_retained_dump_frames(getattr(self, "dump_frames", ""))
        if targets is None:
            return True
        frame_idx = int(frame_idx)
        if frame_idx in targets:
            return True
        frame_name = self._retained_frame_name_for_idx(frame_idx)
        if frame_name:
            try:
                if int(Path(frame_name).stem) in targets:
                    return True
            except ValueError:
                pass
        return False

    def _dump_retained_tokens_record(
        self,
        *,
        inference_state,
        frame_idx,
        obj_idx,
        latest_prev,
        keep_idx,
        main_keep_idx,
        usage_only_keep_idx,
        comp_keep_idx,
        usage_scores,
        score_for_topk,
    ):
        if (
            not getattr(self, "dump_retained_tokens", False)
            or not getattr(self, "dump_token_dir", None)
            or not self._retained_frame_matches(frame_idx)
        ):
            return
        try:
            video_name = getattr(self, "_retained_dump_current_video", None)
            if not video_name and isinstance(inference_state, dict):
                video_name = inference_state.get("video_name", None)
            video_name = None if video_name is None else str(video_name)
            obj_id = self._anchor_debug_lookup_obj_id(inference_state, obj_idx)
            seq_name = None
            if video_name is not None and obj_id is not None:
                seq_name = f"{video_name}_{int(obj_id)}"

            dump_video = str(getattr(self, "dump_video", "") or "")
            if dump_video and dump_video not in {str(video_name), str(seq_name)}:
                return

            grid_h = grid_w = 0
            feats = latest_prev.get("maskmem_features", None)
            if torch.is_tensor(feats) and feats.dim() >= 2:
                grid_h, grid_w = int(feats.shape[-2]), int(feats.shape[-1])
            num_tokens = int(usage_scores.numel()) if torch.is_tensor(usage_scores) else 0
            if grid_h * grid_w != num_tokens:
                side = int(round(num_tokens ** 0.5))
                if side * side == num_tokens:
                    grid_h = grid_w = side

            kept = self._retained_idx_payload(keep_idx) or []
            if grid_h > 0 and grid_w > 0:
                kept_xy = [[int(v) // grid_w, int(v) % grid_w] for v in kept]
            else:
                kept_xy = None

            def _kept_scores(scores, indices):
                if scores is None or indices is None or not torch.is_tensor(scores):
                    return None
                flat_scores = scores.detach().float().reshape(-1).cpu()
                idx_payload = self._retained_idx_payload(indices)
                if not idx_payload:
                    return []
                idx = torch.as_tensor(idx_payload, dtype=torch.long)
                return [float(v) for v in flat_scores[idx].tolist()]

            frame_name = self._retained_frame_name_for_idx(int(frame_idx))
            record = {
                "event": "ours_retained_latest_memory_tokens",
                "method": getattr(self, "dump_method_name", "ours"),
                "video_name": video_name,
                "object_id": obj_id,
                "sequence_object": seq_name,
                "frame_idx": int(frame_idx),
                "frame_name": frame_name,
                "memory_frame_idx": latest_prev.get("frame_idx", None),
                "memory_type": "latest_non_cond_memory_after_dual_score_pruning",
                "token_grid_h": int(grid_h),
                "token_grid_w": int(grid_w),
                "num_total_tokens": int(num_tokens),
                "num_retained_tokens": int(len(kept)),
                "retained_token_indices": kept,
                "retained_token_xy": kept_xy,
                "main_keep_indices": self._retained_idx_payload(main_keep_idx),
                "usage_only_keep_indices": self._retained_idx_payload(usage_only_keep_idx),
                "diversity_complement_indices": self._retained_idx_payload(comp_keep_idx),
                "usage_scores_retained": _kept_scores(usage_scores, keep_idx),
                "dual_scores_retained": _kept_scores(score_for_topk, keep_idx),
            }
            dump_path = Path(self.dump_token_dir) / "ours_retained_tokens.jsonl"
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            with dump_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:
            if not getattr(self, "_retained_token_dump_failed", False):
                warnings.warn(f"failed to dump retained tokens: {exc}")
                self._retained_token_dump_failed = True

    def reset_module_timing_stats(self):
        self._module_timing_stats = {
            "image_encoder_time_sec": 0.0,
            "memory_attention_time_sec": 0.0,
            "memory_attention_kernel_time_sec": 0.0,
            "memory_attention_path_time_sec": 0.0,
            "memory_fetch_sec": 0.0,
            "memory_pack_concat_sec": 0.0,
            "memory_cpu_gpu_transfer_sec": 0.0,
            "memory_attention_input_build_sec": 0.0,
            "memory_attention_forward_sec": 0.0,
            "memory_bank_tokens_before": 0.0,
            "memory_bank_tokens_after": 0.0,
            "cond_memory_tokens": 0.0,
            "noncond_memory_tokens_before": 0.0,
            "noncond_memory_tokens_after": 0.0,
            "merged_old_tail_tokens": 0.0,
            "ema_history_tokens": 0.0,
            "ema_history_updates": 0.0,
            "ema_history_skips": 0.0,
            "ema_history_q_sum": 0.0,
            "ema_history_resident_pruned_frames": 0.0,
            "ema_history_resident_pruned_bytes": 0.0,
            "insurance_memory_tokens": 0.0,
            "obj_ptr_tokens": 0.0,
            "memory_attention_input_tokens": 0.0,
            "memory_bank_bytes_before": 0.0,
            "memory_bank_bytes_after": 0.0,
            "cond_memory_bytes": 0.0,
            "noncond_memory_bytes_before": 0.0,
            "noncond_memory_bytes_after": 0.0,
            "merged_old_tail_bytes": 0.0,
            "ema_history_bytes": 0.0,
            "insurance_memory_bytes": 0.0,
            "obj_ptr_bytes": 0.0,
            "memory_attention_input_bytes": 0.0,
            "memory_bank_tokens_before_max": 0.0,
            "memory_bank_tokens_after_max": 0.0,
            "memory_bank_bytes_before_max": 0.0,
            "memory_bank_bytes_after_max": 0.0,
            "memory_attention_input_tokens_max": 0.0,
            "memory_attention_input_bytes_max": 0.0,
            "cuda_peak_allocated_mb": 0.0,
            "cuda_peak_reserved_mb": 0.0,
        }

    def get_module_timing_stats(self):
        stats = getattr(self, "_module_timing_stats", None)
        if not isinstance(stats, dict):
            self.reset_module_timing_stats()
            stats = self._module_timing_stats
        return {key: float(value) for key, value in stats.items()}

    def _module_timing_is_enabled(self):
        return bool(getattr(self, "enable_module_timing", False))

    def _module_timing_sync(self, device=None):
        if (not self._module_timing_is_enabled()) or (
            not getattr(self, "module_timing_sync_cuda", True)
        ):
            return
        if not torch.cuda.is_available():
            return
        if device is None:
            device = self.device
        if not torch.is_tensor(device):
            device = torch.device(device)
        if device.type != "cuda":
            return
        torch.cuda.synchronize(device)

    def _start_module_timer(self, device=None):
        if not self._module_timing_is_enabled():
            return None
        self._module_timing_sync(device)
        return time.perf_counter()

    def _finish_module_timer(self, key: str, start_time, device=None):
        if start_time is None:
            return 0.0
        self._module_timing_sync(device)
        duration = float(time.perf_counter() - start_time)
        stats = getattr(self, "_module_timing_stats", None)
        if not isinstance(stats, dict):
            self.reset_module_timing_stats()
            stats = self._module_timing_stats
        stats[key] = float(stats.get(key, 0.0)) + duration
        return duration

    def _add_module_timing_value(self, key: str, value, *, reduce: str = "sum"):
        if not self._module_timing_is_enabled():
            return
        stats = getattr(self, "_module_timing_stats", None)
        if not isinstance(stats, dict):
            self.reset_module_timing_stats()
            stats = self._module_timing_stats
        value = float(value or 0.0)
        if reduce == "max":
            stats[key] = max(float(stats.get(key, 0.0)), value)
        else:
            stats[key] = float(stats.get(key, 0.0)) + value

    @staticmethod
    def _profile_tensor_bytes(value) -> int:
        if torch.is_tensor(value):
            return int(value.numel() * value.element_size())
        if isinstance(value, (list, tuple)):
            return int(sum(SAM2Base._profile_tensor_bytes(item) for item in value))
        return 0

    @staticmethod
    def _profile_nested_tensor_bytes(value) -> int:
        if torch.is_tensor(value):
            return int(value.numel() * value.element_size())
        if isinstance(value, dict):
            return int(sum(SAM2Base._profile_nested_tensor_bytes(item) for item in value.values()))
        if isinstance(value, (list, tuple)):
            return int(sum(SAM2Base._profile_nested_tensor_bytes(item) for item in value))
        return 0

    def _profile_memory_entry(self, prev):
        """Return actual and full-equivalent token/byte counts for one memory entry."""
        if prev is None:
            return {
                "actual_tokens": 0,
                "actual_bytes": 0,
                "full_tokens": 0,
                "full_bytes": 0,
            }

        feats_seq = prev.get("maskmem_features_seq", None)
        pos_seq = prev.get("maskmem_pos_seq", None)
        if feats_seq is not None and pos_seq is not None:
            actual_tokens = int(feats_seq.shape[0])
            actual_bytes = self._profile_tensor_bytes(feats_seq) + self._profile_tensor_bytes(pos_seq)
            full_tokens = int(prev.get("smr_original_token_count", actual_tokens) or actual_tokens)
            full_bytes = int(prev.get("smr_original_bytes", actual_bytes) or actual_bytes)
            return {
                "actual_tokens": actual_tokens,
                "actual_bytes": actual_bytes,
                "full_tokens": full_tokens,
                "full_bytes": full_bytes,
            }

        feats = prev.get("maskmem_features", None)
        pos_enc = prev.get("maskmem_pos_enc", None)
        if feats is None or pos_enc is None:
            return {
                "actual_tokens": 0,
                "actual_bytes": 0,
                "full_tokens": 0,
                "full_bytes": 0,
            }
        pos = pos_enc[-1] if isinstance(pos_enc, (list, tuple)) else pos_enc
        feats_flat = feats.flatten(2).permute(2, 0, 1)
        pos_flat = pos.flatten(2).permute(2, 0, 1)
        full_tokens = int(feats_flat.shape[0])
        full_bytes = self._profile_tensor_bytes(feats_flat) + self._profile_tensor_bytes(pos_flat)

        keep_idx = prev.get("pending_keep_idx", None)
        if keep_idx is not None and not prev.get("smr_protected", False):
            actual_tokens = int(keep_idx.numel())
            feat_token_bytes = (
                int(feats_flat.shape[1])
                * int(feats_flat.shape[2])
                * int(feats_flat.element_size())
            )
            pos_token_bytes = (
                int(pos_flat.shape[1])
                * int(pos_flat.shape[2])
                * int(pos_flat.element_size())
            )
            actual_bytes = int(actual_tokens * (feat_token_bytes + pos_token_bytes))
        else:
            actual_tokens = full_tokens
            actual_bytes = full_bytes

        return {
            "actual_tokens": actual_tokens,
            "actual_bytes": actual_bytes,
            "full_tokens": int(prev.get("smr_original_token_count", full_tokens) or full_tokens),
            "full_bytes": int(prev.get("smr_original_bytes", full_bytes) or full_bytes),
        }

    def _record_cuda_peak_module_stats(self, device=None):
        if not self._module_timing_is_enabled() or not torch.cuda.is_available():
            return
        if device is None:
            device = self.device
        if not torch.is_tensor(device):
            device = torch.device(device)
        if device.type != "cuda":
            return
        self._add_module_timing_value(
            "cuda_peak_allocated_mb",
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0),
            reduce="max",
        )
        self._add_module_timing_value(
            "cuda_peak_reserved_mb",
            torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0),
            reduce="max",
        )

    def _anchor_debug_is_enabled(self):
        return bool(self.anchor_debug_enabled)

    def _anchor_debug_should_log_runtime(self, frame_idx):
        every = max(0, int(self.anchor_debug_log_every))
        if every <= 0 or frame_idx is None:
            return False
        return int(frame_idx) % every == 0

    def _anchor_debug_shape(self, value):
        shape = getattr(value, "shape", None)
        if shape is None:
            return None
        return [int(v) for v in shape]

    def _anchor_debug_lookup_obj_id(self, inference_state, obj_idx):
        if inference_state is None or obj_idx is None:
            return None
        obj_idx_to_id = inference_state.get("obj_idx_to_id", {})
        return obj_idx_to_id.get(obj_idx, None)

    def _anchor_token_count(self, anchor_mgr):
        if anchor_mgr is None:
            return 0
        anchor_tokens = anchor_mgr.get("anchor_tokens", None)
        if torch.is_tensor(anchor_tokens):
            return int(anchor_tokens.shape[0])
        anchor_token_idx = anchor_mgr.get("anchor_token_idx_in_prompt", None)
        if torch.is_tensor(anchor_token_idx):
            return int(anchor_token_idx.numel())
        return 0

    def _anchor_debug_reason(self, anchor_mgr, fallback=None):
        if anchor_mgr is None:
            return fallback
        reason = anchor_mgr.get("disabled_reason", None)
        if reason:
            return reason
        requested = bool(anchor_mgr.get("enabled_requested", anchor_mgr.get("enabled", False)))
        if not requested:
            return "anchor_disabled_config"
        if not anchor_mgr.get("enabled", False):
            return fallback or "anchor_disabled"
        if not anchor_mgr.get("initialized", False):
            return fallback or "anchor_not_initialized"
        return fallback

    def _anchor_debug_write_jsonl(self, payload):
        if not self._anchor_debug_is_enabled():
            return
        path_value = getattr(self, "anchor_debug_dump_jsonl", None)
        if not path_value or self._anchor_debug_dump_failed:
            return
        try:
            path_obj = Path(path_value)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            with open(path_obj, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            self._anchor_debug_dump_failed = True
            print(f"[ANCHOR-DEBUG][WARN] failed to write jsonl {path_value}: {exc}")

    def _anchor_debug_emit(self, stage, payload, print_now=False):
        if not self._anchor_debug_is_enabled():
            return
        record = {"stage": stage}
        record.update(payload)
        should_print = bool(print_now)
        if (not should_print) and stage == "runtime":
            should_print = self._anchor_debug_should_log_runtime(
                record.get("frame_idx", None)
            )
        if should_print:
            print(f"[ANCHOR-DEBUG] {json.dumps(record, ensure_ascii=False, sort_keys=True)}")
        if stage == "init" or self._anchor_debug_should_log_runtime(
            record.get("frame_idx", None)
        ):
            self._anchor_debug_write_jsonl(record)

    def _insurance_debug_is_enabled(self):
        return bool(self.insurance_debug)

    def _insurance_debug_should_log_runtime(self, frame_idx):
        every = max(0, int(self.insurance_debug_log_every))
        if every <= 0 or frame_idx is None:
            return False
        return int(frame_idx) % every == 0

    def _insurance_debug_write_jsonl(self, payload):
        if not self._insurance_debug_is_enabled():
            return
        path_value = getattr(self, "insurance_debug_dump_jsonl", None)
        if not path_value or self._insurance_debug_dump_failed:
            return
        try:
            path_obj = Path(path_value)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            with open(path_obj, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            self._insurance_debug_dump_failed = True
            print(f"[INSURANCE-DEBUG][WARN] failed to write jsonl {path_value}: {exc}")

    def _insurance_debug_emit(self, event, payload):
        if not self._insurance_debug_is_enabled():
            return
        record = {"event": event}
        record.update(payload)
        frame_idx = record.get("frame_idx", None)
        if self._insurance_debug_should_log_runtime(frame_idx):
            print(f"[INSURANCE-DEBUG] {json.dumps(record, ensure_ascii=False, sort_keys=True)}")
            self._insurance_debug_write_jsonl(record)

    def _diversity_debug_is_enabled(self):
        return bool(self.diversity_debug)

    def _diversity_debug_should_log_runtime(self, frame_idx):
        every = max(0, int(self.diversity_debug_log_every))
        if every <= 0 or frame_idx is None:
            return False
        return int(frame_idx) % every == 0

    def _diversity_debug_write_jsonl(self, payload):
        if not self._diversity_debug_is_enabled():
            return
        path_value = getattr(self, "diversity_debug_dump_jsonl", None)
        if not path_value or self._diversity_debug_dump_failed:
            return
        try:
            path_obj = Path(path_value)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            with open(path_obj, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            self._diversity_debug_dump_failed = True
            print(f"[DIVERSITY-DEBUG][WARN] failed to write jsonl {path_value}: {exc}")

    def _diversity_debug_emit(self, stage, payload, print_now=False):
        if not self._diversity_debug_is_enabled():
            return
        record = {"stage": stage}
        record.update(payload)
        should_print = bool(print_now)
        if (not should_print) and stage == "runtime":
            should_print = self._diversity_debug_should_log_runtime(
                record.get("frame_idx", None)
            )
        if should_print:
            print(
                f"[DIVERSITY-DEBUG] {json.dumps(record, ensure_ascii=False, sort_keys=True)}"
            )
        if self._diversity_debug_should_log_runtime(record.get("frame_idx", None)):
            self._diversity_debug_write_jsonl(record)

    def _cfm_debug_is_enabled(self):
        return bool(self.cfm_debug)

    def _cfm_debug_should_log_runtime(self, frame_idx):
        every = max(0, int(self.cfm_debug_log_every))
        if every <= 0 or frame_idx is None:
            return False
        return int(frame_idx) % every == 0

    def _cfm_debug_write_jsonl(self, payload):
        if not self._cfm_debug_is_enabled():
            return
        path_value = getattr(self, "cfm_debug_dump_jsonl", None)
        if not path_value or self._cfm_debug_dump_failed:
            return
        try:
            path_obj = Path(path_value)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            with open(path_obj, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            self._cfm_debug_dump_failed = True
            print(f"[CFM-DEBUG][WARN] failed to write jsonl {path_value}: {exc}")

    def _cfm_debug_emit(self, stage, payload, print_now=False):
        if not self._cfm_debug_is_enabled():
            return
        record = {"stage": stage}
        record.update(payload)
        should_print = bool(print_now)
        if (not should_print) and stage == "runtime":
            should_print = self._cfm_debug_should_log_runtime(
                record.get("frame_idx", None)
            )
        if should_print:
            print(f"[CFM-DEBUG] {json.dumps(record, ensure_ascii=False, sort_keys=True)}")
        if stage == "init" or self._cfm_debug_should_log_runtime(
            record.get("frame_idx", None)
        ):
            self._cfm_debug_write_jsonl(record)

    def _cfm_warn_once(self, key, message):
        warned = getattr(self, "_cfm_warned_messages", None)
        if warned is None:
            warned = set()
            self._cfm_warned_messages = warned
        if key in warned:
            return
        warned.add(key)
        warnings.warn(message)

    def _cfm_attention_chain_supported(self):
        cache_owner = id(self.memory_attention)
        if (
            self._cfm_attention_chain_supported_cached_for == cache_owner
            and self._cfm_attention_chain_supported_cached is not None
        ):
            return bool(self._cfm_attention_chain_supported_cached)
        module_name = getattr(self.memory_attention.__class__, "__module__", "")
        layers = getattr(self.memory_attention, "layers", None)
        chain_ok = (
            module_name == "sam2.modeling.memory_attention"
            and layers is not None
            and all(hasattr(layer, "obj_ptr_layout_mode") for layer in layers)
        )
        self._cfm_attention_chain_supported_cached = bool(chain_ok)
        self._cfm_attention_chain_supported_cached_for = cache_owner
        return bool(chain_ok)

    def _cfm_set_attention_obj_ptr_layout(self, *, mode, guard=False, debug=False):
        layers = list(getattr(self.memory_attention, "layers", []))
        saved_states = []
        target_mode = str(mode)
        target_guard = bool(guard)
        target_debug = bool(debug)
        for layer in layers:
            current_mode = getattr(layer, "obj_ptr_layout_mode", "prefix")
            current_guard = bool(getattr(layer, "obj_ptr_layout_guard", False))
            current_debug = bool(getattr(layer, "obj_ptr_layout_debug", False))
            saved_states.append(
                (
                    layer,
                    current_mode,
                    current_guard,
                    current_debug,
                )
            )
            if (
                current_mode == target_mode
                and current_guard == target_guard
                and current_debug == target_debug
            ):
                continue
            layer.obj_ptr_layout_mode = target_mode
            layer.obj_ptr_layout_guard = target_guard
            layer.obj_ptr_layout_debug = target_debug
        return saved_states

    def _cfm_restore_attention_obj_ptr_layout(self, saved_states):
        for layer, mode, guard, debug in saved_states:
            layer.obj_ptr_layout_mode = mode
            layer.obj_ptr_layout_guard = guard
            layer.obj_ptr_layout_debug = debug

    def _cfm_runtime_is_enabled(self):
        if not self.enable_cross_frame_merge:
            return False
        if bool(getattr(self, "enable_ema_history_bank", False)) and bool(
            getattr(self, "ema_history_replace_old_tail_in_attn", True)
        ):
            self._cfm_warn_once(
                "ema_history_disables_cfm",
                "EMA history bank replaces old-tail memory in attention; disabling CFM for this run.",
            )
            return False
        stride = 1 if self.training else self.memory_temporal_stride_for_eval
        if self.cfm_require_stride1 and int(stride) != 1:
            self._cfm_warn_once(
                "stride_not_supported",
                "Cross-frame merge requires memory_temporal_stride_for_eval == 1; disabling CFM on this run.",
            )
            return False
        if str(getattr(self, "cfm_expected_obj_ptr_layout", "suffix")).lower() != "suffix":
            self._cfm_warn_once(
                "obj_ptr_layout_not_suffix",
                "Cross-frame merge currently only supports obj_ptr suffix layout; disabling CFM on this run.",
            )
            return False
        if not self._cfm_attention_chain_supported():
            self._cfm_warn_once(
                "unsupported_attention_chain",
                "Cross-frame merge only supports sam2.modeling.memory_attention with suffix-safe obj_ptr guard; disabling CFM on this run.",
            )
            return False
        return True

    def _ema_history_mode(self):
        return str(getattr(self, "ema_history_bank_mode", "global_broadcast")).lower()

    def _ema_history_is_enabled(self):
        return bool(getattr(self, "enable_ema_history_bank", False)) and (
            self._ema_history_mode()
            in {"global_broadcast", "fuse_into_latest_old_tail"}
        )

    def _ema_history_debug_should_log(self, frame_idx):
        if not bool(getattr(self, "ema_history_debug", False)):
            return False
        every = max(0, int(getattr(self, "ema_history_debug_log_every", 0)))
        if every <= 0:
            return True
        try:
            return int(frame_idx) % every == 0
        except Exception:
            return True

    def _ema_history_debug_emit(self, payload):
        if not bool(getattr(self, "ema_history_debug", False)):
            return
        record = dict(payload or {})
        record.setdefault("time", time.time())
        if self._ema_history_debug_should_log(record.get("frame_idx", 0)):
            print(f"[EMA-HISTORY] {json.dumps(record, ensure_ascii=False, sort_keys=True)}")
        dump_path = getattr(self, "ema_history_debug_dump_jsonl", None)
        if not dump_path or self._ema_history_debug_dump_failed:
            return
        try:
            path = Path(dump_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        except Exception as exc:
            self._ema_history_debug_dump_failed = True
            print(f"[EMA-HISTORY][WARN] failed to write jsonl {dump_path}: {exc}")

    @staticmethod
    def _ema_history_mask_area(prev):
        if prev is None:
            return None
        pred_masks = prev.get("pred_masks", None)
        if not torch.is_tensor(pred_masks) or pred_masks.numel() == 0:
            return None
        mask = (pred_masks.detach().float() > 0).float()
        return float(mask.mean().item())

    @staticmethod
    def _ema_history_scalar(value):
        if value is None:
            return None
        if torch.is_tensor(value):
            if value.numel() == 0:
                return None
            return float(value.detach().float().reshape(-1)[0].item())
        try:
            return float(value)
        except Exception:
            return None

    def _ema_history_reliability(self, prev, state):
        if not bool(getattr(self, "ema_history_soft_gate", True)):
            return 1.0, {
                "q_score": 1.0,
                "q_area": 1.0,
                "score_source": "disabled",
                "area_gate_enabled": False,
                "area_change": None,
            }

        # 使用 occlusion_score 计算 EMA 可靠性
        score = self._ema_history_scalar(prev.get("occlusion_score", None))
        score_source = "occlusion_score" if score is not None else "missing"
        if score is None:
            q_score = 0.0
        else:
            score_clamped = max(0.0, min(1.0, float(score)))
            score_gate_input = (
                (score_clamped - self.ema_history_score_thr)
                / max(self.ema_history_score_temp, 1.0e-6)
            )
            score_sigmoid = float(torch.sigmoid(torch.tensor(score_gate_input)).item())
            if getattr(self, "ema_history_score_gate", "sigmoid") == "smooth_zero_sigmoid":
                # 平滑零点门控，保证 q(0)=0
                # q(o)=o^beta*sigmoid((o-thr)/T)/sigmoid((1-thr)/T)
                norm = float(
                    torch.sigmoid(
                        torch.tensor(
                            (1.0 - self.ema_history_score_thr)
                            / max(self.ema_history_score_temp, 1.0e-6)
                        )
                    ).item()
                )
                norm = max(norm, 1.0e-6)
                q_score = (score_clamped ** self.ema_history_score_beta) * score_sigmoid / norm
                q_score = max(0.0, min(1.0, float(q_score)))
            else:
                q_score = score_sigmoid

        area = self._ema_history_mask_area(prev)
        last_area = state.get("last_area", None)
        area_change = None
        q_area = 1.0
        area_gate_enabled = bool(getattr(self, "ema_history_area_gate", False))
        if (
            area is not None
            and last_area is not None
            and float(last_area) > self.ema_history_min_area
        ):
            area_change = abs(float(area) - float(last_area)) / (
                float(last_area) + 1.0e-6
            )
        if area_gate_enabled:
            if area is not None and float(area) <= self.ema_history_min_area:
                q_area = 0.0
            elif last_area is None or float(last_area) <= self.ema_history_min_area:
                q_area = 1.0
            else:
                q_area = float(
                    torch.sigmoid(
                        torch.tensor(
                            (self.ema_history_area_change_thr - area_change)
                            / max(self.ema_history_area_temp, 1.0e-6)
                        )
                    ).item()
                )

        q = max(0.0, min(1.0, float(q_score) * float(q_area)))
        return q, {
            "q_score": float(q_score),
            "q_area": float(q_area),
            "score_source": score_source,
            "score": None if score is None else float(score),
            "area_gate_enabled": bool(area_gate_enabled),
            "area": None if area is None else float(area),
            "last_area": None if last_area is None else float(last_area),
            "area_change": None if area_change is None else float(area_change),
        }

    def _ema_history_state(self, output_dict):
        state = output_dict.get("ema_history_state", None)
        if state is None:
            state = {
                "token": None,
                "token_before_last_update": None,
                "last_absorbed_frame_idx": None,
                "last_absorbed_frame_idx_before_last_update": None,
                "last_area": None,
                "update_count": 0,
                "skip_count": 0,
                "q_sum": 0.0,
            }
            output_dict["ema_history_state"] = state
        return state

    def _ema_history_find_displaced_latest(self, output_dict, frame_idx):
        if frame_idx is None:
            return None, None
        non_cond_outputs = output_dict.get("non_cond_frame_outputs", {})
        try:
            current_idx = int(frame_idx)
        except Exception:
            return None, None
        candidates = []
        for key, value in non_cond_outputs.items():
            try:
                key_i = int(key)
            except Exception:
                continue
            if key_i < current_idx and value is not None:
                candidates.append((key_i, value))
        if not candidates:
            return None, None
        return max(candidates, key=lambda item: item[0])

    def ema_history_on_frame_write(
        self,
        output_dict,
        prev,
        *,
        frame_idx=None,
        is_cond=False,
        storage_device=None,
    ):
        if not self._ema_history_is_enabled():
            return
        if is_cond:
            return
        if self._ema_history_mode() == "fuse_into_latest_old_tail":
            return
        state = self._ema_history_state(output_dict)
        displaced_idx, displaced_prev = self._ema_history_find_displaced_latest(
            output_dict, frame_idx
        )
        if displaced_prev is None:
            return
        last_absorbed = state.get("last_absorbed_frame_idx", None)
        if last_absorbed is not None and int(displaced_idx) <= int(last_absorbed):
            return

        device = self.device
        feats_seq, _ = self._materialize_memory_entry(
            displaced_prev, device, is_cond=False
        )
        if feats_seq is None or feats_seq.numel() == 0:
            state["skip_count"] = int(state.get("skip_count", 0)) + 1
            self._add_module_timing_value("ema_history_skips", 1.0)
            return

        global_token = feats_seq.detach().float().mean(dim=0, keepdim=True)
        q, gate_info = self._ema_history_reliability(displaced_prev, state)
        gamma = (1.0 - float(self.ema_history_decay)) * float(q)
        old_token = state.get("token", None)
        state["token_before_last_update"] = (
            old_token.detach() if torch.is_tensor(old_token) else None
        )
        state["last_absorbed_frame_idx_before_last_update"] = state.get(
            "last_absorbed_frame_idx", None
        )
        if not torch.is_tensor(old_token):
            new_token = global_token
            applied_gamma = 1.0
        elif gamma <= 1.0e-8:
            new_token = old_token.to(global_token.device, non_blocking=True).float()
            applied_gamma = 0.0
            state["skip_count"] = int(state.get("skip_count", 0)) + 1
            self._add_module_timing_value("ema_history_skips", 1.0)
        else:
            old_token = old_token.to(global_token.device, non_blocking=True).float()
            new_token = (1.0 - gamma) * old_token + gamma * global_token
            applied_gamma = float(gamma)

        if storage_device is not None:
            new_token = new_token.detach().to(storage_device, non_blocking=True)
        else:
            new_token = new_token.detach()
        state["token"] = new_token
        state["last_absorbed_frame_idx"] = int(displaced_idx)
        area = self._ema_history_mask_area(displaced_prev)
        if area is not None:
            state["last_area"] = float(area)
        state["update_count"] = int(state.get("update_count", 0)) + 1
        state["q_sum"] = float(state.get("q_sum", 0.0)) + float(q)

        self._add_module_timing_value("ema_history_updates", 1.0)
        self._add_module_timing_value("ema_history_q_sum", float(q))
        self._ema_history_debug_emit(
            {
                "event": "update",
                "frame_idx": None if frame_idx is None else int(frame_idx),
                "absorbed_frame_idx": int(displaced_idx),
                "q": float(q),
                "gamma": float(applied_gamma),
                "decay": float(self.ema_history_decay),
                "update_count": int(state.get("update_count", 0)),
                "skip_count": int(state.get("skip_count", 0)),
                **gate_info,
            }
        )

    def _materialize_memory_entry(self, prev, device, *, is_cond=False):
        if prev is None:
            return None, None
        if is_cond:
            prev["smr_protected"] = True
        if (not is_cond) and prev.get("smr_state", None) == "pending":
            self._compress_memory_entry(prev)

        feats_seq = prev.get("maskmem_features_seq", None)
        pos_seq = prev.get("maskmem_pos_seq", None)
        if feats_seq is not None and pos_seq is not None:
            return (
                feats_seq.to(device, non_blocking=True),
                pos_seq.to(device, non_blocking=True),
            )

        feats = prev.get("maskmem_features", None)
        pos_enc = prev.get("maskmem_pos_enc", None)
        if feats is None or pos_enc is None:
            return None, None
        feats_seq = feats.to(device, non_blocking=True).flatten(2).permute(2, 0, 1)
        maskmem_enc = pos_enc[-1] if isinstance(pos_enc, (list, tuple)) else pos_enc
        pos_seq = maskmem_enc.to(device, non_blocking=True).flatten(2).permute(2, 0, 1)
        return feats_seq, pos_seq

    def _flatten_similarity_tokens(self, tokens):
        if tokens is None or not torch.is_tensor(tokens):
            return None
        if tokens.dim() == 3:
            if tokens.shape[1] != 1:
                return None
            return tokens[:, 0, :]
        if tokens.dim() == 2:
            return tokens
        return None

    def _prompt_mask_area(self, prompt_mask):
        if prompt_mask is None:
            return 0
        if not torch.is_tensor(prompt_mask):
            prompt_mask = torch.as_tensor(prompt_mask)
        mask = prompt_mask.float()
        return int((mask > 0.5).sum().item())

    def _find_anchor_init_prompt_frame(self, inference_state, obj_idx):
        if inference_state is None or obj_idx is None:
            return None, None, False, 0, "missing_inference_state_or_obj_idx"
        mask_inputs_per_obj = inference_state.get("mask_inputs_per_obj", {})
        obj_mask_inputs = mask_inputs_per_obj.get(obj_idx, {})
        if len(obj_mask_inputs) == 0:
            return None, None, False, 0, "no_mask_prompt_for_object"

        first_prompt_frame_idx = None
        first_prompt_mask = None
        first_prompt_area = 0
        for candidate_frame_idx in sorted(obj_mask_inputs.keys()):
            prompt_mask = obj_mask_inputs.get(candidate_frame_idx, None)
            if prompt_mask is None:
                continue
            prompt_area = self._prompt_mask_area(prompt_mask)
            if first_prompt_frame_idx is None:
                first_prompt_frame_idx = int(candidate_frame_idx)
                first_prompt_mask = prompt_mask
                first_prompt_area = int(prompt_area)
            if prompt_area > 0:
                return (
                    int(candidate_frame_idx),
                    prompt_mask,
                    True,
                    int(prompt_area),
                    None,
                )

        if first_prompt_frame_idx is None:
            return None, None, False, 0, "anchor_init_frame_not_found"
        return (
            int(first_prompt_frame_idx),
            first_prompt_mask,
            True,
            int(first_prompt_area),
            None,
        )

    def _anchor_debug_init_record(
        self,
        inference_state,
        obj_idx,
        anchor_mgr,
        frame_idx_used_for_anchor_init=None,
        prompt_mask_available=False,
        prompt_mask_area=0,
        prompt_token_count=0,
        anchor_count_final=0,
        anchor_disabled_reason=None,
    ):
        requested = bool(anchor_mgr.get("enabled_requested", anchor_mgr.get("enabled", False)))
        return {
            "video_name": ""
            if inference_state is None
            else str(inference_state.get("video_name", "") or ""),
            "frame_idx_used_for_anchor_init": frame_idx_used_for_anchor_init,
            "obj_idx": None if obj_idx is None else int(obj_idx),
            "obj_id": self._anchor_debug_lookup_obj_id(inference_state, obj_idx),
            "anchor_enabled_requested": requested,
            "anchor_enabled_actual": bool(
                anchor_mgr.get("enabled", False) and anchor_mgr.get("initialized", False)
            ),
            "anchor_disabled_reason": anchor_disabled_reason,
            "prompt_mask_available": bool(prompt_mask_available),
            "prompt_mask_area": int(prompt_mask_area),
            "prompt_token_count": int(prompt_token_count),
            "anchor_ratio": float(anchor_mgr.get("ratio", self.anchor_ratio)),
            "anchor_min_tokens": int(anchor_mgr.get("min_tokens", self.anchor_min_tokens)),
            "anchor_max_tokens": int(anchor_mgr.get("max_tokens", self.anchor_max_tokens)),
            "anchor_count_final": int(anchor_count_final),
        }

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "Please use the corresponding methods in SAM2VideoPredictor for inference or SAM2Train for training/fine-tuning"
            "See notebooks/video_predictor_example.ipynb for an inference example."
        )

    def _build_sam_heads(self):
        """Build SAM-style prompt encoder and mask decoder."""
        self.sam_prompt_embed_dim = self.hidden_dim
        self.sam_image_embedding_size = self.image_size // self.backbone_stride

        # build PromptEncoder and MaskDecoder from SAM
        # (their hyperparameters like `mask_in_chans=16` are from SAM code)
        self.sam_prompt_encoder = PromptEncoder(
            embed_dim=self.sam_prompt_embed_dim,
            image_embedding_size=(
                self.sam_image_embedding_size,
                self.sam_image_embedding_size,
            ),
            input_image_size=(self.image_size, self.image_size),
            mask_in_chans=16,
        )
        self.sam_mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=self.sam_prompt_embed_dim,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=self.sam_prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            use_high_res_features=self.use_high_res_features_in_sam,
            iou_prediction_use_sigmoid=self.iou_prediction_use_sigmoid,
            pred_obj_scores=self.pred_obj_scores,
            pred_obj_scores_mlp=self.pred_obj_scores_mlp,
            use_multimask_token_for_obj_ptr=self.use_multimask_token_for_obj_ptr,
            **(self.sam_mask_decoder_extra_args or {}),
        )
        if self.use_obj_ptrs_in_encoder:
            # a linear projection on SAM output tokens to turn them into object pointers
            self.obj_ptr_proj = torch.nn.Linear(self.hidden_dim, self.hidden_dim)
            if self.use_mlp_for_obj_ptr_proj:
                self.obj_ptr_proj = MLP(
                    self.hidden_dim, self.hidden_dim, self.hidden_dim, 3
                )
        else:
            self.obj_ptr_proj = torch.nn.Identity()
        if self.proj_tpos_enc_in_obj_ptrs:
            # a linear projection on temporal positional encoding in object pointers to
            # avoid potential interference with spatial positional encoding
            self.obj_ptr_tpos_proj = torch.nn.Linear(self.hidden_dim, self.mem_dim)
        else:
            self.obj_ptr_tpos_proj = torch.nn.Identity()

    def _forward_sam_heads(
        self,
        backbone_features,
        point_inputs=None,
        mask_inputs=None,
        high_res_features=None,
        multimask_output=False,
    ):
        """
        Forward SAM prompt encoders and mask heads.

        Inputs:
        - backbone_features: image features of [B, C, H, W] shape
        - point_inputs: a dictionary with "point_coords" and "point_labels", where
          1) "point_coords" has [B, P, 2] shape and float32 dtype and contains the
             absolute pixel-unit coordinate in (x, y) format of the P input points
          2) "point_labels" has shape [B, P] and int32 dtype, where 1 means
             positive clicks, 0 means negative clicks, and -1 means padding
        - mask_inputs: a mask of [B, 1, H*16, W*16] shape, float or bool, with the
          same spatial size as the image.
        - high_res_features: either 1) None or 2) or a list of length 2 containing
          two feature maps of [B, C, 4*H, 4*W] and [B, C, 2*H, 2*W] shapes respectively,
          which will be used as high-resolution feature maps for SAM decoder.
        - multimask_output: if it's True, we output 3 candidate masks and their 3
          corresponding IoU estimates, and if it's False, we output only 1 mask and
          its corresponding IoU estimate.

        Outputs:
        - low_res_multimasks: [B, M, H*4, W*4] shape (where M = 3 if
          `multimask_output=True` and M = 1 if `multimask_output=False`), the SAM
          output mask logits (before sigmoid) for the low-resolution masks, with 4x
          the resolution (1/4 stride) of the input backbone_features.
        - high_res_multimasks: [B, M, H*16, W*16] shape (where M = 3
          if `multimask_output=True` and M = 1 if `multimask_output=False`),
          upsampled from the low-resolution masks, with shape size as the image
          (stride is 1 pixel).
        - ious, [B, M] shape, where (where M = 3 if `multimask_output=True` and M = 1
          if `multimask_output=False`), the estimated IoU of each output mask.
        - low_res_masks: [B, 1, H*4, W*4] shape, the best mask in `low_res_multimasks`.
          If `multimask_output=True`, it's the mask with the highest IoU estimate.
          If `multimask_output=False`, it's the same as `low_res_multimasks`.
        - high_res_masks: [B, 1, H*16, W*16] shape, the best mask in `high_res_multimasks`.
          If `multimask_output=True`, it's the mask with the highest IoU estimate.
          If `multimask_output=False`, it's the same as `high_res_multimasks`.
        - obj_ptr: [B, C] shape, the object pointer vector for the output mask, extracted
          based on the output token from the SAM mask decoder.
        """
        B = backbone_features.size(0)
        device = backbone_features.device
        assert backbone_features.size(1) == self.sam_prompt_embed_dim
        assert backbone_features.size(2) == self.sam_image_embedding_size
        assert backbone_features.size(3) == self.sam_image_embedding_size

        # a) Handle point prompts
        if point_inputs is not None:
            sam_point_coords = point_inputs["point_coords"]
            sam_point_labels = point_inputs["point_labels"]
            assert sam_point_coords.size(0) == B and sam_point_labels.size(0) == B
        else:
            # If no points are provide, pad with an empty point (with label -1)
            sam_point_coords = torch.zeros(B, 1, 2, device=device)
            sam_point_labels = -torch.ones(B, 1, dtype=torch.int32, device=device)

        # b) Handle mask prompts
        if mask_inputs is not None:
            # If mask_inputs is provided, downsize it into low-res mask input if needed
            # and feed it as a dense mask prompt into the SAM mask encoder
            assert len(mask_inputs.shape) == 4 and mask_inputs.shape[:2] == (B, 1)
            if mask_inputs.shape[-2:] != self.sam_prompt_encoder.mask_input_size:
                sam_mask_prompt = F.interpolate(
                    mask_inputs.float(),
                    size=self.sam_prompt_encoder.mask_input_size,
                    align_corners=False,
                    mode="bilinear",
                    antialias=True,  # use antialias for downsampling
                )
            else:
                sam_mask_prompt = mask_inputs
        else:
            # Otherwise, simply feed None (and SAM's prompt encoder will add
            # a learned `no_mask_embed` to indicate no mask input in this case).
            sam_mask_prompt = None

        sparse_embeddings, dense_embeddings = self.sam_prompt_encoder(
            points=(sam_point_coords, sam_point_labels),
            boxes=None,
            masks=sam_mask_prompt,
        )
        (
            low_res_multimasks,
            ious,
            sam_output_tokens,
            object_score_logits,
        ) = self.sam_mask_decoder(
            image_embeddings=backbone_features,
            image_pe=self.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
            repeat_image=False,  # the image is already batched
            high_res_features=high_res_features,
        )
        if self.pred_obj_scores:
            is_obj_appearing = object_score_logits > 0

            # Mask used for spatial memories is always a *hard* choice between obj and no obj,
            # consistent with the actual mask prediction
            low_res_multimasks = torch.where(
                is_obj_appearing[:, None, None],
                low_res_multimasks,
                NO_OBJ_SCORE,
            )

        # convert masks from possibly bfloat16 (or float16) to float32
        # (older PyTorch versions before 2.1 don't support `interpolate` on bf16)
        low_res_multimasks = low_res_multimasks.float()
        high_res_multimasks = F.interpolate(
            low_res_multimasks,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

        sam_output_token = sam_output_tokens[:, 0]
        if multimask_output:
            # take the best mask prediction (with the highest IoU estimation)
            best_iou_inds = torch.argmax(ious, dim=-1)
            batch_inds = torch.arange(B, device=device)
            low_res_masks = low_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
            high_res_masks = high_res_multimasks[batch_inds, best_iou_inds].unsqueeze(1)
            if sam_output_tokens.size(1) > 1:
                sam_output_token = sam_output_tokens[batch_inds, best_iou_inds]
        else:
            low_res_masks, high_res_masks = low_res_multimasks, high_res_multimasks

        # Extract object pointer from the SAM output token (with occlusion handling)
        obj_ptr = self.obj_ptr_proj(sam_output_token)
        if self.pred_obj_scores:
            # Allow *soft* no obj ptr, unlike for masks
            if self.soft_no_obj_ptr:
                lambda_is_obj_appearing = object_score_logits.sigmoid()
            else:
                lambda_is_obj_appearing = is_obj_appearing.float()

            if self.fixed_no_obj_ptr:
                obj_ptr = lambda_is_obj_appearing * obj_ptr
            obj_ptr = obj_ptr + (1 - lambda_is_obj_appearing) * self.no_obj_ptr

        return (
            low_res_multimasks,
            high_res_multimasks,
            ious,
            low_res_masks,
            high_res_masks,
            obj_ptr,
            object_score_logits,
        )

    def _use_mask_as_output(self, backbone_features, high_res_features, mask_inputs):
        """
        Directly turn binary `mask_inputs` into a output mask logits without using SAM.
        (same input and output shapes as in _forward_sam_heads above).
        """
        # Use -10/+10 as logits for neg/pos pixels (very close to 0/1 in prob after sigmoid).
        out_scale, out_bias = 20.0, -10.0  # sigmoid(-10.0)=4.5398e-05
        mask_inputs_float = mask_inputs.float()
        high_res_masks = mask_inputs_float * out_scale + out_bias
        low_res_masks = F.interpolate(
            high_res_masks,
            size=(high_res_masks.size(-2) // 4, high_res_masks.size(-1) // 4),
            align_corners=False,
            mode="bilinear",
            antialias=True,  # use antialias for downsampling
        )
        # a dummy IoU prediction of all 1's under mask input
        ious = mask_inputs.new_ones(mask_inputs.size(0), 1).float()
        if not self.use_obj_ptrs_in_encoder:
            # all zeros as a dummy object pointer (of shape [B, C])
            obj_ptr = torch.zeros(
                mask_inputs.size(0), self.hidden_dim, device=mask_inputs.device
            )
        else:
            # produce an object pointer using the SAM decoder from the mask input
            _, _, _, _, _, obj_ptr, _ = self._forward_sam_heads(
                backbone_features=backbone_features,
                mask_inputs=self.mask_downsample(mask_inputs_float),
                high_res_features=high_res_features,
            )
        # In this method, we are treating mask_input as output, e.g. using it directly to create spatial mem;
        # Below, we follow the same design axiom to use mask_input to decide if obj appears or not instead of relying
        # on the object_scores from the SAM decoder.
        is_obj_appearing = torch.any(mask_inputs.flatten(1).float() > 0.0, dim=1)
        is_obj_appearing = is_obj_appearing[..., None]
        lambda_is_obj_appearing = is_obj_appearing.float()
        object_score_logits = out_scale * lambda_is_obj_appearing + out_bias
        if self.pred_obj_scores:
            if self.fixed_no_obj_ptr:
                obj_ptr = lambda_is_obj_appearing * obj_ptr
            obj_ptr = obj_ptr + (1 - lambda_is_obj_appearing) * self.no_obj_ptr

        return (
            low_res_masks,
            high_res_masks,
            ious,
            low_res_masks,
            high_res_masks,
            obj_ptr,
            object_score_logits,
        )

    def forward_image(self, img_batch: torch.Tensor):
        """Get the image feature on the input batch."""
        timer_start = self._start_module_timer(img_batch.device)
        try:
            backbone_out = self.image_encoder(img_batch)
            if self.use_high_res_features_in_sam:
                # Include the precompute path so module timing reflects the real encoder cost.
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
        return backbone_out

    def _prepare_backbone_features(self, backbone_out):
        """Prepare and flatten visual features."""
        backbone_out = backbone_out.copy()
        assert len(backbone_out["backbone_fpn"]) == len(backbone_out["vision_pos_enc"])
        assert len(backbone_out["backbone_fpn"]) >= self.num_feature_levels

        feature_maps = backbone_out["backbone_fpn"][-self.num_feature_levels :]
        vision_pos_embeds = backbone_out["vision_pos_enc"][-self.num_feature_levels :]

        feat_sizes = [(x.shape[-2], x.shape[-1]) for x in vision_pos_embeds]
        # N×C×H×W -> HW×N×C
        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]
        vision_pos_embeds = [x.flatten(2).permute(2, 0, 1) for x in vision_pos_embeds]

        return backbone_out, vision_feats, vision_pos_embeds, feat_sizes

    def _compress_memory_entry(self, prev):
        """按保留下标压缩 memory token。"""
        if prev.get("smr_protected", False):
            return
        keep_idx = prev.get("pending_keep_idx", None)
        if keep_idx is None:
            return
        self._memory_bank_log("[OSMBP] compress non-cond entry")

        feats = prev.get("maskmem_features", None)
        pos_enc = prev.get("maskmem_pos_enc", None)
        if feats is None or pos_enc is None:
            prev["pending_keep_idx"] = None
            prev["smr_state"] = "pruned"
            return

        pos = pos_enc[-1] if isinstance(pos_enc, (list, tuple)) else pos_enc
        feats_seq = feats.flatten(2).permute(2, 0, 1)
        pos_seq = pos.flatten(2).permute(2, 0, 1)
        prev["smr_original_token_count"] = int(feats_seq.shape[0])
        prev["smr_original_bytes"] = int(
            self._profile_tensor_bytes(feats_seq) + self._profile_tensor_bytes(pos_seq)
        )
        keep_idx = keep_idx.to(device=feats_seq.device, dtype=torch.long)
        feats_seq = feats_seq[keep_idx]
        pos_seq = pos_seq[keep_idx]

        prev["maskmem_features_seq"] = feats_seq
        prev["maskmem_pos_seq"] = pos_seq
        prev["smr_pruned_token_count"] = int(feats_seq.shape[0])
        prev["smr_pruned_bytes"] = int(
            self._profile_tensor_bytes(feats_seq) + self._profile_tensor_bytes(pos_seq)
        )
        prev["maskmem_features"] = None
        prev["maskmem_pos_enc"] = None
        prev["pending_keep_idx"] = None
        prev["smr_state"] = "pruned"
        if self.enable_cross_frame_merge:
            cfm_refresh_entry_cache(
                prev,
                storage_device=feats_seq.device,
                bump_repr=True,
                bump_desc=True,
            )

    def _prompt_mask_to_mem_token_idx(self, prompt_mask, mem_h, mem_w):
        """提示掩码 -> 前景 memory token 下标。"""
        if prompt_mask is None:
            return torch.empty(0, dtype=torch.long)
        if not torch.is_tensor(prompt_mask):
            prompt_mask = torch.as_tensor(prompt_mask)

        mask = prompt_mask.float()
        if mask.dim() == 2:
            mask = mask[None, None]
        elif mask.dim() == 3:
            if mask.shape[0] == 1:
                mask = mask[:, None]
            else:
                return torch.empty(0, dtype=torch.long, device=mask.device)
        elif mask.dim() != 4:
            return torch.empty(0, dtype=torch.long, device=mask.device)

        mask = F.interpolate(
            mask,
            size=(int(mem_h), int(mem_w)),
            mode="bilinear",
            align_corners=False,
        )
        token_mask = (mask >= 0.5).flatten(2)[0, 0]
        return torch.nonzero(token_mask, as_tuple=False).flatten().to(dtype=torch.long)

    def _maybe_init_anchor_from_prompt(
        self,
        frame_idx,
        output_dict,
        memory_segments,
        attn_stat,
        inference_state,
        obj_idx,
    ):
        """从最早的目标掩码提示中初始化 anchor。"""
        anchor_mgr = output_dict.get("anchor_mgr", None)
        if anchor_mgr is None or not anchor_mgr.get("enabled", False):
            return
        if anchor_mgr.get("initialized", False):
            return
        if frame_idx <= 0:
            return

        prompt_frame_idx = None
        prompt_mask = None
        prompt_mask_available = False
        prompt_mask_area = 0
        prompt_token_count = 0
        anchor_count_final = 0

        def _finalize_init(disable_reason):
            if disable_reason is not None:
                anchor_mgr["enabled"] = False
                anchor_mgr["disabled_reason"] = disable_reason
            init_record = self._anchor_debug_init_record(
                inference_state=inference_state,
                obj_idx=obj_idx,
                anchor_mgr=anchor_mgr,
                frame_idx_used_for_anchor_init=prompt_frame_idx,
                prompt_mask_available=prompt_mask_available,
                prompt_mask_area=prompt_mask_area,
                prompt_token_count=prompt_token_count,
                anchor_count_final=anchor_count_final,
                anchor_disabled_reason=self._anchor_debug_reason(
                    anchor_mgr, disable_reason
                ),
            )
            anchor_mgr["init_debug_logged"] = True
            self._anchor_debug_emit("init", init_record, print_now=True)

        if inference_state is None or obj_idx is None:
            _finalize_init("missing_inference_state_or_obj_idx")
            return

        # 找到最早的目标掩码提示帧
        (
            prompt_frame_idx,
            prompt_mask,
            prompt_mask_available,
            prompt_mask_area,
            prompt_lookup_reason,
        ) = self._find_anchor_init_prompt_frame(inference_state, obj_idx)
        anchor_mgr["prompt_frame_idx"] = prompt_frame_idx
        if prompt_lookup_reason is not None:
            _finalize_init(prompt_lookup_reason)
            return

        cond_outputs = output_dict.get("cond_frame_outputs", {})
        prompt_out = cond_outputs.get(prompt_frame_idx, None)
        if prompt_out is None:
            _finalize_init("anchor_prompt_memory_missing")
            return
        if prompt_mask is None:
            _finalize_init("no_mask_prompt_for_object")
            return

        prompt_feats = prompt_out.get("maskmem_features", None)
        if prompt_feats is None or prompt_feats.dim() != 4 or prompt_feats.shape[0] != 1:
            _finalize_init("prompt_memory_shape_unsupported")
            return

        prompt_st = prompt_ed = None
        for prev, st, ed, is_cond in memory_segments:
            if not is_cond:
                continue
            if prev is prompt_out or prev.get("frame_idx", None) == prompt_frame_idx:
                prompt_st, prompt_ed = st, ed
                break
        if prompt_st is None or attn_stat is None:
            _finalize_init("prompt_segment_usage_unavailable")
            return

        prompt_usage = attn_stat[prompt_st:prompt_ed].detach()
        if prompt_usage.numel() == 0:
            _finalize_init("empty_prompt_usage")
            return

        mem_h, mem_w = prompt_feats.shape[-2:]
        if not torch.is_tensor(prompt_mask):
            prompt_mask = torch.as_tensor(prompt_mask)
        # 提示前景区域对应的 memory token
        prompt_mask_token_idx = self._prompt_mask_to_mem_token_idx(
            prompt_mask.to(device=prompt_feats.device),
            mem_h,
            mem_w,
        )
        prompt_token_count = int(prompt_mask_token_idx.numel())
        if prompt_mask_token_idx.numel() == 0:
            _finalize_init("empty_prompt_mask_region")
            return

        prompt_mask_token_idx = prompt_mask_token_idx[
            (prompt_mask_token_idx >= 0) & (prompt_mask_token_idx < prompt_usage.shape[0])
        ]
        if prompt_mask_token_idx.numel() == 0:
            _finalize_init("prompt_mask_out_of_memory_range")
            return

        # 根据前景 token 数量确定 anchor 数量
        n_mask = int(prompt_mask_token_idx.numel())
        ka = int(round(float(n_mask) * float(anchor_mgr.get("ratio", self.anchor_ratio))))
        ka = max(int(anchor_mgr.get("min_tokens", self.anchor_min_tokens)), ka)
        ka = min(int(anchor_mgr.get("max_tokens", self.anchor_max_tokens)), ka, n_mask)
        if ka <= 0:
            _finalize_init("invalid_anchor_count")
            return

        prompt_mask_token_idx_runtime = prompt_mask_token_idx.to(
            device=prompt_usage.device, dtype=torch.long, non_blocking=True
        )
        prompt_scores = prompt_usage[prompt_mask_token_idx_runtime]
        _anchor_strategy = str(anchor_mgr.get("selection_strategy", "topk")).strip().lower()
        if ka == n_mask:
            anchor_token_idx_runtime = prompt_mask_token_idx_runtime
        elif _anchor_strategy == "diverse":
            # usage 最高的 token 为种子，继续选择差异最大的 token
            _pseq = prompt_feats.flatten(2).permute(2, 0, 1)
            _ptok = _pseq[:, 0, :].to(dtype=torch.float32)
            if _ptok.device != prompt_mask_token_idx_runtime.device:
                _ptok = _ptok.to(prompt_mask_token_idx_runtime.device, non_blocking=True)
            _cand_feats = _ptok[prompt_mask_token_idx_runtime]
            _local_sel = self._select_diverse_anchor_local(_cand_feats, prompt_scores, ka)
            anchor_token_idx_runtime = prompt_mask_token_idx_runtime[_local_sel]
            try:
                self._log_diverse_anchor_stats(_cand_feats, prompt_scores, _local_sel, ka)
            except Exception:
                pass
        else:
            top_local = torch.topk(prompt_scores, k=ka).indices
            anchor_token_idx_runtime = prompt_mask_token_idx_runtime[top_local]
        anchor_count_final = int(anchor_token_idx_runtime.numel())

        # 固定 anchor 特征，后续帧不再更新
        prompt_seq = prompt_feats.flatten(2).permute(2, 0, 1)
        prompt_tokens = prompt_seq[:, 0, :].to(dtype=torch.float32)
        if prompt_tokens.device != anchor_token_idx_runtime.device:
            prompt_tokens = prompt_tokens.to(
                anchor_token_idx_runtime.device, non_blocking=True
            )
        anchor_tokens = prompt_tokens[anchor_token_idx_runtime].detach()
        if anchor_tokens.device != attn_stat.device:
            anchor_tokens = anchor_tokens.to(attn_stat.device, non_blocking=True)
        if anchor_tokens.dtype != torch.float32:
            anchor_tokens = anchor_tokens.to(dtype=torch.float32)

        anchor_mgr["initialized"] = True
        anchor_mgr["disabled_reason"] = None
        anchor_mgr["prompt_frame_idx"] = prompt_frame_idx
        anchor_mgr["prompt_mem_hw"] = (int(mem_h), int(mem_w))
        anchor_mgr["prompt_mask_token_idx"] = prompt_mask_token_idx.detach().cpu()
        anchor_mgr["anchor_token_idx_in_prompt"] = (
            anchor_token_idx_runtime.detach().cpu()
        )
        anchor_mgr["anchor_tokens"] = anchor_tokens
        _finalize_init(None)

    def _select_diverse_anchor_local(self, cand_feats, cand_scores, ka):
        """以最高 usage token 为种子，执行 k-center anchor 选择。"""
        n = int(cand_feats.shape[0])
        ka = int(min(max(1, int(ka)), n))
        if ka >= n:
            return torch.arange(n, device=cand_feats.device, dtype=torch.long)
        feats = F.normalize(cand_feats.to(dtype=torch.float32), p=2, dim=-1, eps=1e-6)
        seed = int(torch.argmax(cand_scores).item())
        selected = [seed]
        max_sim = (feats @ feats[seed:seed + 1].transpose(0, 1)).squeeze(1)
        for _ in range(ka - 1):
            nxt = int(torch.argmin(max_sim).item())
            selected.append(nxt)
            sim_nxt = (feats @ feats[nxt:nxt + 1].transpose(0, 1)).squeeze(1)
            max_sim = torch.maximum(max_sim, sim_nxt)
        return torch.tensor(selected, device=cand_feats.device, dtype=torch.long)

    def _log_diverse_anchor_stats(self, cand_feats, cand_scores, local_sel, ka):
        feats = F.normalize(cand_feats.to(dtype=torch.float32), p=2, dim=-1, eps=1e-6)
        sel = feats[local_sel]
        if sel.shape[0] >= 2:
            sim = sel @ sel.transpose(0, 1)
            m = int(sel.shape[0])
            off = float((sim.sum() - sim.diag().sum()).item())
            mean_pair_dist = 1.0 - off / float(m * (m - 1))
        else:
            mean_pair_dist = 0.0
        k = int(min(int(ka), int(cand_scores.shape[0])))
        topk_local = torch.topk(cand_scores, k=k).indices
        overlap = len(set(local_sel.tolist()) & set(topk_local.tolist())) / float(max(1, k))
        print(
            f"[ANCHOR][diverse] cand={int(cand_feats.shape[0])} "
            f"final={int(local_sel.numel())} mean_pair_dist={mean_pair_dist:.4f} "
            f"overlap_with_topk={overlap:.3f}",
            flush=True,
        )

    def _compute_similarity_maxcos(self, curr_tokens, ref_tokens):
        curr = self._flatten_similarity_tokens(curr_tokens)
        refs = self._flatten_similarity_tokens(ref_tokens)
        if curr is None or refs is None:
            return None
        if refs.numel() == 0:
            return None
        if curr.numel() == 0:
            return curr.new_zeros((curr.shape[0],), dtype=torch.float32)
        if curr.dtype != torch.float32:
            curr = curr.to(dtype=torch.float32)
        if refs.device != curr.device:
            refs = refs.to(curr.device, non_blocking=True)
        if refs.dtype != torch.float32:
            refs = refs.to(dtype=torch.float32)
        curr = F.normalize(curr, p=2, dim=-1, eps=1e-6)
        refs = F.normalize(refs, p=2, dim=-1, eps=1e-6)
        sim = curr @ refs.transpose(0, 1)
        return sim.max(dim=-1).values

    def _compute_anchor_similarity_maxcos(self, curr_tokens, anchor_tokens):
        """计算每个 token 与 anchor 的最大余弦相似度。"""
        return self._compute_similarity_maxcos(curr_tokens, anchor_tokens)

    def _canonicalize_usage_anchor_fusion_mode(self, fusion_mode):
        mode = "mul" if fusion_mode is None else str(fusion_mode).strip().lower()
        valid_modes = {"mul", "add", "intersect", "union"}
        if mode not in valid_modes:
            raise ValueError(
                f"Unsupported usage_anchor_fusion_mode={fusion_mode!r}; "
                f"expected one of {sorted(valid_modes)}"
            )
        return mode

    def _prepare_usage_anchor_scores(self, usage, s_anchor):
        if usage is None:
            return None, None, "usage_unavailable"
        usage_scores = usage.reshape(-1)
        if s_anchor is None:
            return usage_scores, None, "anchor_score_unavailable"
        anchor_scores = s_anchor.reshape(-1)
        if anchor_scores.numel() != usage_scores.numel():
            return usage_scores, None, "anchor_shape_mismatch"
        if anchor_scores.device != usage_scores.device:
            anchor_scores = anchor_scores.to(usage_scores.device, non_blocking=True)
        if anchor_scores.dtype != usage_scores.dtype:
            anchor_scores = anchor_scores.to(dtype=usage_scores.dtype)
        return usage_scores, anchor_scores, None

    def _select_diversity_complement_keep_idx(
        self,
        latest_seq,
        usage,
        score_for_topk,
        main_keep_idx,
    ):
        total_tokens = int(usage.shape[0]) if usage is not None else 0
        debug_info = {
            "total_token_count": total_tokens,
            "main_keep_k": int(main_keep_idx.numel()) if main_keep_idx is not None else 0,
            "comp_keep_k_target": 0,
            "remain_token_count": 0,
            "candidate_token_count": 0,
            "comp_selected_count": 0,
            "diversity_score_mean": None,
            "diversity_score_min": None,
            "diversity_score_max": None,
            "risk_gate_enabled": bool(self.diversity_risk_gate),
            "risk_triggered": False,
            "risk_score_mean": None,
            "skip_reason": None,
        }
        if not self.enable_diversity_bank:
            debug_info["skip_reason"] = "diversity_disabled"
            return None, debug_info
        if usage is None or score_for_topk is None or main_keep_idx is None:
            debug_info["skip_reason"] = "missing_inputs"
            return None, debug_info
        if main_keep_idx.numel() == 0:
            debug_info["skip_reason"] = "empty_main_keep"
            return None, debug_info

        remain_mask = torch.ones(total_tokens, dtype=torch.bool, device=usage.device)
        remain_mask[main_keep_idx] = False
        remain_idx = torch.nonzero(remain_mask, as_tuple=False).flatten()
        debug_info["remain_token_count"] = int(remain_idx.numel())
        if remain_idx.numel() == 0:
            debug_info["skip_reason"] = "no_remaining_tokens"
            return None, debug_info

        comp_keep_k = int(float(total_tokens) * float(self.diversity_keep_ratio))
        comp_keep_k = max(int(self.diversity_min_tokens), comp_keep_k)
        comp_keep_k = min(int(self.diversity_max_tokens), comp_keep_k, int(remain_idx.numel()))
        debug_info["comp_keep_k_target"] = int(max(0, comp_keep_k))
        if comp_keep_k <= 0:
            debug_info["skip_reason"] = "comp_keep_k_zero"
            return None, debug_info

        if self.diversity_risk_gate:
            main_scores = score_for_topk[main_keep_idx]
            if main_scores.numel() > 0:
                debug_info["risk_score_mean"] = float(main_scores.float().mean().item())
                debug_info["risk_triggered"] = (
                    float(debug_info["risk_score_mean"]) < float(self.diversity_risk_thr)
                )
            if not debug_info["risk_triggered"]:
                debug_info["skip_reason"] = "risk_gate_blocked"
                return None, debug_info

        candidate_mask = usage[remain_idx] >= float(self.diversity_usage_min)
        candidate_idx = remain_idx[candidate_mask]
        debug_info["candidate_token_count"] = int(candidate_idx.numel())
        if candidate_idx.numel() == 0:
            debug_info["skip_reason"] = "no_candidates_after_usage_filter"
            return None, debug_info

        comp_keep_k = min(comp_keep_k, int(candidate_idx.numel()))
        debug_info["comp_keep_k_target"] = int(max(0, comp_keep_k))
        if comp_keep_k <= 0:
            debug_info["skip_reason"] = "comp_keep_k_zero_after_filter"
            return None, debug_info

        token_seq = self._flatten_similarity_tokens(latest_seq)
        if token_seq is None:
            debug_info["skip_reason"] = "current_memory_tokens_unavailable"
            return None, debug_info
        main_tokens = token_seq[main_keep_idx]
        candidate_tokens = token_seq[candidate_idx]
        sim_to_main = self._compute_similarity_maxcos(candidate_tokens, main_tokens)
        if sim_to_main is None:
            debug_info["skip_reason"] = "diversity_similarity_unavailable"
            return None, debug_info

        diversity_scores = 1.0 - sim_to_main
        if diversity_scores.numel() > 0:
            diversity_scores_f = diversity_scores.float()
            debug_info["diversity_score_mean"] = float(diversity_scores_f.mean().item())
            debug_info["diversity_score_min"] = float(diversity_scores_f.min().item())
            debug_info["diversity_score_max"] = float(diversity_scores_f.max().item())

        if comp_keep_k >= int(candidate_idx.numel()):
            comp_keep_idx = candidate_idx
        else:
            top_local = torch.topk(diversity_scores, k=comp_keep_k).indices
            comp_keep_idx = candidate_idx[top_local]
        debug_info["comp_selected_count"] = int(comp_keep_idx.numel())
        return comp_keep_idx, debug_info

    def _fuse_usage_anchor(self, usage, s_anchor, anchor_lambda=None, fusion_mode=None):
        """融合 usage 与 anchor 分数，再执行一次 Top-K。"""
        usage_scores, anchor_scores, _ = self._prepare_usage_anchor_scores(usage, s_anchor)
        if usage_scores is None or usage_scores.numel() == 0 or anchor_scores is None:
            return usage_scores
        if anchor_lambda is None:
            anchor_lambda = self.anchor_lambda
        fusion_mode = self._canonicalize_usage_anchor_fusion_mode(
            fusion_mode
            if fusion_mode is not None
            else getattr(self, "usage_anchor_fusion_mode", "mul")
        )
        # 两类分数分别归一化
        usage_norm = usage_scores / (usage_scores.max() + 1e-6)
        anchor_norm = torch.clamp((anchor_scores + 1.0) * 0.5, 0.0, 1.0)
        if fusion_mode == "mul":
            # 主线使用乘法增强
            return usage_norm * (1.0 + float(anchor_lambda) * anchor_norm)
        if fusion_mode == "add":
            return usage_norm + anchor_norm
        if fusion_mode == "intersect":
            return torch.minimum(usage_norm, anchor_norm)
        if fusion_mode == "union":
            return torch.maximum(usage_norm, anchor_norm)
        raise ValueError(f"Unsupported usage_anchor_fusion_mode={fusion_mode!r}")

    def _try_push_insurance_memory(
        self, prev, inference_state=None, obj_idx=None, fallback_frame_idx=None
    ):
        if not self.enable_insurance_bank:
            return
        if inference_state is None or obj_idx is None:
            return
        if prev.get("smr_protected", False):
            return
        insurance_bank = inference_state.get("insurance_mem_bank", None)
        if insurance_bank is None:
            return

        occlusion_score = prev.get("occlusion_score", None)
        if occlusion_score is None:
            return
        if torch.is_tensor(occlusion_score):
            if occlusion_score.numel() == 0:
                return
            occlusion_score = float(occlusion_score.detach().float().reshape(-1)[0].item())
        else:
            occlusion_score = float(occlusion_score)
        if occlusion_score <= self.insurance_occl_thr:
            return

        # 高可靠 memory 写入定长保险队列
        bank = insurance_bank.setdefault(
            obj_idx, deque(maxlen=self.insurance_max_frames)
        )
        storage_device = inference_state.get(
            "storage_device", inference_state.get("device", self.device)
        )
        mem_seq = prev.get("maskmem_features_seq", None)
        pos_seq = prev.get("maskmem_pos_seq", None)

        if mem_seq is None or pos_seq is None:
            feats = prev.get("maskmem_features", None)
            pos_enc = prev.get("maskmem_pos_enc", None)
            keep_idx = prev.get("pending_keep_idx", None)
            if feats is None or pos_enc is None or keep_idx is None:
                return
            pos = pos_enc[-1] if isinstance(pos_enc, (list, tuple)) else pos_enc
            feats_flat = feats.flatten(2).permute(2, 0, 1)
            pos_flat = pos.flatten(2).permute(2, 0, 1)
            keep_idx = keep_idx.to(device=feats_flat.device, dtype=torch.long)
            mem_seq = feats_flat[keep_idx]
            pos_seq = pos_flat[keep_idx]

        bank.append(
            {
                "mem_seq": mem_seq.detach().to(storage_device, non_blocking=True),
                "pos_seq": pos_seq.detach().to(storage_device, non_blocking=True),
            }
        )
        pushed_frame_idx = prev.get("frame_idx", fallback_frame_idx)
        self._memory_bank_log(
            f"[Insurance] frame {pushed_frame_idx} pushed, bank size={len(bank)}"
        )
        self._insurance_debug_emit(
            "push",
            {
                "frame_idx": int(pushed_frame_idx)
                if pushed_frame_idx is not None
                else None,
                "obj_idx": int(obj_idx),
                "obj_id": self._anchor_debug_lookup_obj_id(inference_state, obj_idx),
                "bank_size": int(len(bank)),
                "occlusion_score": float(occlusion_score),
                "insurance_occl_thr": float(self.insurance_occl_thr),
                "smr_protected": bool(prev.get("smr_protected", False)),
                "tokens_pushed": int(mem_seq.shape[0]),
            },
        )

    def _prepare_memory_conditioned_features(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        output_dict,
        num_frames,
        track_in_reverse=False,  # tracking in reverse time order (for demo usage)
        inference_state=None,
        obj_idx=None,
    ):
        """Fuse the current frame's visual feature map with previous memory."""
        B = current_vision_feats[-1].size(1)  # batch size on this frame
        C = self.hidden_dim
        H, W = feat_sizes[-1]  # top-level (lowest-resolution) feature size
        device = current_vision_feats[-1].device
        anchor_mgr = None
        if inference_state is not None and obj_idx is not None:
            anchor_mgr = output_dict.get("anchor_mgr", None)
            if anchor_mgr is None:
                anchor_mgr = {
                    "enabled": bool(self.anchor_enabled),
                    "enabled_requested": bool(self.anchor_enabled),
                    "initialized": False,
                    "disabled_reason": None if self.anchor_enabled else "anchor_disabled_config",
                    "prompt_frame_idx": None,
                    "prompt_mem_hw": None,
                    "prompt_mask_token_idx": None,
                    "anchor_token_idx_in_prompt": None,
                    "anchor_tokens": None,
                    "ratio": float(self.anchor_ratio),
                    "min_tokens": int(self.anchor_min_tokens),
                    "max_tokens": int(self.anchor_max_tokens),
                    "lambda": float(self.anchor_lambda),
                    "selection_strategy": str(self.anchor_selection_strategy),
                    "init_debug_logged": False,
                }
                output_dict["anchor_mgr"] = anchor_mgr
            anchor_mgr["enabled_requested"] = bool(self.anchor_enabled)
            if not self.anchor_enabled:
                anchor_mgr["enabled"] = False
                anchor_mgr["disabled_reason"] = "anchor_disabled_config"
            if (
                self._anchor_debug_is_enabled()
                and (not anchor_mgr.get("enabled_requested", False))
                and (not anchor_mgr.get("init_debug_logged", False))
            ):
                init_record = self._anchor_debug_init_record(
                    inference_state=inference_state,
                    obj_idx=obj_idx,
                    anchor_mgr=anchor_mgr,
                    frame_idx_used_for_anchor_init=anchor_mgr.get("prompt_frame_idx", None),
                    prompt_mask_available=False,
                    prompt_mask_area=0,
                    prompt_token_count=0,
                    anchor_count_final=0,
                    anchor_disabled_reason=self._anchor_debug_reason(anchor_mgr),
                )
                anchor_mgr["init_debug_logged"] = True
                self._anchor_debug_emit("init", init_record, print_now=True)
        # The case of `self.num_maskmem == 0` below is primarily used for reproducing SAM on images.
        # In this case, we skip the fusion with any memory.
        if self.num_maskmem == 0:  # Disable memory and skip fusion
            pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(B, C, H, W)
            return pix_feat

        num_obj_ptr_tokens = 0
        memory_segments = []
        cfm_enabled_this_frame = False
        cfm_attention_layout_state = None
        tpos_sign_mul = -1 if track_in_reverse else 1
        module_memory_path_timer = self._start_module_timer(device)
        memory_input_build_timer = self._start_module_timer(device)
        memory_profile = {
            "cond_tokens_before": 0,
            "cond_bytes_before": 0,
            "cond_tokens_after": 0,
            "cond_bytes_after": 0,
            "noncond_tokens_before": 0,
            "noncond_bytes_before": 0,
            "noncond_tokens_after": 0,
            "noncond_bytes_after": 0,
            "merged_old_tail_tokens": 0,
            "merged_old_tail_bytes": 0,
            "insurance_tokens": 0,
            "insurance_bytes": 0,
            "obj_ptr_tokens": 0,
            "obj_ptr_bytes": 0,
        }
        # Step 1: condition the visual features of the current frame on previous memories
        if not is_init_cond_frame:
            # Retrieve the memories encoded with the maskmem backbone
            to_cat_memory, to_cat_memory_pos_embed = [], []
            mem_cursor = 0
            # Add conditioning frames's output first (all cond frames have t_pos=0 for
            # when getting temporal positional embedding below)
            assert len(output_dict["cond_frame_outputs"]) > 0
            # Select a maximum number of temporally closest cond frames for cross attention
            cond_outputs = output_dict["cond_frame_outputs"]
            selected_cond_outputs, unselected_cond_outputs = select_closest_cond_frames(
                frame_idx, cond_outputs, self.max_cond_frames_in_attn
            )
            all_cond_frame_ids = sorted(int(t) for t in cond_outputs.keys())
            selected_cond_frame_ids = sorted(int(t) for t in selected_cond_outputs.keys())
            unselected_cond_frame_ids = sorted(
                int(t) for t in unselected_cond_outputs.keys()
            )
            cond_t_pos_and_prevs = [
                (0, out, True) for out in selected_cond_outputs.values()
            ]
            non_cond_t_pos_and_prevs = []
            # Add last (self.num_maskmem - 1) frames before current frame for non-conditioning memory
            # the earliest one has t_pos=1 and the latest one has t_pos=self.num_maskmem-1
            # We also allow taking the memory frame non-consecutively (with stride>1), in which case
            # we take (self.num_maskmem - 2) frames among every stride-th frames plus the last frame.
            stride = 1 if self.training else self.memory_temporal_stride_for_eval
            for t_pos in range(1, self.num_maskmem):
                t_rel = self.num_maskmem - t_pos  # how many frames before current frame
                if t_rel == 1:
                    # for t_rel == 1, we take the last frame (regardless of r)
                    if not track_in_reverse:
                        # the frame immediately before this frame (i.e. frame_idx - 1)
                        prev_frame_idx = frame_idx - t_rel
                    else:
                        # the frame immediately after this frame (i.e. frame_idx + 1)
                        prev_frame_idx = frame_idx + t_rel
                else:
                    # for t_rel >= 2, we take the memory frame from every r-th frames
                    if not track_in_reverse:
                        # first find the nearest frame among every r-th frames before this frame
                        # for r=1, this would be (frame_idx - 2)
                        prev_frame_idx = ((frame_idx - 2) // stride) * stride
                        # then seek further among every r-th frames
                        prev_frame_idx = prev_frame_idx - (t_rel - 2) * stride
                    else:
                        # first find the nearest frame among every r-th frames after this frame
                        # for r=1, this would be (frame_idx + 2)
                        prev_frame_idx = -(-(frame_idx + 2) // stride) * stride
                        # then seek further among every r-th frames
                        prev_frame_idx = prev_frame_idx + (t_rel - 2) * stride
                out = output_dict["non_cond_frame_outputs"].get(prev_frame_idx, None)
                if out is None:
                    # If an unselected conditioning frame is among the last (self.num_maskmem - 1)
                    # frames, we still attend to it as if it's a non-conditioning frame.
                    out = unselected_cond_outputs.get(prev_frame_idx, None)
                if out is not None and out.get("frame_idx", None) is None:
                    out["frame_idx"] = prev_frame_idx
                non_cond_t_pos_and_prevs.append((t_pos, out, False))

            materialized_cache = {}
            non_cond_outputs = output_dict["non_cond_frame_outputs"]
            for _, prev, is_cond in cond_t_pos_and_prevs + non_cond_t_pos_and_prevs:
                profile = self._profile_memory_entry(prev)
                if is_cond:
                    memory_profile["cond_tokens_before"] += int(profile["actual_tokens"])
                    memory_profile["cond_bytes_before"] += int(profile["actual_bytes"])
                else:
                    memory_profile["noncond_tokens_before"] += int(profile["full_tokens"])
                    memory_profile["noncond_bytes_before"] += int(profile["full_bytes"])

            def _cacheable_non_cond_frame_idx(prev, is_cond):
                if is_cond or prev is None:
                    return None
                frame_idx_local = prev.get("frame_idx", None)
                try:
                    frame_idx_local = int(frame_idx_local)
                except (TypeError, ValueError):
                    return None
                if non_cond_outputs.get(frame_idx_local, None) is not prev:
                    return None
                return frame_idx_local

            def _append_materialized_memory(
                t_pos,
                prev,
                is_cond,
                feats_seq,
                pos_seq,
                profile_kind=None,
            ):
                nonlocal mem_cursor
                k_local = feats_seq.shape[0]
                if k_local == 0:
                    return
                token_bytes = self._profile_tensor_bytes(feats_seq) + self._profile_tensor_bytes(pos_seq)
                if profile_kind is None:
                    profile_kind = "cond" if is_cond else "noncond"
                if profile_kind == "cond":
                    memory_profile["cond_tokens_after"] += int(k_local)
                    memory_profile["cond_bytes_after"] += int(token_bytes)
                elif profile_kind == "noncond":
                    memory_profile["noncond_tokens_after"] += int(k_local)
                    memory_profile["noncond_bytes_after"] += int(token_bytes)
                elif profile_kind == "merged_old_tail":
                    memory_profile["merged_old_tail_tokens"] += int(k_local)
                    memory_profile["merged_old_tail_bytes"] += int(token_bytes)
                to_cat_memory.append(feats_seq)
                # Temporal positional encoding
                maskmem_enc = (
                    pos_seq + self.maskmem_tpos_enc[self.num_maskmem - t_pos - 1]
                )
                to_cat_memory_pos_embed.append(maskmem_enc)
                memory_segments.append((prev, mem_cursor, mem_cursor + k_local, is_cond))
                mem_cursor += k_local

            def _append_prev_memory(t_pos, prev, is_cond, profile_kind=None):
                if prev is None:
                    return  # skip padding frames
                feats_seq = None
                pos_seq = None
                cache_frame_idx = _cacheable_non_cond_frame_idx(prev, is_cond)
                if cache_frame_idx is not None:
                    cached_pair = materialized_cache.get(cache_frame_idx, None)
                    if cached_pair is not None:
                        feats_seq, pos_seq = cached_pair
                if feats_seq is None or pos_seq is None:
                    fetch_timer = self._start_module_timer(device)
                    feats_seq, pos_seq = self._materialize_memory_entry(
                        prev, device, is_cond=is_cond
                    )
                    fetch_duration = self._finish_module_timer(
                        "memory_fetch_sec", fetch_timer, device
                    )
                    self._add_module_timing_value(
                        "memory_cpu_gpu_transfer_sec", fetch_duration
                    )
                    if (
                        cache_frame_idx is not None
                        and feats_seq is not None
                        and pos_seq is not None
                    ):
                        materialized_cache[cache_frame_idx] = (feats_seq, pos_seq)
                if feats_seq is None or pos_seq is None:
                    return
                _append_materialized_memory(
                    t_pos,
                    prev,
                    is_cond,
                    feats_seq,
                    pos_seq,
                    profile_kind=profile_kind,
                )

            for t_pos, prev, is_cond in cond_t_pos_and_prevs:
                _append_prev_memory(t_pos, prev, is_cond)

            bank = None
            if inference_state is not None and obj_idx is not None:
                bank = inference_state.get("insurance_mem_bank", {}).get(obj_idx, None)
            if self.enable_insurance_bank and bank is not None and len(bank) > 0:
                # 保险 memory 直接加入 MA 输入
                insurance_read_count = 0
                insurance_tokens_appended = 0
                for item in bank:
                    mem_seq = item.get("mem_seq", None)
                    pos_seq = item.get("pos_seq", None)
                    if mem_seq is None or pos_seq is None:
                        continue
                    fetch_timer = self._start_module_timer(device)
                    mem_seq = mem_seq.to(device, non_blocking=True)
                    pos_seq = pos_seq.to(device, non_blocking=True)
                    fetch_duration = self._finish_module_timer(
                        "memory_fetch_sec", fetch_timer, device
                    )
                    self._add_module_timing_value(
                        "memory_cpu_gpu_transfer_sec", fetch_duration
                    )
                    k_ins = mem_seq.shape[0]
                    if k_ins == 0:
                        continue
                    token_bytes = self._profile_tensor_bytes(mem_seq) + self._profile_tensor_bytes(pos_seq)
                    memory_profile["insurance_tokens"] += int(k_ins)
                    memory_profile["insurance_bytes"] += int(token_bytes)
                    to_cat_memory.append(mem_seq)
                    to_cat_memory_pos_embed.append(pos_seq)
                    mem_cursor += k_ins
                    insurance_read_count += 1
                    insurance_tokens_appended += int(k_ins)
                if insurance_read_count > 0:
                    self._insurance_debug_emit(
                        "use",
                        {
                            "frame_idx": int(frame_idx),
                            "obj_idx": int(obj_idx) if obj_idx is not None else None,
                            "obj_id": self._anchor_debug_lookup_obj_id(
                                inference_state, obj_idx
                            ),
                            "bank_size": int(len(bank)),
                            "read_count": int(insurance_read_count),
                            "tokens_appended": int(insurance_tokens_appended),
                        },
                    )

            ema_history_appended = False
            ema_history_keep_raw_prev_id = None
            ema_history_source_frame_idx = None
            ema_history_skeleton_frame_idx = None
            if self._ema_history_is_enabled() and bool(
                getattr(self, "ema_history_replace_old_tail_in_attn", True)
            ):
                ema_state = self._ema_history_state(output_dict)
                ema_mode = self._ema_history_mode()
                ema_token = ema_state.get("token", None)

                non_cond_available = [
                    (t_pos, prev)
                    for t_pos, prev, is_cond in non_cond_t_pos_and_prevs
                    if prev is not None and not is_cond
                ]
                target_tuple = None
                raw_latest_tuple = None
                if len(non_cond_available) > 0:
                    # 最新帧原样保留，次新帧作为融合骨架
                    raw_latest_tuple = non_cond_available[-1]
                    if ema_mode == "fuse_into_latest_old_tail":
                        if len(non_cond_available) >= 2:
                            target_tuple = non_cond_available[-2]
                    elif torch.is_tensor(ema_token):
                        target_tuple = raw_latest_tuple

                if target_tuple is not None:
                    target_t_pos, target_prev = target_tuple
                    target_cache_idx = _cacheable_non_cond_frame_idx(
                        target_prev, False
                    )
                    target_feats_seq = None
                    target_pos_seq = None
                    if target_cache_idx is not None:
                        cached_pair = materialized_cache.get(target_cache_idx, None)
                        if cached_pair is not None:
                            target_feats_seq, target_pos_seq = cached_pair
                    if target_feats_seq is None or target_pos_seq is None:
                        fetch_timer = self._start_module_timer(device)
                        target_feats_seq, target_pos_seq = (
                            self._materialize_memory_entry(
                                target_prev, device, is_cond=False
                            )
                        )
                        fetch_duration = self._finish_module_timer(
                            "memory_fetch_sec", fetch_timer, device
                        )
                        self._add_module_timing_value(
                            "memory_cpu_gpu_transfer_sec", fetch_duration
                        )
                        if (
                            target_cache_idx is not None
                            and target_feats_seq is not None
                            and target_pos_seq is not None
                        ):
                            materialized_cache[target_cache_idx] = (
                                target_feats_seq,
                                target_pos_seq,
                            )
                    if (
                        target_feats_seq is not None
                        and target_pos_seq is not None
                        and target_pos_seq.shape[0] > 0
                    ):
                        q = 1.0
                        gate_info = {
                            "q_score": 1.0,
                            "q_area": 1.0,
                            "score_source": "not_used",
                            "area_gate_enabled": False,
                        }
                        if ema_mode == "fuse_into_latest_old_tail":
                            # 可靠性门控控制当前骨架的融合权重
                            q, gate_info = self._ema_history_reliability(
                                target_prev, ema_state
                            )
                            rho_latest = float(
                                getattr(self, "ema_history_fuse_rho_latest", 0.7)
                            )
                            alpha_latest = min(max(rho_latest * float(q), 0.0), 1.0)
                            if torch.is_tensor(ema_token):
                                ema_token = ema_token.to(
                                    device, non_blocking=True
                                ).to(dtype=target_feats_seq.dtype)
                                if ema_token.ndim == 2:
                                    ema_token = ema_token.unsqueeze(0)
                                if (
                                    ema_token.ndim == 3
                                    and ema_token.shape[1] == target_feats_seq.shape[1]
                                    and ema_token.shape[2] == target_feats_seq.shape[2]
                                ):
                                    # 全局 history token 广播到骨架的每个 token
                                    ema_seq = ema_token.expand(
                                        target_pos_seq.shape[0], -1, -1
                                    )
                                    appended_seq = (
                                        alpha_latest * target_feats_seq
                                        + (1.0 - alpha_latest) * ema_seq
                                    )
                                else:
                                    appended_seq = target_feats_seq
                                    alpha_latest = 1.0
                            else:
                                appended_seq = target_feats_seq
                                alpha_latest = 1.0
                            event_name = "read_fuse_into_latest_old_tail"
                            append_t_pos = int(target_t_pos)
                        else:
                            rho_latest = None
                            alpha_latest = None
                            ema_token = ema_token.to(device, non_blocking=True).to(
                                dtype=target_feats_seq.dtype
                            )
                            if ema_token.ndim == 2:
                                ema_token = ema_token.unsqueeze(0)
                            if (
                                ema_token.ndim == 3
                                and ema_token.shape[1] == target_feats_seq.shape[1]
                                and ema_token.shape[2] == target_feats_seq.shape[2]
                            ):
                                appended_seq = ema_token.expand(
                                    target_pos_seq.shape[0], -1, -1
                                )
                            else:
                                appended_seq = None
                            event_name = "read_global_broadcast"
                            append_t_pos = max(1, int(target_t_pos) - 1)

                        if appended_seq is not None:
                            _append_materialized_memory(
                                append_t_pos,
                                target_prev,
                                False,
                                appended_seq,
                                target_pos_seq,
                                profile_kind="merged_old_tail",
                            )
                            ema_history_appended = True
                            if raw_latest_tuple is not None:
                                ema_history_keep_raw_prev_id = id(raw_latest_tuple[1])
                            resident_pruned_frame_ids = []
                            resident_pruned_bytes = 0
                            if (
                                ema_mode == "fuse_into_latest_old_tail"
                                and bool(getattr(self, "ema_history_resident_prune", False))
                            ):
                                non_cond_outputs_for_prune = output_dict.get(
                                    "non_cond_frame_outputs", {}
                                )
                                keep_prev_ids = {id(target_prev)}
                                if raw_latest_tuple is not None and raw_latest_tuple[1] is not None:
                                    keep_prev_ids.add(id(raw_latest_tuple[1]))
                                for prune_key, prune_prev in list(
                                    non_cond_outputs_for_prune.items()
                                ):
                                    if prune_prev is None or id(prune_prev) in keep_prev_ids:
                                        continue
                                    try:
                                        prune_key_i = int(prune_key)
                                    except Exception:
                                        prune_key_i = prune_key

                                    # 释放旧视觉 memory，保留 frame_idx 和 obj_ptr
                                    full_bytes = self._profile_nested_tensor_bytes(
                                        prune_prev
                                    )
                                    obj_ptr = prune_prev.get("obj_ptr", None)
                                    if torch.is_tensor(obj_ptr):
                                        slim_prev = {
                                            "frame_idx": prune_prev.get(
                                                "frame_idx", prune_key_i
                                            ),
                                            "obj_ptr": obj_ptr,
                                            "ema_resident_visual_pruned": True,
                                        }
                                        non_cond_outputs_for_prune[prune_key] = slim_prev
                                        slim_bytes = self._profile_nested_tensor_bytes(
                                            slim_prev
                                        )
                                        resident_pruned_bytes += max(
                                            0, int(full_bytes) - int(slim_bytes)
                                        )
                                    else:
                                        non_cond_outputs_for_prune.pop(prune_key, None)
                                        resident_pruned_bytes += int(full_bytes)
                                    resident_pruned_frame_ids.append(prune_key_i)
                                    if isinstance(prune_key_i, int):
                                        materialized_cache.pop(prune_key_i, None)
                                if resident_pruned_frame_ids:
                                    ema_state["resident_pruned_frames"] = int(
                                        ema_state.get("resident_pruned_frames", 0)
                                    ) + len(resident_pruned_frame_ids)
                                    ema_state["resident_pruned_bytes"] = int(
                                        ema_state.get("resident_pruned_bytes", 0)
                                    ) + int(resident_pruned_bytes)
                                    self._add_module_timing_value(
                                        "ema_history_resident_pruned_frames",
                                        float(len(resident_pruned_frame_ids)),
                                    )
                                    self._add_module_timing_value(
                                        "ema_history_resident_pruned_bytes",
                                        float(resident_pruned_bytes),
                                    )
                            if target_prev.get("frame_idx", None) is not None:
                                ema_history_skeleton_frame_idx = int(
                                    target_prev["frame_idx"]
                                )
                            if ema_state.get("last_absorbed_frame_idx", None) is not None:
                                ema_history_source_frame_idx = int(
                                    ema_state["last_absorbed_frame_idx"]
                                )
                            if ema_mode == "fuse_into_latest_old_tail":
                                # 融合结果求均值，作为下一帧 history
                                new_history_token = (
                                    appended_seq.detach().float().mean(dim=0, keepdim=True)
                                )
                                storage_device = (
                                    inference_state.get("storage_device", None)
                                    if inference_state is not None
                                    else None
                                )
                                if storage_device is not None:
                                    new_history_token = new_history_token.to(
                                        storage_device, non_blocking=True
                                    )
                                ema_state["token"] = new_history_token.detach()
                                ema_state["last_absorbed_frame_idx"] = (
                                    ema_history_skeleton_frame_idx
                                )
                                area = self._ema_history_mask_area(target_prev)
                                if area is not None:
                                    ema_state["last_area"] = float(area)
                                ema_state["update_count"] = int(
                                    ema_state.get("update_count", 0)
                                ) + 1
                                ema_state["q_sum"] = float(
                                    ema_state.get("q_sum", 0.0)
                                ) + float(q)
                                self._add_module_timing_value(
                                    "ema_history_updates", 1.0
                                )
                                self._add_module_timing_value(
                                    "ema_history_q_sum", float(q)
                                )
                            token_bytes = self._profile_tensor_bytes(
                                appended_seq
                            ) + self._profile_tensor_bytes(target_pos_seq)
                            self._add_module_timing_value(
                                "ema_history_tokens", float(appended_seq.shape[0])
                            )
                            self._add_module_timing_value(
                                "ema_history_bytes", float(token_bytes)
                            )
                            self._ema_history_debug_emit(
                                {
                                    "event": event_name,
                                    "frame_idx": int(frame_idx),
                                    "mode": str(ema_mode),
                                    "skeleton_frame_idx": ema_history_skeleton_frame_idx,
                                    "history_last_absorbed_frame_idx": ema_history_source_frame_idx,
                                    "raw_latest_frame_idx": None
                                    if raw_latest_tuple is None
                                    or raw_latest_tuple[1].get("frame_idx", None) is None
                                    else int(raw_latest_tuple[1]["frame_idx"]),
                                    "tokens": int(appended_seq.shape[0]),
                                    "t_pos": int(append_t_pos),
                                    "skeleton_t_pos": int(target_t_pos),
                                    "rho_latest": None
                                    if rho_latest is None
                                    else float(rho_latest),
                                    "alpha_latest": None
                                    if alpha_latest is None
                                    else float(alpha_latest),
                                    "history_update_source": "fused_read_segment"
                                    if ema_mode == "fuse_into_latest_old_tail"
                                    else "frame_write",
                                    "resident_prune_enabled": bool(
                                        getattr(self, "ema_history_resident_prune", False)
                                    ),
                                    "resident_pruned_frame_ids": list(
                                        resident_pruned_frame_ids
                                    ),
                                    "resident_pruned_bytes": int(resident_pruned_bytes),
                                    **gate_info,
                                }
                            )

            cfm_emitted_segments = []
            cfm_skip_frame_ids = set()
            if self._cfm_runtime_is_enabled():
                recent_prev_count = max(self.num_maskmem - 1, 0)
                storage_device = (
                    inference_state.get("storage_device", None)
                    if inference_state is not None
                    else None
                )
                recent_refs = cfm_collect_contiguous_recent_non_cond(
                    output_dict,
                    frame_idx=frame_idx,
                    recent_prev_count=recent_prev_count,
                    track_in_reverse=track_in_reverse,
                )
                recent_entries = []
                for ref in recent_refs:
                    fetch_timer = self._start_module_timer(device)
                    feats_seq, pos_seq = self._materialize_memory_entry(
                        ref.prev, device, is_cond=False
                    )
                    fetch_duration = self._finish_module_timer(
                        "memory_fetch_sec", fetch_timer, device
                    )
                    self._add_module_timing_value(
                        "memory_cpu_gpu_transfer_sec", fetch_duration
                    )
                    if feats_seq is None or pos_seq is None:
                        continue
                    materialized_cache[int(ref.frame_idx)] = (feats_seq, pos_seq)
                    recent_entries.append(
                        cfm_make_recent_entry(
                            ref,
                            feats_seq,
                            pos_seq,
                            storage_device=storage_device,
                        )
                    )
                if len(recent_entries) > 0:
                    latest_recent_frame_id = int(recent_entries[-1].frame_idx)
                    blocked_frame_ids = sorted(
                        set(all_cond_frame_ids) | {latest_recent_frame_id}
                    )
                    cfm_enabled_this_frame = True
                    cfm_emitted_segments, cfm_debug_info = cfm_build_emitted_segments(
                        output_dict,
                        recent_entries,
                        blocked_frame_ids=blocked_frame_ids,
                        group_strategy=self.cfm_group_strategy,
                        tau_frame=self.cfm_tau_frame,
                        k_max=self.cfm_k_max,
                        group_size_max=self.cfm_group_size_max,
                        use_cache=self.cfm_use_cache,
                        direct_merge_all_old_tail=self.cfm_direct_merge_all_old_tail,
                        use_facility_location=self.cfm_use_facility_location,
                        dest_ratio=self.cfm_dest_ratio,
                        tau_merge=self.cfm_tau_merge,
                        rho_newest=self.cfm_rho_newest,
                        storage_device=storage_device,
                        device=device,
                        merge_reducer=self.cfm_merge_reducer,
                    )
                    cfm_skip_frame_ids = {
                        int(entry.frame_idx) for entry in recent_entries
                    }
                    if self._cfm_debug_is_enabled():
                        cfm_record = {
                            "video_name": ""
                            if inference_state is None
                            else str(inference_state.get("video_name", "") or ""),
                            "frame_idx": int(frame_idx),
                            "obj_idx": int(obj_idx) if obj_idx is not None else None,
                            "obj_id": self._anchor_debug_lookup_obj_id(
                                inference_state, obj_idx
                            ),
                            "recent_prev_count": int(recent_prev_count),
                            "all_cond_frame_ids": all_cond_frame_ids,
                            "selected_cond_frame_ids": selected_cond_frame_ids,
                            "unselected_cond_frame_ids": unselected_cond_frame_ids,
                            "recent_frame_ids": cfm_debug_info.get("recent_frame_ids", []),
                            "latest_frame_id": cfm_debug_info.get("latest_frame_id", None),
                            "old_tail_frame_ids": cfm_debug_info.get(
                                "old_tail_frame_ids", []
                            ),
                            "old_tail_count": int(
                                cfm_debug_info.get("old_tail_count", 0)
                            ),
                            "old_tail_pairwise_sims": cfm_debug_info.get(
                                "old_tail_pairwise_sims", []
                            ),
                            "old_tail_pairwise_sim_count": int(
                                cfm_debug_info.get("old_tail_pairwise_sim_count", 0)
                            ),
                            "old_tail_pairwise_sim_mean": cfm_debug_info.get(
                                "old_tail_pairwise_sim_mean", None
                            ),
                            "old_tail_pairwise_sim_min": cfm_debug_info.get(
                                "old_tail_pairwise_sim_min", None
                            ),
                            "old_tail_pairwise_sim_max": cfm_debug_info.get(
                                "old_tail_pairwise_sim_max", None
                            ),
                            "old_tail_pairwise_sim_std": cfm_debug_info.get(
                                "old_tail_pairwise_sim_std", None
                            ),
                            "blocked_frame_ids": cfm_debug_info.get(
                                "blocked_frame_ids", []
                            ),
                            "merge_candidate_frame_ids": cfm_debug_info.get(
                                "candidate_frame_ids", []
                            ),
                            "scan_skipped": bool(
                                cfm_debug_info.get("scan_skipped", False)
                            ),
                            "plan_mode": cfm_debug_info.get("plan_mode", None),
                            "groups": cfm_debug_info.get("groups", []),
                            "emitted_segments": cfm_debug_info.get(
                                "emitted_segments", []
                            ),
                            "k_final": int(cfm_debug_info.get("k_final", 0)),
                            "stride": int(self.memory_temporal_stride_for_eval),
                            "group_strategy": str(self.cfm_group_strategy),
                            "direct_merge_all_old_tail": bool(
                                self.cfm_direct_merge_all_old_tail
                            ),
                            "use_facility_location": bool(
                                self.cfm_use_facility_location
                            ),
                            "merge_reducer": str(self.cfm_merge_reducer),
                        }
                        self._cfm_debug_emit("runtime", cfm_record)

            for t_pos, prev, is_cond in non_cond_t_pos_and_prevs:
                if (
                    ema_history_appended
                    and prev is not None
                    and (not is_cond)
                    and id(prev) != ema_history_keep_raw_prev_id
                ):
                    continue
                if (
                    prev is not None
                    and (not is_cond)
                    and prev.get("frame_idx", None) is not None
                    and int(prev["frame_idx"]) in cfm_skip_frame_ids
                    and output_dict["non_cond_frame_outputs"].get(
                        int(prev["frame_idx"]), None
                    )
                    is prev
                ):
                    continue
                _append_prev_memory(t_pos, prev, is_cond)

            for segment in cfm_emitted_segments:
                fetch_timer = self._start_module_timer(device)
                segment_feats_seq = segment.feats_seq.to(device, non_blocking=True)
                segment_pos_seq = segment.pos_seq.to(device, non_blocking=True)
                fetch_duration = self._finish_module_timer(
                    "memory_fetch_sec", fetch_timer, device
                )
                self._add_module_timing_value(
                    "memory_cpu_gpu_transfer_sec", fetch_duration
                )
                _append_materialized_memory(
                    segment.t_pos,
                    segment.prev_ref,
                    False,
                    segment_feats_seq,
                    segment_pos_seq,
                    profile_kind=(
                        "merged_old_tail"
                        if bool(getattr(segment, "is_merged", False))
                        else "noncond"
                    ),
                )

            # Construct the list of past object pointers
            if self.use_obj_ptrs_in_encoder:
                max_obj_ptrs_in_encoder = min(num_frames, self.max_obj_ptrs_in_encoder)
                # First add those object pointers from selected conditioning frames
                # (optionally, only include object pointers in the past during evaluation)
                if not self.training and self.only_obj_ptrs_in_the_past_for_eval:
                    ptr_cond_outputs = {
                        t: out
                        for t, out in selected_cond_outputs.items()
                        if (t >= frame_idx if track_in_reverse else t <= frame_idx)
                    }
                else:
                    ptr_cond_outputs = selected_cond_outputs
                pos_and_ptrs = [
                    # Temporal pos encoding contains how far away each pointer is from current frame
                    (
                        (
                            (frame_idx - t) * tpos_sign_mul
                            if self.use_signed_tpos_enc_to_obj_ptrs
                            else abs(frame_idx - t)
                        ),
                        out["obj_ptr"],
                    )
                    for t, out in ptr_cond_outputs.items()
                ]
                # Add up to (max_obj_ptrs_in_encoder - 1) non-conditioning frames before current frame
                for t_diff in range(1, max_obj_ptrs_in_encoder):
                    t = frame_idx + t_diff if track_in_reverse else frame_idx - t_diff
                    if t < 0 or (num_frames is not None and t >= num_frames):
                        break
                    out = output_dict["non_cond_frame_outputs"].get(
                        t, unselected_cond_outputs.get(t, None)
                    )
                    if out is not None:
                        pos_and_ptrs.append((t_diff, out["obj_ptr"]))
                # If we have at least one object pointer, add them to the across attention
                if len(pos_and_ptrs) > 0:
                    pos_list, ptrs_list = zip(*pos_and_ptrs)
                    # stack object pointers along dim=0 into [ptr_seq_len, B, C] shape
                    obj_ptrs = torch.stack(ptrs_list, dim=0)
                    # a temporal positional embedding based on how far each object pointer is from
                    # the current frame (sine embedding normalized by the max pointer num).
                    if self.add_tpos_enc_to_obj_ptrs:
                        t_diff_max = max_obj_ptrs_in_encoder - 1
                        tpos_dim = C if self.proj_tpos_enc_in_obj_ptrs else self.mem_dim
                        obj_pos = torch.tensor(pos_list).to(
                            device=device, non_blocking=True
                        )
                        obj_pos = get_1d_sine_pe(obj_pos / t_diff_max, dim=tpos_dim)
                        obj_pos = self.obj_ptr_tpos_proj(obj_pos)
                        obj_pos = obj_pos.unsqueeze(1).expand(-1, B, self.mem_dim)
                    else:
                        obj_pos = obj_ptrs.new_zeros(len(pos_list), B, self.mem_dim)
                    if self.mem_dim < C:
                        # split a pointer into (C // self.mem_dim) tokens for self.mem_dim < C
                        obj_ptrs = obj_ptrs.reshape(
                            -1, B, C // self.mem_dim, self.mem_dim
                        )
                        obj_ptrs = obj_ptrs.permute(0, 2, 1, 3).flatten(0, 1)
                        obj_pos = obj_pos.repeat_interleave(C // self.mem_dim, dim=0)
                    to_cat_memory.append(obj_ptrs)
                    to_cat_memory_pos_embed.append(obj_pos)
                    num_obj_ptr_tokens = obj_ptrs.shape[0]
                    memory_profile["obj_ptr_tokens"] += int(num_obj_ptr_tokens)
                    memory_profile["obj_ptr_bytes"] += int(
                        self._profile_tensor_bytes(obj_ptrs)
                        + self._profile_tensor_bytes(obj_pos)
                    )
                else:
                    num_obj_ptr_tokens = 0
        else:
            # for initial conditioning frames, encode them without using any previous memory
            if self.directly_add_no_mem_embed:
                # directly add no-mem embedding (instead of using the transformer encoder)
                pix_feat_with_mem = current_vision_feats[-1] + self.no_mem_embed
                pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)
                self._finish_module_timer(
                    "memory_attention_input_build_sec",
                    memory_input_build_timer,
                    device,
                )
                self._finish_module_timer(
                    "memory_attention_path_time_sec",
                    module_memory_path_timer,
                    device,
                )
                return pix_feat_with_mem

            # Use a dummy token on the first frame (to avoid empty memory input to tranformer encoder)
            to_cat_memory = [self.no_mem_embed.expand(1, B, self.mem_dim)]
            to_cat_memory_pos_embed = [self.no_mem_pos_enc.expand(1, B, self.mem_dim)]

        # Step 2: Concatenate the memories and forward through the transformer encoder
        pack_timer = self._start_module_timer(device)
        memory = torch.cat(to_cat_memory, dim=0)
        memory_pos_embed = torch.cat(to_cat_memory_pos_embed, dim=0)
        self._finish_module_timer("memory_pack_concat_sec", pack_timer, device)
        memory_bank_tokens_before = (
            memory_profile["cond_tokens_before"]
            + memory_profile["noncond_tokens_before"]
            + memory_profile["insurance_tokens"]
        )
        memory_bank_tokens_after = (
            memory_profile["cond_tokens_after"]
            + memory_profile["noncond_tokens_after"]
            + memory_profile["merged_old_tail_tokens"]
            + memory_profile["insurance_tokens"]
        )
        memory_bank_bytes_before = (
            memory_profile["cond_bytes_before"]
            + memory_profile["noncond_bytes_before"]
            + memory_profile["insurance_bytes"]
        )
        memory_bank_bytes_after = (
            memory_profile["cond_bytes_after"]
            + memory_profile["noncond_bytes_after"]
            + memory_profile["merged_old_tail_bytes"]
            + memory_profile["insurance_bytes"]
        )
        memory_attention_input_tokens = int(memory.shape[0])
        memory_attention_input_bytes = int(
            self._profile_tensor_bytes(memory) + self._profile_tensor_bytes(memory_pos_embed)
        )
        self._add_module_timing_value("memory_bank_tokens_before", memory_bank_tokens_before)
        self._add_module_timing_value("memory_bank_tokens_after", memory_bank_tokens_after)
        self._add_module_timing_value("cond_memory_tokens", memory_profile["cond_tokens_after"])
        self._add_module_timing_value(
            "noncond_memory_tokens_before", memory_profile["noncond_tokens_before"]
        )
        self._add_module_timing_value(
            "noncond_memory_tokens_after", memory_profile["noncond_tokens_after"]
        )
        self._add_module_timing_value(
            "merged_old_tail_tokens", memory_profile["merged_old_tail_tokens"]
        )
        self._add_module_timing_value("insurance_memory_tokens", memory_profile["insurance_tokens"])
        self._add_module_timing_value("obj_ptr_tokens", memory_profile["obj_ptr_tokens"])
        self._add_module_timing_value("memory_attention_input_tokens", memory_attention_input_tokens)
        self._add_module_timing_value("memory_bank_bytes_before", memory_bank_bytes_before)
        self._add_module_timing_value("memory_bank_bytes_after", memory_bank_bytes_after)
        self._add_module_timing_value("cond_memory_bytes", memory_profile["cond_bytes_after"])
        self._add_module_timing_value(
            "noncond_memory_bytes_before", memory_profile["noncond_bytes_before"]
        )
        self._add_module_timing_value(
            "noncond_memory_bytes_after", memory_profile["noncond_bytes_after"]
        )
        self._add_module_timing_value(
            "merged_old_tail_bytes", memory_profile["merged_old_tail_bytes"]
        )
        self._add_module_timing_value("insurance_memory_bytes", memory_profile["insurance_bytes"])
        self._add_module_timing_value("obj_ptr_bytes", memory_profile["obj_ptr_bytes"])
        self._add_module_timing_value("memory_attention_input_bytes", memory_attention_input_bytes)
        self._add_module_timing_value(
            "memory_bank_tokens_before_max", memory_bank_tokens_before, reduce="max"
        )
        self._add_module_timing_value(
            "memory_bank_tokens_after_max", memory_bank_tokens_after, reduce="max"
        )
        self._add_module_timing_value(
            "memory_bank_bytes_before_max", memory_bank_bytes_before, reduce="max"
        )
        self._add_module_timing_value(
            "memory_bank_bytes_after_max", memory_bank_bytes_after, reduce="max"
        )
        self._add_module_timing_value(
            "memory_attention_input_tokens_max",
            memory_attention_input_tokens,
            reduce="max",
        )
        self._add_module_timing_value(
            "memory_attention_input_bytes_max",
            memory_attention_input_bytes,
            reduce="max",
        )
        self._finish_module_timer(
            "memory_attention_input_build_sec",
            memory_input_build_timer,
            device,
        )
        self._memory_bank_log(
            f"[Insurance] frame {frame_idx} obj {obj_idx} Lk_total={memory.shape[0]}"
        )

        if cfm_enabled_this_frame and num_obj_ptr_tokens > 0:
            tail_tokens = int(to_cat_memory[-1].shape[0]) if len(to_cat_memory) > 0 else -1
            if tail_tokens != int(num_obj_ptr_tokens):
                message = (
                    "Cross-frame merge expected obj_ptr tokens at memory tail, but "
                    f"tail_tokens={tail_tokens} and num_obj_ptr_tokens={int(num_obj_ptr_tokens)}."
                )
                if self.cfm_disable_on_ptr_layout_mismatch:
                    self._cfm_warn_once("obj_ptr_tail_mismatch", message + " Disabling CFM for this frame.")
                    cfm_enabled_this_frame = False
                else:
                    raise RuntimeError(message)
        if cfm_enabled_this_frame:
            cfm_attention_layout_state = self._cfm_set_attention_obj_ptr_layout(
                mode="suffix",
                guard=True,
                debug=self._cfm_debug_is_enabled(),
            )

        attn_kernel_timer = self._start_module_timer(device)
        try:
            try:
                pix_feat_with_mem, attn_stat = self.memory_attention(
                    curr=current_vision_feats,
                    curr_pos=current_vision_pos_embeds,
                    memory=memory,
                    memory_pos=memory_pos_embed,
                    num_obj_ptr_tokens=num_obj_ptr_tokens,
                    return_attn_stat=True,
                )
            finally:
                kernel_duration = self._finish_module_timer(
                    "memory_attention_kernel_time_sec",
                    attn_kernel_timer,
                    device,
                )
                self._add_module_timing_value(
                    "memory_attention_forward_sec", kernel_duration
                )
        finally:
            if cfm_attention_layout_state is not None:
                self._cfm_restore_attention_obj_ptr_layout(
                    cfm_attention_layout_state
                )
        self._record_cuda_peak_module_stats(device)
        self._finish_module_timer(
            "memory_attention_path_time_sec", module_memory_path_timer, device
        )
        stats = getattr(self, "_module_timing_stats", None)
        if isinstance(stats, dict):
            stats["memory_attention_time_sec"] = float(
                stats.get("memory_attention_path_time_sec", 0.0)
            )
        if (
            anchor_mgr is not None
            and anchor_mgr.get("enabled", False)
            and (not anchor_mgr.get("initialized", False))
            and (not is_init_cond_frame)
        ):
            self._maybe_init_anchor_from_prompt(
                frame_idx=frame_idx,
                output_dict=output_dict,
                memory_segments=memory_segments,
                attn_stat=attn_stat,
                inference_state=inference_state,
                obj_idx=obj_idx,
            )

        if attn_stat is not None and len(memory_segments) > 0:
            # MA 注意力统计作为 TAMP 的 usage 分数
            latest_prev, st, ed, latest_is_cond = memory_segments[-1]
            if latest_is_cond:
                self._memory_bank_log("[OSMBP] skip cond frame pruning")
            elif latest_prev.get("smr_state", "full") == "full":
                usage = attn_stat[st:ed].detach()
                if usage.numel() > 0:
                    score_for_topk = usage
                    s_anchor = None
                    s_anchor_raw = None
                    anchor_prepare_reason = "anchor_score_unavailable"
                    latest_seq = latest_prev.get("maskmem_features_seq", None)
                    if latest_seq is None:
                        latest_feats = latest_prev.get("maskmem_features", None)
                        if latest_feats is not None:
                            latest_seq = latest_feats.flatten(2).permute(2, 0, 1)
                    anchor_disabled_reason = self._anchor_debug_reason(anchor_mgr)
                    anchor_count_current = self._anchor_token_count(anchor_mgr)
                    anchor_attempted = False
                    if (
                        anchor_mgr is not None
                        and anchor_mgr.get("enabled", False)
                        and anchor_mgr.get("initialized", False)
                        and (not is_init_cond_frame)
                    ):
                        anchor_attempted = True
                        if latest_seq is None:
                            anchor_disabled_reason = "current_memory_tokens_unavailable"
                        else:
                            # 优先复用写入 memory 时计算的 anchor 相似度
                            cached_anchor = latest_prev.pop(
                                "anchor_similarity_cache", None
                            )
                            if (
                                not self.tarr_delay
                                and torch.is_tensor(cached_anchor)
                            ):
                                cached_anchor = cached_anchor.detach().reshape(-1)
                                if cached_anchor.numel() == int(latest_seq.shape[0]):
                                    s_anchor_raw = cached_anchor
                                    anchor_disabled_reason = None
                            if s_anchor_raw is None:
                                # Delay 模式在 MA 读取 memory 时计算；默认模式仅在
                                # 旧状态缺缓存时走这条兼容路径。
                                s_anchor_raw = self._compute_anchor_similarity_maxcos(
                                    latest_seq, anchor_mgr.get("anchor_tokens", None)
                                )
                            if s_anchor_raw is None:
                                anchor_disabled_reason = "anchor_similarity_unavailable"
                    usage_scores, s_anchor, anchor_prepare_reason = (
                        self._prepare_usage_anchor_scores(usage, s_anchor_raw)
                    )
                    score_for_topk = usage_scores
                    anchor_similarity_mean = None
                    anchor_similarity_max = None
                    if s_anchor_raw is not None:
                        finite_anchor = s_anchor_raw.detach().float().reshape(-1)
                        finite_anchor = finite_anchor[torch.isfinite(finite_anchor)]
                        if finite_anchor.numel() > 0:
                            anchor_similarity_mean = float(finite_anchor.mean().item())
                            anchor_similarity_max = float(finite_anchor.max().item())
                    if (
                        self.tarr_delay
                        and getattr(self, "swr_anchor_rescue_enable", False)
                        and s_anchor_raw is not None
                        and hasattr(self, "_swr_anchor_affinity_pending")
                    ):
                        # Delay 模式在 m_{t-1} 被 MA 读取时才把相似度交给 TARR，
                        # 因而下一次图像编码使用的是再早一帧的路由信号。
                        aff_vec = s_anchor_raw.detach().float()
                        if aff_vec.dim() >= 2:
                            aff_vec = aff_vec.reshape(aff_vec.shape[0], -1).amax(dim=1)
                        aff_vec = aff_vec.reshape(-1)
                        n_mem = int(aff_vec.numel())
                        hm = wm = 0
                        latest_feats = latest_prev.get("maskmem_features", None)
                        if torch.is_tensor(latest_feats) and latest_feats.dim() >= 2:
                            hm, wm = int(latest_feats.shape[-2]), int(latest_feats.shape[-1])
                        if hm * wm != n_mem:
                            side = int(round(n_mem**0.5))
                            hm = wm = side if side * side == n_mem else 0
                        if hm > 0 and wm > 0:
                            # 历史 Delay 路径使用无元数据 tuple 缓冲；保留该
                            # 数据结构，避免额外的来源帧过滤改变多目标聚合。
                            self._swr_anchor_affinity_pending.append(
                                (aff_vec, (hm, wm))
                            )
                    if anchor_attempted and s_anchor_raw is not None:
                        if s_anchor is None:
                            anchor_disabled_reason = anchor_prepare_reason
                        else:
                            # usage 与 anchor 相似度融合为统一分数
                            score_for_topk = self._fuse_usage_anchor(
                                usage_scores,
                                s_anchor,
                                anchor_lambda=anchor_mgr.get(
                                    "lambda", self.anchor_lambda
                                ),
                            )
                            anchor_disabled_reason = None

                    keep_k = int(score_for_topk.shape[0] * self.mem_keep_ratio)
                    keep_k = max(1, min(keep_k, usage.shape[0]))
                    # 按统一分数保留固定比例 token
                    if keep_k == score_for_topk.shape[0]:
                        usage_only_keep_idx = torch.arange(
                            usage_scores.shape[0],
                            device=usage_scores.device,
                            dtype=torch.long,
                        )
                        main_keep_idx = torch.arange(
                            score_for_topk.shape[0],
                            device=score_for_topk.device,
                            dtype=torch.long,
                        )
                    else:
                        usage_only_keep_idx = torch.topk(usage_scores, keep_k).indices
                        main_keep_idx = torch.topk(score_for_topk, keep_k).indices
                    usage_only_set = set(int(v) for v in usage_only_keep_idx.detach().cpu().tolist())
                    main_keep_set = set(int(v) for v in main_keep_idx.detach().cpu().tolist())
                    anchor_topk_changed_count = len(main_keep_set.symmetric_difference(usage_only_set)) // 2
                    anchor_topk_changed_ratio = (
                        float(anchor_topk_changed_count) / float(max(1, keep_k))
                    )
                    actual_main_keep_count = int(main_keep_idx.numel())
                    if actual_main_keep_count != int(keep_k):
                        raise RuntimeError(
                            "Top-K keep count drifted after score fusion: "
                            f"expected {int(keep_k)}, got {actual_main_keep_count}"
                        )
                    keep_idx = main_keep_idx
                    diversity_debug_record = None
                    comp_keep_idx, diversity_debug_info = (
                        self._select_diversity_complement_keep_idx(
                            latest_seq=latest_seq,
                            usage=usage,
                            score_for_topk=score_for_topk,
                            main_keep_idx=main_keep_idx,
                        )
                    )
                    if comp_keep_idx is not None and comp_keep_idx.numel() > 0:
                        # 主 token 保留目标信息，补充 token 保留低冗余上下文
                        keep_idx = torch.cat([main_keep_idx, comp_keep_idx], dim=0)
                    if self._diversity_debug_should_log_runtime(frame_idx):
                        diversity_debug_record = {
                            "frame_idx": int(frame_idx),
                            "obj_idx": int(obj_idx) if obj_idx is not None else None,
                            "obj_id": self._anchor_debug_lookup_obj_id(
                                inference_state, obj_idx
                            ),
                            "main_keep_k": int(main_keep_idx.numel()),
                            "final_keep_k": int(keep_idx.numel()),
                            "diversity_enabled": bool(self.enable_diversity_bank),
                            "diversity_keep_ratio": float(self.diversity_keep_ratio),
                            "diversity_min_tokens": int(self.diversity_min_tokens),
                            "diversity_max_tokens": int(self.diversity_max_tokens),
                            "diversity_usage_min": float(self.diversity_usage_min),
                            "diversity_risk_thr": float(self.diversity_risk_thr),
                        }
                        diversity_debug_record.update(diversity_debug_info)
                    if self._anchor_debug_should_log_runtime(frame_idx):
                        runtime_record = {
                            "frame_idx": int(frame_idx),
                            "obj_idx": int(obj_idx) if obj_idx is not None else None,
                            "obj_id": self._anchor_debug_lookup_obj_id(
                                inference_state, obj_idx
                            ),
                            "anchor_count_current": int(anchor_count_current),
                            "memory_token_count_before": int(usage.shape[0]),
                            "memory_token_count_after": int(keep_idx.numel()),
                            "usage_anchor_fusion_mode": getattr(
                                self, "usage_anchor_fusion_mode", "mul"
                            ),
                            "anchor_enabled_for_fusion": bool(
                                s_anchor is not None and anchor_disabled_reason is None
                            ),
                            "anchor_topk_changed_count": int(anchor_topk_changed_count),
                            "anchor_topk_changed_ratio": float(anchor_topk_changed_ratio),
                            "anchor_similarity_mean": anchor_similarity_mean,
                            "anchor_similarity_max": anchor_similarity_max,
                            "topk_keep_count": int(keep_k),
                            "topk_keep_count_actual": int(actual_main_keep_count),
                            "usage_score_shape": self._anchor_debug_shape(usage),
                            "anchor_score_shape": self._anchor_debug_shape(s_anchor),
                            "final_score_shape": self._anchor_debug_shape(score_for_topk),
                            "anchor_disabled_reason": anchor_disabled_reason,
                            "main_keep_count": int(main_keep_idx.numel()),
                            "final_keep_count": int(keep_idx.numel()),
                            "anchor_init_frame_idx": anchor_mgr.get(
                                "prompt_frame_idx", None
                            )
                            if anchor_mgr is not None
                            else None,
                        }
                        self._anchor_debug_emit("runtime", runtime_record)
                    if diversity_debug_record is not None:
                        self._diversity_debug_emit("runtime", diversity_debug_record)
                    self._dump_retained_tokens_record(
                        inference_state=inference_state,
                        frame_idx=frame_idx,
                        obj_idx=obj_idx,
                        latest_prev=latest_prev,
                        keep_idx=keep_idx,
                        main_keep_idx=main_keep_idx,
                        usage_only_keep_idx=usage_only_keep_idx,
                        comp_keep_idx=comp_keep_idx,
                        usage_scores=usage,
                        score_for_topk=score_for_topk,
                    )
                    # 下次读取该 memory 时执行物理 token 剪枝
                    latest_prev["pending_keep_idx"] = keep_idx
                    latest_prev["smr_state"] = "pending"
                    self._memory_bank_log("[OSMBP] pending set for non-cond memory")
                    self._try_push_insurance_memory(
                        latest_prev,
                        inference_state=inference_state,
                        obj_idx=obj_idx,
                        fallback_frame_idx=frame_idx,
                    )
        # reshape the output (HW)BC => BCHW
        pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)
        return pix_feat_with_mem

    def _encode_new_memory(
        self,
        current_vision_feats,
        feat_sizes,
        pred_masks_high_res,
        object_score_logits,
        is_mask_from_pts,
    ):
        """Encode the current image and its prediction into a memory feature."""
        B = current_vision_feats[-1].size(1)  # batch size on this frame
        C = self.hidden_dim
        H, W = feat_sizes[-1]  # top-level (lowest-resolution) feature size
        # top-level feature, (HW)BC => BCHW
        pix_feat = current_vision_feats[-1].permute(1, 2, 0).view(B, C, H, W)
        if self.non_overlap_masks_for_mem_enc and not self.training:
            # optionally, apply non-overlapping constraints to the masks (it's applied
            # in the batch dimension and should only be used during eval, where all
            # the objects come from the same video under batch size 1).
            pred_masks_high_res = self._apply_non_overlapping_constraints(
                pred_masks_high_res
            )
        # scale the raw mask logits with a temperature before applying sigmoid
        binarize = self.binarize_mask_from_pts_for_mem_enc and is_mask_from_pts
        if binarize and not self.training:
            mask_for_mem = (pred_masks_high_res > 0).float()
        else:
            # apply sigmoid on the raw mask logits to turn them into range (0, 1)
            mask_for_mem = torch.sigmoid(pred_masks_high_res)
        # apply scale and bias terms to the sigmoid probabilities
        if self.sigmoid_scale_for_mem_enc != 1.0:
            mask_for_mem = mask_for_mem * self.sigmoid_scale_for_mem_enc
        if self.sigmoid_bias_for_mem_enc != 0.0:
            mask_for_mem = mask_for_mem + self.sigmoid_bias_for_mem_enc
        maskmem_out = self.memory_encoder(
            pix_feat, mask_for_mem, skip_mask_sigmoid=True  # sigmoid already applied
        )
        maskmem_features = maskmem_out["vision_features"]
        maskmem_pos_enc = maskmem_out["vision_pos_enc"]
        # add a no-object embedding to the spatial memory to indicate that the frame
        # is predicted to be occluded (i.e. no object is appearing in the frame)
        if self.no_obj_embed_spatial is not None:
            is_obj_appearing = (object_score_logits > 0).float()
            maskmem_features += (
                1 - is_obj_appearing[..., None, None]
            ) * self.no_obj_embed_spatial[..., None, None].expand(
                *maskmem_features.shape
            )

        return maskmem_features, maskmem_pos_enc

    def _track_step(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        point_inputs,
        mask_inputs,
        output_dict,
        num_frames,
        track_in_reverse,
        prev_sam_mask_logits,
        inference_state=None,
        obj_idx=None,
    ):
        current_out = {"point_inputs": point_inputs, "mask_inputs": mask_inputs}
        # High-resolution feature maps for the SAM head, reshape (HW)BC => BCHW
        if len(current_vision_feats) > 1:
            high_res_features = [
                x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
                for x, s in zip(current_vision_feats[:-1], feat_sizes[:-1])
            ]
        else:
            high_res_features = None
        if mask_inputs is not None and self.use_mask_input_as_output_without_sam:
            # When use_mask_input_as_output_without_sam=True, we directly output the mask input
            # (see it as a GT mask) without using a SAM prompt encoder + mask decoder.
            pix_feat = current_vision_feats[-1].permute(1, 2, 0)
            pix_feat = pix_feat.view(-1, self.hidden_dim, *feat_sizes[-1])
            sam_outputs = self._use_mask_as_output(
                pix_feat, high_res_features, mask_inputs
            )
        else:
            # fused the visual feature with previous memory features in the memory bank
            pix_feat = self._prepare_memory_conditioned_features(
                frame_idx=frame_idx,
                is_init_cond_frame=is_init_cond_frame,
                current_vision_feats=current_vision_feats[-1:],
                current_vision_pos_embeds=current_vision_pos_embeds[-1:],
                feat_sizes=feat_sizes[-1:],
                output_dict=output_dict,
                num_frames=num_frames,
                track_in_reverse=track_in_reverse,
                inference_state=inference_state,
                obj_idx=obj_idx,
            )
            # apply SAM-style segmentation head
            # here we might feed previously predicted low-res SAM mask logits into the SAM mask decoder,
            # e.g. in demo where such logits come from earlier interaction instead of correction sampling
            # (in this case, any `mask_inputs` shouldn't reach here as they are sent to _use_mask_as_output instead)
            if prev_sam_mask_logits is not None:
                assert point_inputs is not None and mask_inputs is None
                mask_inputs = prev_sam_mask_logits
            multimask_output = self._use_multimask(is_init_cond_frame, point_inputs)
            sam_outputs = self._forward_sam_heads(
                backbone_features=pix_feat,
                point_inputs=point_inputs,
                mask_inputs=mask_inputs,
                high_res_features=high_res_features,
                multimask_output=multimask_output,
            )

        return current_out, sam_outputs, high_res_features, pix_feat

    def _encode_memory_in_output(
        self,
        current_vision_feats,
        feat_sizes,
        point_inputs,
        run_mem_encoder,
        high_res_masks,
        object_score_logits,
        current_out,
    ):
        if run_mem_encoder and self.num_maskmem > 0:
            high_res_masks_for_mem_enc = high_res_masks
            maskmem_features, maskmem_pos_enc = self._encode_new_memory(
                current_vision_feats=current_vision_feats,
                feat_sizes=feat_sizes,
                pred_masks_high_res=high_res_masks_for_mem_enc,
                object_score_logits=object_score_logits,
                is_mask_from_pts=(point_inputs is not None),
            )
            current_out["maskmem_features"] = maskmem_features
            current_out["maskmem_pos_enc"] = maskmem_pos_enc
        else:
            current_out["maskmem_features"] = None
            current_out["maskmem_pos_enc"] = None

    def track_step(
        self,
        frame_idx,
        is_init_cond_frame,
        current_vision_feats,
        current_vision_pos_embeds,
        feat_sizes,
        point_inputs,
        mask_inputs,
        output_dict,
        num_frames,
        track_in_reverse=False,  # tracking in reverse time order (for demo usage)
        # Whether to run the memory encoder on the predicted masks. Sometimes we might want
        # to skip the memory encoder with `run_mem_encoder=False`. For example,
        # in demo we might call `track_step` multiple times for each user click,
        # and only encode the memory when the user finalizes their clicks. And in ablation
        # settings like SAM training on static images, we don't need the memory encoder.
        run_mem_encoder=True,
        # The previously predicted SAM mask logits (which can be fed together with new clicks in demo).
        prev_sam_mask_logits=None,
        inference_state=None,
        obj_idx=None,
    ):
        current_out, sam_outputs, _, _ = self._track_step(
            frame_idx,
            is_init_cond_frame,
            current_vision_feats,
            current_vision_pos_embeds,
            feat_sizes,
            point_inputs,
            mask_inputs,
            output_dict,
            num_frames,
            track_in_reverse,
            prev_sam_mask_logits,
            inference_state,
            obj_idx,
        )

        (
            _,
            _,
            _,
            low_res_masks,
            high_res_masks,
            obj_ptr,
            object_score_logits,
        ) = sam_outputs

        current_out["pred_masks"] = low_res_masks
        current_out["pred_masks_high_res"] = high_res_masks
        current_out["obj_ptr"] = obj_ptr
        if not self.training:
            # Only add this in inference (to avoid unused param in activation checkpointing;
            # it's mainly used in the demo to encode spatial memories w/ consolidated masks)
            current_out["object_score_logits"] = object_score_logits

        # Finally run the memory encoder on the predicted mask to encode
        # it into a new memory feature (that can be used in future frames)
        self._encode_memory_in_output(
            current_vision_feats,
            feat_sizes,
            point_inputs,
            run_mem_encoder,
            high_res_masks,
            object_score_logits,
            current_out,
        )

        return current_out

    def _use_multimask(self, is_init_cond_frame, point_inputs):
        """Whether to use multimask output in the SAM head."""
        num_pts = 0 if point_inputs is None else point_inputs["point_labels"].size(1)
        multimask_output = (
            self.multimask_output_in_sam
            and (is_init_cond_frame or self.multimask_output_for_tracking)
            and (self.multimask_min_pt_num <= num_pts <= self.multimask_max_pt_num)
        )
        return multimask_output

    def _apply_non_overlapping_constraints(self, pred_masks):
        """
        Apply non-overlapping constraints to the object scores in pred_masks. Here we
        keep only the highest scoring object at each spatial location in pred_masks.
        """
        batch_size = pred_masks.size(0)
        if batch_size == 1:
            return pred_masks

        device = pred_masks.device
        # "max_obj_inds": object index of the object with the highest score at each location
        max_obj_inds = torch.argmax(pred_masks, dim=0, keepdim=True)
        # "batch_obj_inds": object index of each object slice (along dim 0) in `pred_masks`
        batch_obj_inds = torch.arange(batch_size, device=device)[:, None, None, None]
        keep = max_obj_inds == batch_obj_inds
        # suppress overlapping regions' scores below -10.0 so that the foreground regions
        # don't overlap (here sigmoid(-10.0)=4.5398e-05)
        pred_masks = torch.where(keep, pred_masks, torch.clamp(pred_masks, max=-10.0))
        return pred_masks
