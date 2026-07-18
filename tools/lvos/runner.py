"""Shared configuration, model-building, and timing utilities for LVOSv2."""

import argparse
import csv
import functools
import gc
import json
import math
import sys
import time
import tracemalloc
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = str(
    REPO_ROOT / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_b+.yaml"
)
DEFAULT_CHECKPOINT = str(REPO_ROOT / "checkpoints" / "sam2.1_hiera_base_plus.pt")
DEFAULT_LVOS_ROOT = str(REPO_ROOT / "datasets" / "LVOSv2" / "valid")
DEFAULT_META_JSON = str(Path(DEFAULT_LVOS_ROOT) / "meta.json")
DEFAULT_OUT_ROOT = str(REPO_ROOT / "outputs" / "lvos_inference")

DEFAULT_TOPK_MEM_KEEP_RATIO = 0.875
DEFAULT_ANCHOR_RATIO = 0.05
DEFAULT_ANCHOR_MIN_TOKENS = 8
DEFAULT_ANCHOR_MAX_TOKENS = 64
DEFAULT_ANCHOR_LAMBDA = 2.0
DEFAULT_USAGE_ANCHOR_FUSION_MODE = "mul"
DEFAULT_SWR_WB_THETA = 0.6
DEFAULT_SWR_THETA_OBJ = 5.0
DEFAULT_INSURANCE_OCCL_THR = 0.7
DEFAULT_INSURANCE_MAX_FRAMES = 3
DEFAULT_DIVERSITY_KEEP_RATIO = 0.0
DEFAULT_DIVERSITY_MIN_TOKENS = 0
DEFAULT_DIVERSITY_MAX_TOKENS = 64
DEFAULT_DIVERSITY_USAGE_MIN = 0.0
DEFAULT_DIVERSITY_RISK_THR = 0.0
MODE_DEFAULT_DIVERSITY_KEEP_RATIO = 0.01
MODE_DEFAULT_DIVERSITY_MIN_TOKENS = 4
MODE_DEFAULT_DIVERSITY_MAX_TOKENS = 32
MODE_DEFAULT_DIVERSITY_USAGE_MIN = 0.05
DEFAULT_ENABLE_CROSS_FRAME_MERGE = False
DEFAULT_CFM_RUNTIME_PROFILE = "current"
DEFAULT_CFM_ARCH = "per_frame_merge"
DEFAULT_CFM_GROUP_STRATEGY = "oldest_first"
DEFAULT_CFM_K_MAX = 2
DEFAULT_CFM_GROUP_SIZE_MAX = 2
DEFAULT_CFM_TAU_FRAME = 0.9
DEFAULT_CFM_USE_QUALITY_WEIGHTED_DESC = True
DEFAULT_CFM_USE_FACILITY_LOCATION = False
DEFAULT_CFM_DEST_RATIO = 1.0
DEFAULT_CFM_TAU_MERGE = 1.0
DEFAULT_CFM_RHO_NEWEST = 0.7
DEFAULT_CFM_MERGE_REDUCER = "attn"
DEFAULT_CFM_USE_CACHE = True
DEFAULT_CFM_DIRECT_MERGE_ALL_OLD_TAIL = False
DEFAULT_CFM_REQUIRE_STRIDE1 = True
DEFAULT_CFM_EXPECTED_OBJ_PTR_LAYOUT = "suffix"
DEFAULT_CFM_DISABLE_ON_PTR_LAYOUT_MISMATCH = True
DEFAULT_CFM_GUARD_RECENT = 1
DEFAULT_CFM_PERSISTENT_BASIS_SOURCE = "anchor"
DEFAULT_CFM_PERSISTENT_BASIS_RATIO = 0.0
DEFAULT_CFM_PERSISTENT_BASIS_MIN_TOKENS = 0
DEFAULT_CFM_PERSISTENT_BASIS_MAX_TOKENS = 64
DEFAULT_CFM_PERSISTENT_TAIL_BLEND = 1.0
DEFAULT_CFM_PERSISTENT_TAIL_DECAY = 1.0
DEFAULT_CFM_PERSISTENT_MIN_TOKEN_SAVING = 0
DEFAULT_CFM_PERSISTENT_MIN_REDUCTION_RATIO = 0.0
DEFAULT_CFM_COMPACT_COND_ENABLED = False
DEFAULT_CFM_COMPACT_COND_MIN_TOKENS = 0
DEFAULT_CFM_COMPACT_COND_MAX_TOKENS = 0
DEFAULT_CFM_COMPACT_COND_CONTEXT_EXPAND_RATIO = 1.75
DEFAULT_CFM_COMPACT_COND_GLOBAL_RATIO = 0.25
DEFAULT_CFM_COMPACT_COND_FULL_REFRESH_INTERVAL = 0
DEFAULT_CFM_COMPACT_COND_SUPPORT_RATIO = 0.5
DEFAULT_CFM_COMPACT_COND_CONTEXT_MIN_TOKENS = 128
DEFAULT_CFM_COMPACT_COND_CONTEXT_MIN_RATIO = 0.25
DEFAULT_CFM_COMPACT_COND_BOUNDARY_WIDTH = 1
DEFAULT_CFM_COMPACT_COND_BOUNDARY_RATIO = 0.35
DEFAULT_CFM_COMPACT_COND_BOUNDARY_MIN_TOKENS = 64
DEFAULT_CFM_COMPACT_COND_BUCKET_TOKENS = "512,768,1024,1536"
DEFAULT_CFM_COND_DEVICE_CACHE_ENABLED = True
DEFAULT_CFM_COMPACT_LATEST_ENABLED = False
DEFAULT_CFM_COMPACT_LATEST_RATIO = 1.0
DEFAULT_CFM_COMPACT_LATEST_MIN_TOKENS = 0
DEFAULT_CFM_COMPACT_LATEST_MAX_TOKENS = 0
DEFAULT_CFM_COMPACT_LATEST_FOCUS_RATIO = 0.7
DEFAULT_CFM_COMPACT_LATEST_SUPPORT_RATIO = 0.5
DEFAULT_CFM_COMPACT_LATEST_CONTEXT_MIN_TOKENS = 64
DEFAULT_CFM_COMPACT_LATEST_CONTEXT_MIN_RATIO = 0.25
DEFAULT_CFM_COMPACT_LATEST_BOUNDARY_WIDTH = 1
DEFAULT_CFM_COMPACT_LATEST_BOUNDARY_RATIO = 0.35
DEFAULT_CFM_COMPACT_LATEST_BOUNDARY_MIN_TOKENS = 48
DEFAULT_CFM_COMPACT_LATEST_BUCKET_TOKENS = "192,224,256,320"
DEFAULT_CFM_COMPACT_LATEST_CONTEXT_KERNEL = 9
DEFAULT_CFM_COMPACT_LATEST_MODE = "sparse_topk"
DEFAULT_CFM_COMPACT_LATEST_FOCUS_EXPAND_RATIO = 1.25
DEFAULT_CFM_COMPACT_LATEST_GLOBAL_FOCUS_SUPPRESS = 0.25
DEFAULT_CFM_COMPACT_LATEST_CARRYOVER_MIN_TOKENS = 0
DEFAULT_ENABLE_EMA_HISTORY_BANK = False
DEFAULT_EMA_HISTORY_BANK_MODE = "global_broadcast"
DEFAULT_EMA_HISTORY_DECAY = 0.7
DEFAULT_EMA_HISTORY_FUSE_RHO_LATEST = 0.7
DEFAULT_EMA_HISTORY_REPLACE_OLD_TAIL_IN_ATTN = True
DEFAULT_EMA_HISTORY_UPDATE_POLICY = "displaced_latest"
DEFAULT_EMA_HISTORY_SOFT_GATE = True
DEFAULT_EMA_HISTORY_SCORE_THR = DEFAULT_INSURANCE_OCCL_THR
DEFAULT_EMA_HISTORY_SCORE_TEMP = 0.25
DEFAULT_EMA_HISTORY_SCORE_GATE = "sigmoid"
DEFAULT_EMA_HISTORY_SCORE_BETA = 1.0
DEFAULT_EMA_HISTORY_RESIDENT_PRUNE = False
DEFAULT_EMA_HISTORY_AREA_GATE = False
DEFAULT_EMA_HISTORY_AREA_CHANGE_THR = 0.5
DEFAULT_EMA_HISTORY_AREA_TEMP = 0.2
DEFAULT_EMA_HISTORY_MIN_AREA = 1.0e-5
DEFAULT_EMA_HISTORY_DEBUG = False
DEFAULT_EMA_HISTORY_DEBUG_LOG_EVERY = 0
DEFAULT_EMA_HISTORY_DEBUG_DUMP_JSONL = None
DEFAULT_MP4_FPS = 24
FORCE_FP32 = True
CURRENT_ONLY_CFM_MODE_KEYS = (
    "cfm_arch",
    "cfm_guard_recent",
    "cfm_persistent_basis_source",
    "cfm_persistent_basis_ratio",
    "cfm_persistent_basis_min_tokens",
    "cfm_persistent_basis_max_tokens",
    "cfm_persistent_tail_blend",
    "cfm_persistent_tail_decay",
    "cfm_persistent_min_token_saving",
    "cfm_persistent_min_reduction_ratio",
    "cfm_compact_cond_enabled",
    "cfm_compact_cond_min_tokens",
    "cfm_compact_cond_max_tokens",
    "cfm_compact_cond_context_expand_ratio",
    "cfm_compact_cond_global_ratio",
    "cfm_compact_cond_full_refresh_interval",
    "cfm_compact_cond_support_ratio",
    "cfm_compact_cond_context_min_tokens",
    "cfm_compact_cond_context_min_ratio",
    "cfm_compact_cond_boundary_width",
    "cfm_compact_cond_boundary_ratio",
    "cfm_compact_cond_boundary_min_tokens",
    "cfm_compact_cond_bucket_tokens",
    "cfm_cond_device_cache_enabled",
    "cfm_compact_latest_enabled",
    "cfm_compact_latest_ratio",
    "cfm_compact_latest_min_tokens",
    "cfm_compact_latest_max_tokens",
    "cfm_compact_latest_focus_ratio",
    "cfm_compact_latest_support_ratio",
    "cfm_compact_latest_context_min_tokens",
    "cfm_compact_latest_context_min_ratio",
    "cfm_compact_latest_boundary_width",
    "cfm_compact_latest_boundary_ratio",
    "cfm_compact_latest_boundary_min_tokens",
    "cfm_compact_latest_bucket_tokens",
    "cfm_compact_latest_context_kernel",
    "cfm_compact_latest_mode",
    "cfm_compact_latest_focus_expand_ratio",
    "cfm_compact_latest_global_focus_suppress",
    "cfm_compact_latest_carryover_min_tokens",
)
BOOL_ARG_NAMES = {
    "enable_anchor",
    "enable_insurance",
    "enable_diversity_bank",
    "diversity_risk_gate",
    "anchor_debug",
    "insurance_debug",
    "diversity_debug",
    "enable_cross_frame_merge",
    "cfm_use_quality_weighted_desc",
    "cfm_use_facility_location",
    "cfm_compact_cond_enabled",
    "cfm_cond_device_cache_enabled",
    "cfm_compact_latest_enabled",
    "cfm_use_cache",
    "cfm_direct_merge_all_old_tail",
    "cfm_require_stride1",
    "cfm_disable_on_ptr_layout_mismatch",
    "cfm_debug",
    "enable_ema_history_bank",
    "ema_history_replace_old_tail_in_attn",
    "ema_history_soft_gate",
    "ema_history_resident_prune",
    "ema_history_area_gate",
    "ema_history_debug",
    "use_swr",
    "swr_dilate_mask",
    "swr_full_fallback_enable",
    "swr_full_fallback_on_low_conf",
    "swr_full_fallback_exact_encoder",
    "swr_anchor_rescue_enable",
    "swr_anchor_rescue_only_when_risky",
    "tarr_delay",
    "swr_debug",
    "swr_replace_stage2_single_bypass",
    "force_fp32",
    "offload_video_to_cpu",
    "offload_state_to_cpu",
    "cuda_cleanup_per_video",
    "python_mem_report",
}
INT_ARG_NAMES = {
    "max_videos",
    "max_objects_per_video",
    "anchor_min_tokens",
    "anchor_max_tokens",
    "insurance_max_frames",
    "insurance_debug_log_every",
    "diversity_min_tokens",
    "diversity_max_tokens",
    "diversity_debug_log_every",
    "cfm_k_max",
    "cfm_group_size_max",
    "cfm_guard_recent",
    "cfm_persistent_basis_min_tokens",
    "cfm_persistent_basis_max_tokens",
    "cfm_persistent_min_token_saving",
    "cfm_compact_cond_min_tokens",
    "cfm_compact_cond_max_tokens",
    "cfm_compact_cond_full_refresh_interval",
    "cfm_compact_cond_context_min_tokens",
    "cfm_compact_cond_boundary_width",
    "cfm_compact_cond_boundary_min_tokens",
    "cfm_compact_latest_min_tokens",
    "cfm_compact_latest_max_tokens",
    "cfm_compact_latest_context_min_tokens",
    "cfm_compact_latest_boundary_width",
    "cfm_compact_latest_boundary_min_tokens",
    "cfm_compact_latest_context_kernel",
    "cfm_compact_latest_carryover_min_tokens",
    "cfm_debug_log_every",
    "ema_history_debug_log_every",
    "swr_dilation",
    "swr_dilate_kernel_size",
    "swr_full_fallback_every",
    "swr_anchor_rescue_max_win",
    "swr_log_every",
    "mem_report_every",
}
FLOAT_ARG_NAMES = {
    "mem_keep_ratio",
    "anchor_ratio",
    "anchor_lambda",
    "insurance_occl_thr",
    "diversity_keep_ratio",
    "diversity_usage_min",
    "diversity_risk_thr",
    "cfm_tau_frame",
    "cfm_dest_ratio",
    "cfm_tau_merge",
    "cfm_rho_newest",
    "cfm_persistent_basis_ratio",
    "cfm_persistent_tail_blend",
    "cfm_persistent_tail_decay",
    "cfm_persistent_min_reduction_ratio",
    "cfm_compact_cond_context_expand_ratio",
    "cfm_compact_cond_global_ratio",
    "cfm_compact_cond_support_ratio",
    "cfm_compact_cond_context_min_ratio",
    "cfm_compact_cond_boundary_ratio",
    "cfm_compact_latest_ratio",
    "cfm_compact_latest_focus_ratio",
    "cfm_compact_latest_support_ratio",
    "cfm_compact_latest_context_min_ratio",
    "cfm_compact_latest_boundary_ratio",
    "cfm_compact_latest_focus_expand_ratio",
    "cfm_compact_latest_global_focus_suppress",
    "ema_history_decay",
    "ema_history_fuse_rho_latest",
    "ema_history_score_thr",
    "ema_history_score_temp",
    "ema_history_score_beta",
    "ema_history_area_change_thr",
    "ema_history_area_temp",
    "ema_history_min_area",
    "swr_wb_theta",
    "swr_theta_obj",
    "swr_full_fallback_area_change_thr",
    "swr_anchor_rescue_wb_theta",
}

YAML_KEY_ALIASES = {
    "anchor_debug_enabled": "anchor_debug",
    "insurance_debug_enabled": "insurance_debug",
    "cfm_debug_enabled": "cfm_debug",
    "diversity_debug_enabled": "diversity_debug",
    "ema_history_debug_enabled": "ema_history_debug",
}


def die(msg: str):
    raise SystemExit(f"[FATAL] {msg}")


def unique_keep_order(items: List[str]) -> List[str]:
    out = []
    seen = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def parse_comma_list(raw: Optional[str]) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw]
        items = [x for x in items if x]
        return unique_keep_order(items)
    items = [x.strip() for x in str(raw).split(",")]
    items = [x for x in items if x]
    return unique_keep_order(items)


def parse_int_list(raw: Optional[str]) -> Optional[List[int]]:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        items = [int(x) for x in raw]
        return items if items else None
    items = []
    for text in str(raw).split(","):
        text = text.strip()
        if not text:
            continue
        items.append(int(text))
    return items if items else None


def parse_bool_like(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    die(f"Cannot parse boolean value from: {value}")


def public_args_dict(args: argparse.Namespace) -> Dict[str, Any]:
    return {key: value for key, value in vars(args).items() if not key.startswith("_")}


def extract_explicit_cli_dests(
    parser: argparse.ArgumentParser,
    argv: Optional[List[str]] = None,
) -> List[str]:
    if argv is None:
        argv = sys.argv[1:]
    explicit = []
    for token in argv:
        if token == "--":
            break
        if not token.startswith("-"):
            continue
        option = token.split("=", 1)[0]
        action = parser._option_string_actions.get(option)
        if action is None or action.dest == "help":
            continue
        explicit.append(action.dest)
    return unique_keep_order(explicit)


def load_yaml_configs(config_files: List[str]) -> Tuple[Dict[str, Any], List[str]]:
    if not config_files:
        return {}, []
    try:
        import yaml
    except ImportError as exc:
        die(f"PyYAML is required for --config_file: {exc}")

    merged: Dict[str, Any] = {}
    loaded_files: List[str] = []
    for config_file in config_files:
        config_path = Path(config_file)
        ensure_exists(config_path, "config_file")
        with open(config_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            die(f"YAML config must contain a top-level mapping: {config_path}")
        merged.update(data)
        loaded_files.append(str(config_path))
    return merged, loaded_files


def coerce_yaml_arg_value(dest: str, value: Any, action_map: Dict[str, argparse.Action]) -> Any:
    if value is None:
        return None
    if dest == "video_names":
        return ",".join(parse_comma_list(value))
    if dest == "swr_bypass_layers":
        layers = parse_int_list(value)
        if not layers:
            return ""
        return ",".join(str(x) for x in layers)
    if dest == "swr_route_segments":
        return "" if value is None else str(value).strip()
    if dest in BOOL_ARG_NAMES:
        return parse_bool_like(value)
    if dest in INT_ARG_NAMES:
        return int(value)
    if dest in FLOAT_ARG_NAMES:
        return float(value)
    action = action_map.get(dest)
    if action is not None and action.choices is not None and value not in action.choices:
        die(f"Invalid YAML value for {dest}: {value} (choices={list(action.choices)})")
    return value


def apply_config_file_overrides(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    argv: Optional[List[str]] = None,
) -> argparse.Namespace:
    action_map = {
        action.dest: action for action in parser._actions if getattr(action, "dest", None) != "help"
    }
    explicit_cli_dests = extract_explicit_cli_dests(parser, argv)
    yaml_cfg, loaded_files = load_yaml_configs(args.config_file or [])

    unknown_yaml_keys = []
    for key, value in yaml_cfg.items():
        key_str = str(key)
        dest = YAML_KEY_ALIASES.get(key_str, key_str)
        if dest not in action_map:
            unknown_yaml_keys.append(key_str)
            continue
        if dest in explicit_cli_dests:
            continue
        setattr(args, dest, coerce_yaml_arg_value(dest, value, action_map))

    if args.force_fp32 is None:
        args.force_fp32 = FORCE_FP32
    if args.offload_video_to_cpu is None:
        args.offload_video_to_cpu = str(args.device).startswith("cuda")
    if args.offload_state_to_cpu is None:
        args.offload_state_to_cpu = str(args.device).startswith("cuda")
    if args.cuda_cleanup_per_video is None:
        args.cuda_cleanup_per_video = str(args.device).startswith("cuda")
    args.config_file = loaded_files
    args._cli_override_keys = explicit_cli_dests
    args._yaml_unknown_keys = sorted(unique_keep_order(unknown_yaml_keys))
    return args


def add_bool_override(
    parser: argparse.ArgumentParser,
    dest: str,
    enable_flag: str,
    disable_flag: str,
    help_text: str,
):
    disable_name = dest
    for prefix in ("enable_", "use_"):
        if disable_name.startswith(prefix):
            disable_name = disable_name[len(prefix) :]
            break
    disable_name = disable_name.replace("_", " ")

    parser.add_argument(f"--{enable_flag}", dest=dest, action="store_true", help=help_text)
    parser.add_argument(
        f"--{disable_flag}",
        dest=dest,
        action="store_false",
        help=f"Disable {disable_name}",
    )
    parser.set_defaults(**{dest: None})


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Lean-SAM2 LVOSv2 inference runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config_file",
        action="append",
        default=None,
        help="YAML config file. Can be passed multiple times; later files override earlier ones.",
    )
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--lvos_root", type=str, default=DEFAULT_LVOS_ROOT)
    parser.add_argument("--meta_json", type=str, default=DEFAULT_META_JSON)
    parser.add_argument("--out_root", type=str, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--device", type=str, default="cuda")
    add_bool_override(
        parser,
        dest="force_fp32",
        enable_flag="force_fp32",
        disable_flag="disable_force_fp32",
        help_text="Force predictor/model to float32",
    )
    add_bool_override(
        parser,
        dest="aligned_seed_enabled",
        enable_flag="enable_aligned_seed",
        disable_flag="disable_aligned_seed",
        help_text="Set Python/NumPy/PyTorch seeds for aligned reproducibility checks",
    )
    parser.add_argument(
        "--aligned_seed",
        type=int,
        default=1234,
        help="Seed used when --enable_aligned_seed is active.",
    )
    add_bool_override(
        parser,
        dest="offload_video_to_cpu",
        enable_flag="offload_video_to_cpu",
        disable_flag="keep_video_on_gpu",
        help_text="Keep decoded video frames on CPU and move frames to GPU on demand",
    )
    add_bool_override(
        parser,
        dest="offload_state_to_cpu",
        enable_flag="offload_state_to_cpu",
        disable_flag="keep_state_on_gpu",
        help_text="Keep inference state tensors on CPU when they are not actively used",
    )
    add_bool_override(
        parser,
        dest="cuda_cleanup_per_video",
        enable_flag="cuda_cleanup_per_video",
        disable_flag="disable_cuda_cleanup_per_video",
        help_text="Run gc and torch.cuda.empty_cache() after each video",
    )
    parser.add_argument(
        "--mem_report_every",
        type=int,
        default=0,
        help="Print CUDA memory at internal per-frame stages every N propagated frames; 0 disables periodic frame logs.",
    )
    parser.add_argument(
        "--aligned_run_mode",
        choices=["speed-only", "full-eval"],
        default="speed-only",
        help="Official-aligned runner mode: speed-only skips internal metrics, full-eval keeps them.",
    )
    parser.add_argument(
        "--aligned_propagate_impl",
        choices=["auto", "plain", "wj"],
        default="auto",
        help="Official-aligned propagate implementation. Standard baseline/combo/cfm use plain; SWR uses wj.",
    )
    parser.add_argument(
        "--python_mem_report",
        action="store_true",
        default=False,
        help="Include tracemalloc Python memory stats in memory reports.",
    )
    parser.add_argument(
        "--module_timing",
        action="store_true",
        default=False,
        help="Collect synchronized image-encoder and memory-attention timing.",
    )
    parser.add_argument(
        "--dump_retained_tokens",
        action="store_true",
        default=False,
        help="Dump retained memory-token indices for paper case-study visualization.",
    )
    parser.add_argument(
        "--dump_frames",
        type=str,
        default="",
        help="Comma-separated propagated frame indices or frame-name stems to dump, e.g. 371,381,391,401.",
    )
    parser.add_argument(
        "--dump_video",
        type=str,
        default="",
        help="Optional video or video_object filter for retained-token dump, e.g. vjppUgbB_2.",
    )
    parser.add_argument(
        "--dump_token_dir",
        type=str,
        default=None,
        help="Directory for retained-token JSONL dumps.",
    )

    parser.add_argument(
        "--video_names",
        type=str,
        default=None,
        help="Comma-separated video names, e.g. 0tCWPOrc,abc123,def456",
    )
    parser.add_argument(
        "--video_list_file",
        type=str,
        default=None,
        help="Text file with one video name per line",
    )
    parser.add_argument(
        "--max_videos",
        type=int,
        default=-1,
        help="Only used when neither --video_names nor --video_list_file is set",
    )
    parser.add_argument(
        "--max_objects_per_video",
        type=int,
        default=-1,
        help="Limit the number of objects per video after sorting by obj_id; -1 keeps all objects",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="baseline",
        choices=[
            "baseline",
            "topk_usage",
            "topk_usage_insurance",
            "topk_usage_anchor",
            "topk_usage_diversity",
            "topk_usage_anchor_diversity",
            "topk_usage_anchor_insurance_diversity",
            "swr",
        ],
    )

    parser.add_argument("--mem_keep_ratio", type=float, default=None)
    add_bool_override(
        parser,
        dest="enable_anchor",
        enable_flag="enable_anchor",
        disable_flag="disable_anchor",
        help_text="Enable anchor-guided TopK fusion",
    )
    parser.add_argument("--anchor_ratio", type=float, default=None)
    parser.add_argument("--anchor_min_tokens", type=int, default=None)
    parser.add_argument("--anchor_max_tokens", type=int, default=None)
    parser.add_argument("--anchor_lambda", type=float, default=None)
    parser.add_argument(
        "--anchor_selection_strategy",
        type=str,
        default=None,
        choices=["topk", "diverse"],
    )
    parser.add_argument(
        "--usage_anchor_fusion_mode",
        type=str,
        default=DEFAULT_USAGE_ANCHOR_FUSION_MODE,
        choices=["mul", "add", "intersect", "union"],
    )
    parser.add_argument("--anchor_debug", action="store_true", default=False)
    parser.add_argument("--anchor_debug_log_every", type=int, default=0)
    parser.add_argument("--anchor_debug_dump_jsonl", type=str, default=None)
    add_bool_override(
        parser,
        dest="enable_insurance",
        enable_flag="enable_insurance",
        disable_flag="disable_insurance",
        help_text="Enable insurance memory bank",
    )
    parser.add_argument("--insurance_occl_thr", type=float, default=None)
    parser.add_argument("--insurance_max_frames", type=int, default=None)
    parser.add_argument("--insurance_debug", action="store_true", default=False)
    parser.add_argument("--insurance_debug_log_every", type=int, default=0)
    parser.add_argument("--insurance_debug_dump_jsonl", type=str, default=None)
    add_bool_override(
        parser,
        dest="enable_diversity_bank",
        enable_flag="enable_diversity_bank",
        disable_flag="disable_diversity_bank",
        help_text="Enable diversity complement tokens",
    )
    parser.add_argument("--diversity_keep_ratio", type=float, default=None)
    parser.add_argument("--diversity_min_tokens", type=int, default=None)
    parser.add_argument("--diversity_max_tokens", type=int, default=None)
    parser.add_argument("--diversity_usage_min", type=float, default=None)
    add_bool_override(
        parser,
        dest="diversity_risk_gate",
        enable_flag="diversity_risk_gate",
        disable_flag="disable_diversity_risk_gate",
        help_text="Enable diversity risk gating",
    )
    parser.add_argument("--diversity_risk_thr", type=float, default=None)
    parser.add_argument("--diversity_debug", action="store_true", default=False)
    parser.add_argument("--diversity_debug_log_every", type=int, default=0)
    parser.add_argument("--diversity_debug_dump_jsonl", type=str, default=None)
    add_bool_override(
        parser,
        dest="enable_cross_frame_merge",
        enable_flag="enable_cross_frame_merge",
        disable_flag="disable_cross_frame_merge",
        help_text="Enable recent near-neighbor cross-frame merge",
    )
    parser.add_argument(
        "--cfm_runtime_profile",
        type=str,
        default=None,
        choices=["current", "original"],
    )
    parser.add_argument(
        "--cfm_arch",
        type=str,
        default=None,
        choices=["per_frame_merge", "persistent_tail_bank"],
    )
    parser.add_argument(
        "--cfm_group_strategy",
        type=str,
        default=None,
        choices=["oldest_first", "local_optimal_nonoverlap"],
    )
    parser.add_argument("--cfm_k_max", type=int, default=None)
    parser.add_argument("--cfm_group_size_max", type=int, default=None)
    parser.add_argument("--cfm_tau_frame", type=float, default=None)
    add_bool_override(
        parser,
        dest="cfm_use_quality_weighted_desc",
        enable_flag="cfm_use_quality_weighted_desc",
        disable_flag="disable_cfm_use_quality_weighted_desc",
        help_text="Prefer quality-weighted frame descriptors when CFM is enabled",
    )
    add_bool_override(
        parser,
        dest="cfm_use_facility_location",
        enable_flag="cfm_use_facility_location",
        disable_flag="disable_cfm_use_facility_location",
        help_text="Enable facility-location destination selection inside CFM",
    )
    parser.add_argument("--cfm_dest_ratio", type=float, default=None)
    parser.add_argument("--cfm_tau_merge", type=float, default=None)
    parser.add_argument("--cfm_rho_newest", type=float, default=None)
    parser.add_argument(
        "--cfm_merge_reducer",
        type=str,
        default=None,
        choices=["attn", "average"],
    )
    add_bool_override(
        parser,
        dest="cfm_direct_merge_all_old_tail",
        enable_flag="cfm_direct_merge_all_old_tail",
        disable_flag="disable_cfm_direct_merge_all_old_tail",
        help_text="Skip CFM group scanning and directly merge the full old non-cond tail into one segment",
    )
    parser.add_argument("--cfm_guard_recent", type=int, default=None)
    parser.add_argument(
        "--cfm_persistent_basis_source",
        type=str,
        default=None,
        choices=["anchor"],
    )
    parser.add_argument("--cfm_persistent_basis_ratio", type=float, default=None)
    parser.add_argument("--cfm_persistent_basis_min_tokens", type=int, default=None)
    parser.add_argument("--cfm_persistent_basis_max_tokens", type=int, default=None)
    parser.add_argument("--cfm_persistent_tail_blend", type=float, default=None)
    parser.add_argument("--cfm_persistent_tail_decay", type=float, default=None)
    parser.add_argument("--cfm_persistent_min_token_saving", type=int, default=None)
    parser.add_argument(
        "--cfm_persistent_min_reduction_ratio", type=float, default=None
    )
    add_bool_override(
        parser,
        dest="cfm_compact_cond_enabled",
        enable_flag="cfm_compact_cond_enabled",
        disable_flag="disable_cfm_compact_cond_enabled",
        help_text="Use a compact explicit representation for conditioning frames inside CFM",
    )
    parser.add_argument("--cfm_compact_cond_min_tokens", type=int, default=None)
    parser.add_argument("--cfm_compact_cond_max_tokens", type=int, default=None)
    parser.add_argument(
        "--cfm_compact_cond_context_expand_ratio", type=float, default=None
    )
    parser.add_argument("--cfm_compact_cond_global_ratio", type=float, default=None)
    parser.add_argument(
        "--cfm_compact_cond_full_refresh_interval", type=int, default=None
    )
    parser.add_argument("--cfm_compact_cond_support_ratio", type=float, default=None)
    parser.add_argument(
        "--cfm_compact_cond_context_min_tokens", type=int, default=None
    )
    parser.add_argument(
        "--cfm_compact_cond_context_min_ratio", type=float, default=None
    )
    parser.add_argument("--cfm_compact_cond_boundary_width", type=int, default=None)
    parser.add_argument(
        "--cfm_compact_cond_boundary_ratio", type=float, default=None
    )
    parser.add_argument(
        "--cfm_compact_cond_boundary_min_tokens", type=int, default=None
    )
    parser.add_argument("--cfm_compact_cond_bucket_tokens", type=str, default=None)
    add_bool_override(
        parser,
        dest="cfm_cond_device_cache_enabled",
        enable_flag="cfm_cond_device_cache_enabled",
        disable_flag="disable_cfm_cond_device_cache_enabled",
        help_text="Cache conditioning memory on device after first materialization",
    )
    add_bool_override(
        parser,
        dest="cfm_compact_latest_enabled",
        enable_flag="cfm_compact_latest_enabled",
        disable_flag="disable_cfm_compact_latest_enabled",
        help_text="Use a compact explicit representation for the latest recent frame inside CFM",
    )
    parser.add_argument("--cfm_compact_latest_ratio", type=float, default=None)
    parser.add_argument("--cfm_compact_latest_min_tokens", type=int, default=None)
    parser.add_argument("--cfm_compact_latest_max_tokens", type=int, default=None)
    parser.add_argument("--cfm_compact_latest_focus_ratio", type=float, default=None)
    parser.add_argument("--cfm_compact_latest_support_ratio", type=float, default=None)
    parser.add_argument(
        "--cfm_compact_latest_context_min_tokens", type=int, default=None
    )
    parser.add_argument(
        "--cfm_compact_latest_context_min_ratio", type=float, default=None
    )
    parser.add_argument("--cfm_compact_latest_boundary_width", type=int, default=None)
    parser.add_argument(
        "--cfm_compact_latest_boundary_ratio", type=float, default=None
    )
    parser.add_argument(
        "--cfm_compact_latest_boundary_min_tokens", type=int, default=None
    )
    parser.add_argument("--cfm_compact_latest_bucket_tokens", type=str, default=None)
    parser.add_argument("--cfm_compact_latest_context_kernel", type=int, default=None)
    parser.add_argument(
        "--cfm_compact_latest_mode",
        type=str,
        default=None,
        choices=[
            "sparse_topk",
            "hybrid_grid",
            "adaptive_grid_maxpool",
            "mask_boundary_context",
            "mask_boundary_context_global_hybrid",
        ],
    )
    parser.add_argument(
        "--cfm_compact_latest_focus_expand_ratio", type=float, default=None
    )
    parser.add_argument(
        "--cfm_compact_latest_global_focus_suppress", type=float, default=None
    )
    parser.add_argument(
        "--cfm_compact_latest_carryover_min_tokens", type=int, default=None
    )
    add_bool_override(
        parser,
        dest="cfm_use_cache",
        enable_flag="cfm_use_cache",
        disable_flag="disable_cfm_use_cache",
        help_text="Enable CFM plan and merged-token cache",
    )
    add_bool_override(
        parser,
        dest="cfm_require_stride1",
        enable_flag="cfm_require_stride1",
        disable_flag="disable_cfm_require_stride1",
        help_text="Require memory_temporal_stride_for_eval == 1 for CFM",
    )
    parser.add_argument(
        "--cfm_expected_obj_ptr_layout",
        type=str,
        default=None,
        choices=["suffix"],
    )
    add_bool_override(
        parser,
        dest="cfm_disable_on_ptr_layout_mismatch",
        enable_flag="cfm_disable_on_ptr_layout_mismatch",
        disable_flag="disable_cfm_disable_on_ptr_layout_mismatch",
        help_text="Disable CFM instead of raising when obj_ptr layout guard fails",
    )
    add_bool_override(
        parser,
        dest="cfm_debug",
        enable_flag="cfm_debug",
        disable_flag="disable_cfm_debug",
        help_text="Enable CFM runtime debug logging",
    )
    parser.add_argument("--cfm_debug_log_every", type=int, default=0)
    parser.add_argument("--cfm_debug_dump_jsonl", type=str, default=None)

    add_bool_override(
        parser,
        dest="enable_ema_history_bank",
        enable_flag="enable_ema_history_bank",
        disable_flag="disable_ema_history_bank",
        help_text="Enable soft-gated EMA history memory bank",
    )
    parser.add_argument(
        "--ema_history_bank_mode",
        type=str,
        default=None,
        choices=["global_broadcast", "fuse_into_latest_old_tail"],
    )
    parser.add_argument("--ema_history_decay", type=float, default=None)
    parser.add_argument("--ema_history_fuse_rho_latest", type=float, default=None)
    add_bool_override(
        parser,
        dest="ema_history_replace_old_tail_in_attn",
        enable_flag="ema_history_replace_old_tail_in_attn",
        disable_flag="disable_ema_history_replace_old_tail_in_attn",
        help_text="Replace non-latest old-tail memory with EMA history during MA read",
    )
    parser.add_argument(
        "--ema_history_update_policy",
        type=str,
        default=None,
        choices=["displaced_latest"],
    )
    add_bool_override(
        parser,
        dest="ema_history_soft_gate",
        enable_flag="ema_history_soft_gate",
        disable_flag="disable_ema_history_soft_gate",
        help_text="Gate EMA updates by occlusion confidence; mask-area gate is optional",
    )
    parser.add_argument("--ema_history_score_thr", type=float, default=None)
    parser.add_argument("--ema_history_score_temp", type=float, default=None)
    parser.add_argument(
        "--ema_history_score_gate",
        type=str,
        default=None,
        choices=["sigmoid", "smooth_zero_sigmoid"],
    )
    parser.add_argument("--ema_history_score_beta", type=float, default=None)
    add_bool_override(
        parser,
        dest="ema_history_resident_prune",
        enable_flag="ema_history_resident_prune",
        disable_flag="disable_ema_history_resident_prune",
        help_text="Physically prune resident old visual memories while preserving obj_ptr",
    )
    add_bool_override(
        parser,
        dest="ema_history_area_gate",
        enable_flag="ema_history_area_gate",
        disable_flag="disable_ema_history_area_gate",
        help_text="Optionally gate EMA updates by mask-area stability; disabled by default",
    )
    parser.add_argument("--ema_history_area_change_thr", type=float, default=None)
    parser.add_argument("--ema_history_area_temp", type=float, default=None)
    parser.add_argument("--ema_history_min_area", type=float, default=None)
    add_bool_override(
        parser,
        dest="ema_history_debug",
        enable_flag="ema_history_debug",
        disable_flag="disable_ema_history_debug",
        help_text="Enable EMA history debug logging",
    )
    parser.add_argument("--ema_history_debug_log_every", type=int, default=0)
    parser.add_argument("--ema_history_debug_dump_jsonl", type=str, default=None)

    add_bool_override(
        parser,
        dest="use_swr",
        enable_flag="use_swr",
        disable_flag="disable_swr",
        help_text="Enable SWR predictor path",
    )
    parser.add_argument("--swr_wb_theta", type=float, default=None)
    parser.add_argument("--swr_theta_obj", type=float, default=None)
    parser.add_argument(
        "--swr_dilation",
        type=int,
        default=None,
        help="Dilate selected SWR window ids by this many 3x3 window-grid steps",
    )
    add_bool_override(
        parser,
        dest="swr_dilate_mask",
        enable_flag="swr_dilate_mask",
        disable_flag="disable_swr_dilate_mask",
        help_text="Dilate predicted SWR masks before converting them to window ids",
    )
    parser.add_argument("--swr_dilate_kernel_size", type=int, default=None)
    parser.add_argument(
        "--swr_window_dump_jsonl",
        type=str,
        default=None,
        help="Optional JSONL path for per-frame SWR selected window ids",
    )
    add_bool_override(
        parser,
        dest="swr_full_fallback_enable",
        enable_flag="swr_full_fallback_enable",
        disable_flag="disable_swr_full_fallback_enable",
        help_text="Enable risk-frame fallback to exact full image encoder",
    )
    parser.add_argument(
        "--swr_full_fallback_every",
        type=int,
        default=None,
        help="Force exact full image encoder every N frames when SWR is enabled; 0 disables periodic fallback.",
    )
    add_bool_override(
        parser,
        dest="swr_full_fallback_on_low_conf",
        enable_flag="swr_full_fallback_on_low_conf",
        disable_flag="disable_swr_full_fallback_on_low_conf",
        help_text="Force exact full image encoder when SWR object score is low",
    )
    add_bool_override(
        parser,
        dest="swr_full_fallback_exact_encoder",
        enable_flag="swr_full_fallback_exact_encoder",
        disable_flag="disable_swr_full_fallback_exact_encoder",
        help_text="Use the exact baseline image encoder path on full-fallback frames",
    )
    parser.add_argument(
        "--swr_full_fallback_area_change_thr",
        type=float,
        default=None,
        help="Force exact full image encoder when mask area relative change exceeds this threshold; <=0 disables.",
    )
    add_bool_override(
        parser,
        dest="swr_anchor_rescue_enable",
        enable_flag="swr_anchor_rescue_enable",
        disable_flag="disable_swr_anchor_rescue",
        help_text="Enable anchor-window rescue for SWR routing",
    )
    parser.add_argument("--swr_anchor_rescue_wb_theta", type=float, default=None)
    parser.add_argument("--swr_anchor_rescue_max_win", type=int, default=None)
    add_bool_override(
        parser,
        dest="swr_anchor_rescue_only_when_risky",
        enable_flag="swr_anchor_rescue_only_when_risky",
        disable_flag="disable_swr_anchor_rescue_only_when_risky",
        help_text="Apply anchor-window rescue only on risky SWR frames",
    )
    add_bool_override(
        parser,
        dest="tarr_delay",
        enable_flag="tarr_delay",
        disable_flag="disable_tarr_delay",
        help_text="Delay TARR affinity handoff by one additional frame",
    )
    parser.add_argument("--swr_bypass_layers", type=str, default=None)
    parser.add_argument("--swr_route_segments", type=str, default=None)
    parser.add_argument(
        "--swr_bypass_adapter_type",
        type=str,
        default="bottleneck",
        choices=["bottleneck", "conv_bottleneck"],
    )
    parser.add_argument("--bypass_ckpt", type=str, default=None)
    parser.add_argument("--swr_log_every", type=int, default=0)
    parser.add_argument("--swr_debug", action="store_true", default=False)
    parser.add_argument(
        "--require_full_lean",
        action="store_true",
        help="Fail unless the complete Lean-SAM2 recipe and bypass weights are active",
    )
    parser.add_argument(
        "--swr_replace_stage2_single_bypass",
        action="store_true",
        default=False,
    )

    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(raw_argv)
    return apply_config_file_overrides(parser, args, raw_argv)


def resolve_mode_config(args: argparse.Namespace) -> Dict[str, Any]:
    mode_defaults = {
        "baseline": {
            "mem_keep_ratio": 1.0,
            "enable_anchor": False,
            "anchor_ratio": DEFAULT_ANCHOR_RATIO,
            "anchor_min_tokens": DEFAULT_ANCHOR_MIN_TOKENS,
            "anchor_max_tokens": DEFAULT_ANCHOR_MAX_TOKENS,
            "anchor_lambda": DEFAULT_ANCHOR_LAMBDA,
            "enable_insurance": False,
            "insurance_occl_thr": DEFAULT_INSURANCE_OCCL_THR,
            "insurance_max_frames": DEFAULT_INSURANCE_MAX_FRAMES,
            "enable_diversity_bank": False,
            "diversity_keep_ratio": DEFAULT_DIVERSITY_KEEP_RATIO,
            "diversity_min_tokens": DEFAULT_DIVERSITY_MIN_TOKENS,
            "diversity_max_tokens": DEFAULT_DIVERSITY_MAX_TOKENS,
            "diversity_usage_min": DEFAULT_DIVERSITY_USAGE_MIN,
            "diversity_risk_gate": False,
            "diversity_risk_thr": DEFAULT_DIVERSITY_RISK_THR,
            "use_swr": False,
            "swr_wb_theta": DEFAULT_SWR_WB_THETA,
        },
        "topk_usage": {
            "mem_keep_ratio": DEFAULT_TOPK_MEM_KEEP_RATIO,
            "enable_anchor": False,
            "anchor_ratio": DEFAULT_ANCHOR_RATIO,
            "anchor_min_tokens": DEFAULT_ANCHOR_MIN_TOKENS,
            "anchor_max_tokens": DEFAULT_ANCHOR_MAX_TOKENS,
            "anchor_lambda": DEFAULT_ANCHOR_LAMBDA,
            "enable_insurance": False,
            "insurance_occl_thr": DEFAULT_INSURANCE_OCCL_THR,
            "insurance_max_frames": DEFAULT_INSURANCE_MAX_FRAMES,
            "enable_diversity_bank": False,
            "diversity_keep_ratio": DEFAULT_DIVERSITY_KEEP_RATIO,
            "diversity_min_tokens": DEFAULT_DIVERSITY_MIN_TOKENS,
            "diversity_max_tokens": DEFAULT_DIVERSITY_MAX_TOKENS,
            "diversity_usage_min": DEFAULT_DIVERSITY_USAGE_MIN,
            "diversity_risk_gate": False,
            "diversity_risk_thr": DEFAULT_DIVERSITY_RISK_THR,
            "use_swr": False,
            "swr_wb_theta": DEFAULT_SWR_WB_THETA,
        },
        "topk_usage_insurance": {
            "mem_keep_ratio": DEFAULT_TOPK_MEM_KEEP_RATIO,
            "enable_anchor": False,
            "anchor_ratio": DEFAULT_ANCHOR_RATIO,
            "anchor_min_tokens": DEFAULT_ANCHOR_MIN_TOKENS,
            "anchor_max_tokens": DEFAULT_ANCHOR_MAX_TOKENS,
            "anchor_lambda": DEFAULT_ANCHOR_LAMBDA,
            "enable_insurance": True,
            "insurance_occl_thr": DEFAULT_INSURANCE_OCCL_THR,
            "insurance_max_frames": DEFAULT_INSURANCE_MAX_FRAMES,
            "enable_diversity_bank": False,
            "diversity_keep_ratio": DEFAULT_DIVERSITY_KEEP_RATIO,
            "diversity_min_tokens": DEFAULT_DIVERSITY_MIN_TOKENS,
            "diversity_max_tokens": DEFAULT_DIVERSITY_MAX_TOKENS,
            "diversity_usage_min": DEFAULT_DIVERSITY_USAGE_MIN,
            "diversity_risk_gate": False,
            "diversity_risk_thr": DEFAULT_DIVERSITY_RISK_THR,
            "use_swr": False,
            "swr_wb_theta": DEFAULT_SWR_WB_THETA,
        },
        "topk_usage_anchor": {
            "mem_keep_ratio": DEFAULT_TOPK_MEM_KEEP_RATIO,
            "enable_anchor": True,
            "anchor_ratio": DEFAULT_ANCHOR_RATIO,
            "anchor_min_tokens": DEFAULT_ANCHOR_MIN_TOKENS,
            "anchor_max_tokens": DEFAULT_ANCHOR_MAX_TOKENS,
            "anchor_lambda": DEFAULT_ANCHOR_LAMBDA,
            "enable_insurance": False,
            "insurance_occl_thr": DEFAULT_INSURANCE_OCCL_THR,
            "insurance_max_frames": DEFAULT_INSURANCE_MAX_FRAMES,
            "enable_diversity_bank": False,
            "diversity_keep_ratio": DEFAULT_DIVERSITY_KEEP_RATIO,
            "diversity_min_tokens": DEFAULT_DIVERSITY_MIN_TOKENS,
            "diversity_max_tokens": DEFAULT_DIVERSITY_MAX_TOKENS,
            "diversity_usage_min": DEFAULT_DIVERSITY_USAGE_MIN,
            "diversity_risk_gate": False,
            "diversity_risk_thr": DEFAULT_DIVERSITY_RISK_THR,
            "use_swr": False,
            "swr_wb_theta": DEFAULT_SWR_WB_THETA,
        },
        "topk_usage_diversity": {
            "mem_keep_ratio": DEFAULT_TOPK_MEM_KEEP_RATIO,
            "enable_anchor": False,
            "anchor_ratio": DEFAULT_ANCHOR_RATIO,
            "anchor_min_tokens": DEFAULT_ANCHOR_MIN_TOKENS,
            "anchor_max_tokens": DEFAULT_ANCHOR_MAX_TOKENS,
            "anchor_lambda": DEFAULT_ANCHOR_LAMBDA,
            "enable_insurance": False,
            "insurance_occl_thr": DEFAULT_INSURANCE_OCCL_THR,
            "insurance_max_frames": DEFAULT_INSURANCE_MAX_FRAMES,
            "enable_diversity_bank": True,
            "diversity_keep_ratio": MODE_DEFAULT_DIVERSITY_KEEP_RATIO,
            "diversity_min_tokens": MODE_DEFAULT_DIVERSITY_MIN_TOKENS,
            "diversity_max_tokens": MODE_DEFAULT_DIVERSITY_MAX_TOKENS,
            "diversity_usage_min": MODE_DEFAULT_DIVERSITY_USAGE_MIN,
            "diversity_risk_gate": False,
            "diversity_risk_thr": DEFAULT_DIVERSITY_RISK_THR,
            "use_swr": False,
            "swr_wb_theta": DEFAULT_SWR_WB_THETA,
        },
        "topk_usage_anchor_diversity": {
            "mem_keep_ratio": DEFAULT_TOPK_MEM_KEEP_RATIO,
            "enable_anchor": True,
            "anchor_ratio": DEFAULT_ANCHOR_RATIO,
            "anchor_min_tokens": DEFAULT_ANCHOR_MIN_TOKENS,
            "anchor_max_tokens": DEFAULT_ANCHOR_MAX_TOKENS,
            "anchor_lambda": DEFAULT_ANCHOR_LAMBDA,
            "enable_insurance": False,
            "insurance_occl_thr": DEFAULT_INSURANCE_OCCL_THR,
            "insurance_max_frames": DEFAULT_INSURANCE_MAX_FRAMES,
            "enable_diversity_bank": True,
            "diversity_keep_ratio": MODE_DEFAULT_DIVERSITY_KEEP_RATIO,
            "diversity_min_tokens": MODE_DEFAULT_DIVERSITY_MIN_TOKENS,
            "diversity_max_tokens": MODE_DEFAULT_DIVERSITY_MAX_TOKENS,
            "diversity_usage_min": MODE_DEFAULT_DIVERSITY_USAGE_MIN,
            "diversity_risk_gate": False,
            "diversity_risk_thr": DEFAULT_DIVERSITY_RISK_THR,
            "use_swr": False,
            "swr_wb_theta": DEFAULT_SWR_WB_THETA,
        },
        "topk_usage_anchor_insurance_diversity": {
            "mem_keep_ratio": DEFAULT_TOPK_MEM_KEEP_RATIO,
            "enable_anchor": True,
            "anchor_ratio": DEFAULT_ANCHOR_RATIO,
            "anchor_min_tokens": DEFAULT_ANCHOR_MIN_TOKENS,
            "anchor_max_tokens": DEFAULT_ANCHOR_MAX_TOKENS,
            "anchor_lambda": DEFAULT_ANCHOR_LAMBDA,
            "enable_insurance": True,
            "insurance_occl_thr": DEFAULT_INSURANCE_OCCL_THR,
            "insurance_max_frames": DEFAULT_INSURANCE_MAX_FRAMES,
            "enable_diversity_bank": True,
            "diversity_keep_ratio": MODE_DEFAULT_DIVERSITY_KEEP_RATIO,
            "diversity_min_tokens": MODE_DEFAULT_DIVERSITY_MIN_TOKENS,
            "diversity_max_tokens": MODE_DEFAULT_DIVERSITY_MAX_TOKENS,
            "diversity_usage_min": MODE_DEFAULT_DIVERSITY_USAGE_MIN,
            "diversity_risk_gate": False,
            "diversity_risk_thr": DEFAULT_DIVERSITY_RISK_THR,
            "use_swr": False,
            "swr_wb_theta": DEFAULT_SWR_WB_THETA,
        },
        "swr": {
            "mem_keep_ratio": 1.0,
            "enable_anchor": False,
            "anchor_ratio": DEFAULT_ANCHOR_RATIO,
            "anchor_min_tokens": DEFAULT_ANCHOR_MIN_TOKENS,
            "anchor_max_tokens": DEFAULT_ANCHOR_MAX_TOKENS,
            "anchor_lambda": DEFAULT_ANCHOR_LAMBDA,
            "enable_insurance": False,
            "insurance_occl_thr": DEFAULT_INSURANCE_OCCL_THR,
            "insurance_max_frames": DEFAULT_INSURANCE_MAX_FRAMES,
            "enable_diversity_bank": False,
            "diversity_keep_ratio": DEFAULT_DIVERSITY_KEEP_RATIO,
            "diversity_min_tokens": DEFAULT_DIVERSITY_MIN_TOKENS,
            "diversity_max_tokens": DEFAULT_DIVERSITY_MAX_TOKENS,
            "diversity_usage_min": DEFAULT_DIVERSITY_USAGE_MIN,
            "diversity_risk_gate": False,
            "diversity_risk_thr": DEFAULT_DIVERSITY_RISK_THR,
            "use_swr": True,
            "swr_wb_theta": DEFAULT_SWR_WB_THETA,
        },
    }

    cfg = dict(mode_defaults[args.mode])
    cfg["swr_dilation"] = 0
    cfg["swr_dilate_mask"] = False
    cfg["swr_dilate_kernel_size"] = 5
    cfg["swr_window_dump_jsonl"] = None
    cfg["dump_retained_tokens"] = bool(getattr(args, "dump_retained_tokens", False))
    cfg["dump_frames"] = str(getattr(args, "dump_frames", "") or "")
    cfg["dump_video"] = str(getattr(args, "dump_video", "") or "")
    cfg["dump_token_dir"] = (
        None
        if getattr(args, "dump_token_dir", None) in (None, "")
        else str(args.dump_token_dir)
    )
    cfg["usage_anchor_fusion_mode"] = DEFAULT_USAGE_ANCHOR_FUSION_MODE
    cfg["swr_theta_obj"] = DEFAULT_SWR_THETA_OBJ
    cfg["tarr_delay"] = bool(getattr(args, "tarr_delay", False))
    cfg["anchor_selection_strategy"] = "topk"
    cfg["enable_cross_frame_merge"] = DEFAULT_ENABLE_CROSS_FRAME_MERGE
    cfg["cfm_runtime_profile"] = DEFAULT_CFM_RUNTIME_PROFILE
    cfg["cfm_arch"] = DEFAULT_CFM_ARCH
    cfg["cfm_group_strategy"] = DEFAULT_CFM_GROUP_STRATEGY
    cfg["cfm_k_max"] = DEFAULT_CFM_K_MAX
    cfg["cfm_group_size_max"] = DEFAULT_CFM_GROUP_SIZE_MAX
    cfg["cfm_tau_frame"] = DEFAULT_CFM_TAU_FRAME
    cfg["cfm_use_quality_weighted_desc"] = DEFAULT_CFM_USE_QUALITY_WEIGHTED_DESC
    cfg["cfm_use_facility_location"] = DEFAULT_CFM_USE_FACILITY_LOCATION
    cfg["cfm_dest_ratio"] = DEFAULT_CFM_DEST_RATIO
    cfg["cfm_tau_merge"] = DEFAULT_CFM_TAU_MERGE
    cfg["cfm_rho_newest"] = DEFAULT_CFM_RHO_NEWEST
    cfg["cfm_merge_reducer"] = DEFAULT_CFM_MERGE_REDUCER
    cfg["cfm_use_cache"] = DEFAULT_CFM_USE_CACHE
    cfg["cfm_direct_merge_all_old_tail"] = DEFAULT_CFM_DIRECT_MERGE_ALL_OLD_TAIL
    cfg["cfm_require_stride1"] = DEFAULT_CFM_REQUIRE_STRIDE1
    cfg["cfm_expected_obj_ptr_layout"] = DEFAULT_CFM_EXPECTED_OBJ_PTR_LAYOUT
    cfg["cfm_disable_on_ptr_layout_mismatch"] = (
        DEFAULT_CFM_DISABLE_ON_PTR_LAYOUT_MISMATCH
    )
    cfg["cfm_guard_recent"] = DEFAULT_CFM_GUARD_RECENT
    cfg["cfm_persistent_basis_source"] = DEFAULT_CFM_PERSISTENT_BASIS_SOURCE
    cfg["cfm_persistent_basis_ratio"] = DEFAULT_CFM_PERSISTENT_BASIS_RATIO
    cfg["cfm_persistent_basis_min_tokens"] = DEFAULT_CFM_PERSISTENT_BASIS_MIN_TOKENS
    cfg["cfm_persistent_basis_max_tokens"] = DEFAULT_CFM_PERSISTENT_BASIS_MAX_TOKENS
    cfg["cfm_persistent_tail_blend"] = DEFAULT_CFM_PERSISTENT_TAIL_BLEND
    cfg["cfm_persistent_tail_decay"] = DEFAULT_CFM_PERSISTENT_TAIL_DECAY
    cfg["cfm_persistent_min_token_saving"] = DEFAULT_CFM_PERSISTENT_MIN_TOKEN_SAVING
    cfg["cfm_persistent_min_reduction_ratio"] = (
        DEFAULT_CFM_PERSISTENT_MIN_REDUCTION_RATIO
    )
    cfg["cfm_compact_cond_enabled"] = DEFAULT_CFM_COMPACT_COND_ENABLED
    cfg["cfm_compact_cond_min_tokens"] = DEFAULT_CFM_COMPACT_COND_MIN_TOKENS
    cfg["cfm_compact_cond_max_tokens"] = DEFAULT_CFM_COMPACT_COND_MAX_TOKENS
    cfg["cfm_compact_cond_context_expand_ratio"] = (
        DEFAULT_CFM_COMPACT_COND_CONTEXT_EXPAND_RATIO
    )
    cfg["cfm_compact_cond_global_ratio"] = DEFAULT_CFM_COMPACT_COND_GLOBAL_RATIO
    cfg["cfm_compact_cond_full_refresh_interval"] = (
        DEFAULT_CFM_COMPACT_COND_FULL_REFRESH_INTERVAL
    )
    cfg["cfm_compact_cond_support_ratio"] = DEFAULT_CFM_COMPACT_COND_SUPPORT_RATIO
    cfg["cfm_compact_cond_context_min_tokens"] = (
        DEFAULT_CFM_COMPACT_COND_CONTEXT_MIN_TOKENS
    )
    cfg["cfm_compact_cond_context_min_ratio"] = (
        DEFAULT_CFM_COMPACT_COND_CONTEXT_MIN_RATIO
    )
    cfg["cfm_compact_cond_boundary_width"] = (
        DEFAULT_CFM_COMPACT_COND_BOUNDARY_WIDTH
    )
    cfg["cfm_compact_cond_boundary_ratio"] = (
        DEFAULT_CFM_COMPACT_COND_BOUNDARY_RATIO
    )
    cfg["cfm_compact_cond_boundary_min_tokens"] = (
        DEFAULT_CFM_COMPACT_COND_BOUNDARY_MIN_TOKENS
    )
    cfg["cfm_compact_cond_bucket_tokens"] = (
        DEFAULT_CFM_COMPACT_COND_BUCKET_TOKENS
    )
    cfg["cfm_cond_device_cache_enabled"] = DEFAULT_CFM_COND_DEVICE_CACHE_ENABLED
    cfg["cfm_compact_latest_enabled"] = DEFAULT_CFM_COMPACT_LATEST_ENABLED
    cfg["cfm_compact_latest_ratio"] = DEFAULT_CFM_COMPACT_LATEST_RATIO
    cfg["cfm_compact_latest_min_tokens"] = DEFAULT_CFM_COMPACT_LATEST_MIN_TOKENS
    cfg["cfm_compact_latest_max_tokens"] = DEFAULT_CFM_COMPACT_LATEST_MAX_TOKENS
    cfg["cfm_compact_latest_focus_ratio"] = DEFAULT_CFM_COMPACT_LATEST_FOCUS_RATIO
    cfg["cfm_compact_latest_support_ratio"] = (
        DEFAULT_CFM_COMPACT_LATEST_SUPPORT_RATIO
    )
    cfg["cfm_compact_latest_context_min_tokens"] = (
        DEFAULT_CFM_COMPACT_LATEST_CONTEXT_MIN_TOKENS
    )
    cfg["cfm_compact_latest_context_min_ratio"] = (
        DEFAULT_CFM_COMPACT_LATEST_CONTEXT_MIN_RATIO
    )
    cfg["cfm_compact_latest_boundary_width"] = (
        DEFAULT_CFM_COMPACT_LATEST_BOUNDARY_WIDTH
    )
    cfg["cfm_compact_latest_boundary_ratio"] = (
        DEFAULT_CFM_COMPACT_LATEST_BOUNDARY_RATIO
    )
    cfg["cfm_compact_latest_boundary_min_tokens"] = (
        DEFAULT_CFM_COMPACT_LATEST_BOUNDARY_MIN_TOKENS
    )
    cfg["cfm_compact_latest_bucket_tokens"] = (
        DEFAULT_CFM_COMPACT_LATEST_BUCKET_TOKENS
    )
    cfg["cfm_compact_latest_context_kernel"] = (
        DEFAULT_CFM_COMPACT_LATEST_CONTEXT_KERNEL
    )
    cfg["cfm_compact_latest_mode"] = DEFAULT_CFM_COMPACT_LATEST_MODE
    cfg["cfm_compact_latest_focus_expand_ratio"] = (
        DEFAULT_CFM_COMPACT_LATEST_FOCUS_EXPAND_RATIO
    )
    cfg["cfm_compact_latest_global_focus_suppress"] = (
        DEFAULT_CFM_COMPACT_LATEST_GLOBAL_FOCUS_SUPPRESS
    )
    cfg["cfm_compact_latest_carryover_min_tokens"] = (
        DEFAULT_CFM_COMPACT_LATEST_CARRYOVER_MIN_TOKENS
    )
    cfg["enable_ema_history_bank"] = DEFAULT_ENABLE_EMA_HISTORY_BANK
    cfg["ema_history_bank_mode"] = DEFAULT_EMA_HISTORY_BANK_MODE
    cfg["ema_history_decay"] = DEFAULT_EMA_HISTORY_DECAY
    cfg["ema_history_fuse_rho_latest"] = DEFAULT_EMA_HISTORY_FUSE_RHO_LATEST
    cfg["ema_history_replace_old_tail_in_attn"] = (
        DEFAULT_EMA_HISTORY_REPLACE_OLD_TAIL_IN_ATTN
    )
    cfg["ema_history_update_policy"] = DEFAULT_EMA_HISTORY_UPDATE_POLICY
    cfg["ema_history_soft_gate"] = DEFAULT_EMA_HISTORY_SOFT_GATE
    cfg["ema_history_score_thr"] = DEFAULT_EMA_HISTORY_SCORE_THR
    cfg["ema_history_score_temp"] = DEFAULT_EMA_HISTORY_SCORE_TEMP
    cfg["ema_history_score_gate"] = DEFAULT_EMA_HISTORY_SCORE_GATE
    cfg["ema_history_score_beta"] = DEFAULT_EMA_HISTORY_SCORE_BETA
    cfg["ema_history_resident_prune"] = DEFAULT_EMA_HISTORY_RESIDENT_PRUNE
    cfg["ema_history_area_gate"] = DEFAULT_EMA_HISTORY_AREA_GATE
    cfg["ema_history_area_change_thr"] = DEFAULT_EMA_HISTORY_AREA_CHANGE_THR
    cfg["ema_history_area_temp"] = DEFAULT_EMA_HISTORY_AREA_TEMP
    cfg["ema_history_min_area"] = DEFAULT_EMA_HISTORY_MIN_AREA
    cfg["ema_history_debug_enabled"] = DEFAULT_EMA_HISTORY_DEBUG
    cfg["ema_history_debug_log_every"] = DEFAULT_EMA_HISTORY_DEBUG_LOG_EVERY
    cfg["ema_history_debug_dump_jsonl"] = DEFAULT_EMA_HISTORY_DEBUG_DUMP_JSONL

    if args.mem_keep_ratio is not None:
        cfg["mem_keep_ratio"] = float(args.mem_keep_ratio)
    if args.enable_anchor is not None:
        cfg["enable_anchor"] = bool(args.enable_anchor)
    if args.anchor_ratio is not None:
        cfg["anchor_ratio"] = float(args.anchor_ratio)
    if args.anchor_min_tokens is not None:
        cfg["anchor_min_tokens"] = int(args.anchor_min_tokens)
    if args.anchor_max_tokens is not None:
        cfg["anchor_max_tokens"] = int(args.anchor_max_tokens)
    if args.anchor_lambda is not None:
        cfg["anchor_lambda"] = float(args.anchor_lambda)
    if args.anchor_selection_strategy is not None:
        cfg["anchor_selection_strategy"] = str(args.anchor_selection_strategy).strip().lower()
    if args.usage_anchor_fusion_mode is not None:
        cfg["usage_anchor_fusion_mode"] = str(
            args.usage_anchor_fusion_mode
        ).strip().lower()
    if args.enable_insurance is not None:
        cfg["enable_insurance"] = bool(args.enable_insurance)
    if args.insurance_occl_thr is not None:
        cfg["insurance_occl_thr"] = float(args.insurance_occl_thr)
    if args.insurance_max_frames is not None:
        cfg["insurance_max_frames"] = int(args.insurance_max_frames)
    cfg["insurance_debug_enabled"] = bool(
        args.insurance_debug
        or int(getattr(args, "insurance_debug_log_every", 0) or 0) > 0
        or bool(getattr(args, "insurance_debug_dump_jsonl", None))
    )
    cfg["insurance_debug_log_every"] = max(
        0, int(getattr(args, "insurance_debug_log_every", 0) or 0)
    )
    cfg["insurance_debug_dump_jsonl"] = (
        None
        if getattr(args, "insurance_debug_dump_jsonl", None) in (None, "")
        else str(args.insurance_debug_dump_jsonl)
    )
    if args.enable_diversity_bank is not None:
        cfg["enable_diversity_bank"] = bool(args.enable_diversity_bank)
    if args.diversity_keep_ratio is not None:
        cfg["diversity_keep_ratio"] = float(args.diversity_keep_ratio)
    if args.diversity_min_tokens is not None:
        cfg["diversity_min_tokens"] = int(args.diversity_min_tokens)
    if args.diversity_max_tokens is not None:
        cfg["diversity_max_tokens"] = int(args.diversity_max_tokens)
    if args.diversity_usage_min is not None:
        cfg["diversity_usage_min"] = float(args.diversity_usage_min)
    if args.diversity_risk_gate is not None:
        cfg["diversity_risk_gate"] = bool(args.diversity_risk_gate)
    if args.diversity_risk_thr is not None:
        cfg["diversity_risk_thr"] = float(args.diversity_risk_thr)
    if args.use_swr is not None:
        cfg["use_swr"] = bool(args.use_swr)
    if args.swr_wb_theta is not None:
        cfg["swr_wb_theta"] = float(args.swr_wb_theta)
    if args.swr_theta_obj is not None:
        cfg["swr_theta_obj"] = float(args.swr_theta_obj)
    if args.swr_dilation is not None:
        cfg["swr_dilation"] = int(args.swr_dilation)
    if args.swr_dilate_mask is not None:
        cfg["swr_dilate_mask"] = bool(args.swr_dilate_mask)
    if args.swr_dilate_kernel_size is not None:
        cfg["swr_dilate_kernel_size"] = int(args.swr_dilate_kernel_size)
    if args.swr_window_dump_jsonl is not None:
        cfg["swr_window_dump_jsonl"] = str(args.swr_window_dump_jsonl)
    if args.enable_cross_frame_merge is not None:
        cfg["enable_cross_frame_merge"] = bool(args.enable_cross_frame_merge)
    if args.cfm_runtime_profile is not None:
        cfg["cfm_runtime_profile"] = str(args.cfm_runtime_profile).strip().lower()
    if args.cfm_arch is not None:
        cfg["cfm_arch"] = str(args.cfm_arch).strip().lower()
    if args.cfm_group_strategy is not None:
        cfg["cfm_group_strategy"] = str(args.cfm_group_strategy).strip().lower()
    if args.cfm_k_max is not None:
        cfg["cfm_k_max"] = int(args.cfm_k_max)
    if args.cfm_group_size_max is not None:
        cfg["cfm_group_size_max"] = int(args.cfm_group_size_max)
    if args.cfm_tau_frame is not None:
        cfg["cfm_tau_frame"] = float(args.cfm_tau_frame)
    if args.cfm_use_quality_weighted_desc is not None:
        cfg["cfm_use_quality_weighted_desc"] = bool(
            args.cfm_use_quality_weighted_desc
        )
    if args.cfm_use_facility_location is not None:
        cfg["cfm_use_facility_location"] = bool(args.cfm_use_facility_location)
    if args.cfm_dest_ratio is not None:
        cfg["cfm_dest_ratio"] = float(args.cfm_dest_ratio)
    if args.cfm_tau_merge is not None:
        cfg["cfm_tau_merge"] = float(args.cfm_tau_merge)
    if args.cfm_rho_newest is not None:
        cfg["cfm_rho_newest"] = float(args.cfm_rho_newest)
    if args.cfm_merge_reducer is not None:
        cfg["cfm_merge_reducer"] = str(args.cfm_merge_reducer).strip().lower()
    if args.cfm_direct_merge_all_old_tail is not None:
        cfg["cfm_direct_merge_all_old_tail"] = bool(
            args.cfm_direct_merge_all_old_tail
        )
    if args.cfm_guard_recent is not None:
        cfg["cfm_guard_recent"] = int(args.cfm_guard_recent)
    if args.cfm_persistent_basis_source is not None:
        cfg["cfm_persistent_basis_source"] = str(
            args.cfm_persistent_basis_source
        ).strip().lower()
    if args.cfm_persistent_basis_ratio is not None:
        cfg["cfm_persistent_basis_ratio"] = float(args.cfm_persistent_basis_ratio)
    if args.cfm_persistent_basis_min_tokens is not None:
        cfg["cfm_persistent_basis_min_tokens"] = int(
            args.cfm_persistent_basis_min_tokens
        )
    if args.cfm_persistent_basis_max_tokens is not None:
        cfg["cfm_persistent_basis_max_tokens"] = int(
            args.cfm_persistent_basis_max_tokens
        )
    if args.cfm_persistent_tail_blend is not None:
        cfg["cfm_persistent_tail_blend"] = float(args.cfm_persistent_tail_blend)
    if args.cfm_persistent_tail_decay is not None:
        cfg["cfm_persistent_tail_decay"] = float(args.cfm_persistent_tail_decay)
    if args.cfm_persistent_min_token_saving is not None:
        cfg["cfm_persistent_min_token_saving"] = int(
            args.cfm_persistent_min_token_saving
        )
    if args.cfm_persistent_min_reduction_ratio is not None:
        cfg["cfm_persistent_min_reduction_ratio"] = float(
            args.cfm_persistent_min_reduction_ratio
        )
    if args.cfm_compact_cond_enabled is not None:
        cfg["cfm_compact_cond_enabled"] = bool(args.cfm_compact_cond_enabled)
    if args.cfm_compact_cond_min_tokens is not None:
        cfg["cfm_compact_cond_min_tokens"] = int(args.cfm_compact_cond_min_tokens)
    if args.cfm_compact_cond_max_tokens is not None:
        cfg["cfm_compact_cond_max_tokens"] = int(args.cfm_compact_cond_max_tokens)
    if args.cfm_compact_cond_context_expand_ratio is not None:
        cfg["cfm_compact_cond_context_expand_ratio"] = float(
            args.cfm_compact_cond_context_expand_ratio
        )
    if args.cfm_compact_cond_global_ratio is not None:
        cfg["cfm_compact_cond_global_ratio"] = float(
            args.cfm_compact_cond_global_ratio
        )
    if args.cfm_compact_cond_full_refresh_interval is not None:
        cfg["cfm_compact_cond_full_refresh_interval"] = int(
            args.cfm_compact_cond_full_refresh_interval
        )
    if args.cfm_compact_cond_support_ratio is not None:
        cfg["cfm_compact_cond_support_ratio"] = float(
            args.cfm_compact_cond_support_ratio
        )
    if args.cfm_compact_cond_context_min_tokens is not None:
        cfg["cfm_compact_cond_context_min_tokens"] = int(
            args.cfm_compact_cond_context_min_tokens
        )
    if args.cfm_compact_cond_context_min_ratio is not None:
        cfg["cfm_compact_cond_context_min_ratio"] = float(
            args.cfm_compact_cond_context_min_ratio
        )
    if args.cfm_compact_cond_boundary_width is not None:
        cfg["cfm_compact_cond_boundary_width"] = int(
            args.cfm_compact_cond_boundary_width
        )
    if args.cfm_compact_cond_boundary_ratio is not None:
        cfg["cfm_compact_cond_boundary_ratio"] = float(
            args.cfm_compact_cond_boundary_ratio
        )
    if args.cfm_compact_cond_boundary_min_tokens is not None:
        cfg["cfm_compact_cond_boundary_min_tokens"] = int(
            args.cfm_compact_cond_boundary_min_tokens
        )
    if args.cfm_compact_cond_bucket_tokens is not None:
        cfg["cfm_compact_cond_bucket_tokens"] = str(
            args.cfm_compact_cond_bucket_tokens
        ).strip()
    if args.cfm_cond_device_cache_enabled is not None:
        cfg["cfm_cond_device_cache_enabled"] = bool(
            args.cfm_cond_device_cache_enabled
        )
    if args.cfm_compact_latest_enabled is not None:
        cfg["cfm_compact_latest_enabled"] = bool(args.cfm_compact_latest_enabled)
    if args.cfm_compact_latest_ratio is not None:
        cfg["cfm_compact_latest_ratio"] = float(args.cfm_compact_latest_ratio)
    if args.cfm_compact_latest_min_tokens is not None:
        cfg["cfm_compact_latest_min_tokens"] = int(
            args.cfm_compact_latest_min_tokens
        )
    if args.cfm_compact_latest_max_tokens is not None:
        cfg["cfm_compact_latest_max_tokens"] = int(
            args.cfm_compact_latest_max_tokens
        )
    if args.cfm_compact_latest_focus_ratio is not None:
        cfg["cfm_compact_latest_focus_ratio"] = float(
            args.cfm_compact_latest_focus_ratio
        )
    if args.cfm_compact_latest_support_ratio is not None:
        cfg["cfm_compact_latest_support_ratio"] = float(
            args.cfm_compact_latest_support_ratio
        )
    if args.cfm_compact_latest_context_min_tokens is not None:
        cfg["cfm_compact_latest_context_min_tokens"] = int(
            args.cfm_compact_latest_context_min_tokens
        )
    if args.cfm_compact_latest_context_min_ratio is not None:
        cfg["cfm_compact_latest_context_min_ratio"] = float(
            args.cfm_compact_latest_context_min_ratio
        )
    if args.cfm_compact_latest_boundary_width is not None:
        cfg["cfm_compact_latest_boundary_width"] = int(
            args.cfm_compact_latest_boundary_width
        )
    if args.cfm_compact_latest_boundary_ratio is not None:
        cfg["cfm_compact_latest_boundary_ratio"] = float(
            args.cfm_compact_latest_boundary_ratio
        )
    if args.cfm_compact_latest_boundary_min_tokens is not None:
        cfg["cfm_compact_latest_boundary_min_tokens"] = int(
            args.cfm_compact_latest_boundary_min_tokens
        )
    if args.cfm_compact_latest_bucket_tokens is not None:
        cfg["cfm_compact_latest_bucket_tokens"] = str(
            args.cfm_compact_latest_bucket_tokens
        ).strip()
    if args.cfm_compact_latest_context_kernel is not None:
        cfg["cfm_compact_latest_context_kernel"] = int(
            args.cfm_compact_latest_context_kernel
        )
    if args.cfm_compact_latest_mode is not None:
        cfg["cfm_compact_latest_mode"] = str(
            args.cfm_compact_latest_mode
        ).strip().lower()
    if args.cfm_compact_latest_focus_expand_ratio is not None:
        cfg["cfm_compact_latest_focus_expand_ratio"] = float(
            args.cfm_compact_latest_focus_expand_ratio
        )
    if args.cfm_compact_latest_global_focus_suppress is not None:
        cfg["cfm_compact_latest_global_focus_suppress"] = float(
            args.cfm_compact_latest_global_focus_suppress
        )
    if args.cfm_compact_latest_carryover_min_tokens is not None:
        cfg["cfm_compact_latest_carryover_min_tokens"] = int(
            args.cfm_compact_latest_carryover_min_tokens
        )
    if args.cfm_use_cache is not None:
        cfg["cfm_use_cache"] = bool(args.cfm_use_cache)
    if args.cfm_require_stride1 is not None:
        cfg["cfm_require_stride1"] = bool(args.cfm_require_stride1)
    if args.cfm_expected_obj_ptr_layout is not None:
        cfg["cfm_expected_obj_ptr_layout"] = str(
            args.cfm_expected_obj_ptr_layout
        ).strip().lower()
    if args.cfm_disable_on_ptr_layout_mismatch is not None:
        cfg["cfm_disable_on_ptr_layout_mismatch"] = bool(
            args.cfm_disable_on_ptr_layout_mismatch
        )

    cfg["topk_enabled"] = bool(cfg["mem_keep_ratio"] < 0.999999)
    cfg["swr_bypass_layers"] = parse_int_list(args.swr_bypass_layers)
    cfg["swr_route_segments"] = (
        None
        if getattr(args, "swr_route_segments", None) in (None, "")
        else str(args.swr_route_segments).strip()
    )
    cfg["swr_bypass_adapter_type"] = str(
        getattr(args, "swr_bypass_adapter_type", "bottleneck") or "bottleneck"
    ).strip().lower()
    cfg["swr_full_fallback_enable"] = bool(
        getattr(args, "swr_full_fallback_enable", False)
    )
    cfg["swr_full_fallback_every"] = int(
        getattr(args, "swr_full_fallback_every", 0) or 0
    )
    cfg["swr_full_fallback_on_low_conf"] = bool(
        getattr(args, "swr_full_fallback_on_low_conf", False)
    )
    cfg["swr_full_fallback_exact_encoder"] = bool(
        getattr(args, "swr_full_fallback_exact_encoder", False)
    )
    cfg["swr_full_fallback_area_change_thr"] = float(
        getattr(args, "swr_full_fallback_area_change_thr", 0.0) or 0.0
    )
    cfg["swr_anchor_rescue_enable"] = bool(
        getattr(args, "swr_anchor_rescue_enable", False)
    )
    cfg["swr_anchor_rescue_wb_theta"] = float(
        getattr(args, "swr_anchor_rescue_wb_theta", 0.5) or 0.5
    )
    cfg["swr_anchor_rescue_max_win"] = int(
        getattr(args, "swr_anchor_rescue_max_win", 0) or 0
    )
    _swr_anchor_rescue_only_when_risky = getattr(
        args, "swr_anchor_rescue_only_when_risky", None
    )
    cfg["swr_anchor_rescue_only_when_risky"] = (
        True
        if _swr_anchor_rescue_only_when_risky is None
        else bool(_swr_anchor_rescue_only_when_risky)
    )
    cfg["anchor_debug_enabled"] = bool(
        args.anchor_debug
        or int(getattr(args, "anchor_debug_log_every", 0) or 0) > 0
        or bool(getattr(args, "anchor_debug_dump_jsonl", None))
    )
    cfg["anchor_debug_log_every"] = max(
        0, int(getattr(args, "anchor_debug_log_every", 0) or 0)
    )
    cfg["anchor_debug_dump_jsonl"] = (
        None
        if getattr(args, "anchor_debug_dump_jsonl", None) in (None, "")
        else str(args.anchor_debug_dump_jsonl)
    )
    cfg["diversity_debug_enabled"] = bool(
        args.diversity_debug
        or int(getattr(args, "diversity_debug_log_every", 0) or 0) > 0
        or bool(getattr(args, "diversity_debug_dump_jsonl", None))
    )
    cfg["diversity_debug_log_every"] = max(
        0, int(getattr(args, "diversity_debug_log_every", 0) or 0)
    )
    cfg["diversity_debug_dump_jsonl"] = (
        None
        if getattr(args, "diversity_debug_dump_jsonl", None) in (None, "")
        else str(args.diversity_debug_dump_jsonl)
    )
    cfg["cfm_debug_enabled"] = bool(
        bool(getattr(args, "cfm_debug", False))
        or int(getattr(args, "cfm_debug_log_every", 0) or 0) > 0
        or bool(getattr(args, "cfm_debug_dump_jsonl", None))
    )
    cfg["cfm_debug_log_every"] = max(
        0, int(getattr(args, "cfm_debug_log_every", 0) or 0)
    )
    cfg["cfm_debug_dump_jsonl"] = (
        None
        if getattr(args, "cfm_debug_dump_jsonl", None) in (None, "")
        else str(args.cfm_debug_dump_jsonl)
    )
    if args.enable_ema_history_bank is not None:
        cfg["enable_ema_history_bank"] = bool(args.enable_ema_history_bank)
    if args.ema_history_bank_mode is not None:
        cfg["ema_history_bank_mode"] = str(args.ema_history_bank_mode).strip().lower()
    if args.ema_history_decay is not None:
        cfg["ema_history_decay"] = float(args.ema_history_decay)
    if args.ema_history_fuse_rho_latest is not None:
        cfg["ema_history_fuse_rho_latest"] = float(args.ema_history_fuse_rho_latest)
    if args.ema_history_replace_old_tail_in_attn is not None:
        cfg["ema_history_replace_old_tail_in_attn"] = bool(
            args.ema_history_replace_old_tail_in_attn
        )
    if args.ema_history_update_policy is not None:
        cfg["ema_history_update_policy"] = str(
            args.ema_history_update_policy
        ).strip().lower()
    if args.ema_history_soft_gate is not None:
        cfg["ema_history_soft_gate"] = bool(args.ema_history_soft_gate)
    if args.ema_history_score_thr is not None:
        cfg["ema_history_score_thr"] = float(args.ema_history_score_thr)
    if args.ema_history_score_temp is not None:
        cfg["ema_history_score_temp"] = float(args.ema_history_score_temp)
    if getattr(args, "ema_history_score_gate", None) is not None:
        cfg["ema_history_score_gate"] = str(args.ema_history_score_gate).strip()
    if getattr(args, "ema_history_score_beta", None) is not None:
        cfg["ema_history_score_beta"] = float(args.ema_history_score_beta)
    if getattr(args, "ema_history_resident_prune", None) is not None:
        cfg["ema_history_resident_prune"] = bool(args.ema_history_resident_prune)
    if args.ema_history_area_gate is not None:
        cfg["ema_history_area_gate"] = bool(args.ema_history_area_gate)
    if args.ema_history_area_change_thr is not None:
        cfg["ema_history_area_change_thr"] = float(args.ema_history_area_change_thr)
    if args.ema_history_area_temp is not None:
        cfg["ema_history_area_temp"] = float(args.ema_history_area_temp)
    if args.ema_history_min_area is not None:
        cfg["ema_history_min_area"] = float(args.ema_history_min_area)
    cfg["ema_history_debug_enabled"] = bool(
        bool(getattr(args, "ema_history_debug", False))
        or int(getattr(args, "ema_history_debug_log_every", 0) or 0) > 0
        or bool(getattr(args, "ema_history_debug_dump_jsonl", None))
    )
    cfg["ema_history_debug_log_every"] = max(
        0, int(getattr(args, "ema_history_debug_log_every", 0) or 0)
    )
    cfg["ema_history_debug_dump_jsonl"] = (
        None
        if getattr(args, "ema_history_debug_dump_jsonl", None) in (None, "")
        else str(args.ema_history_debug_dump_jsonl)
    )
    return cfg


def find_workspace_root() -> Optional[Path]:
    search_roots = [Path(__file__).resolve().parent, Path.cwd()]
    seen = set()
    for root in search_roots:
        for cand in [root, *root.parents]:
            if cand in seen:
                continue
            seen.add(cand)
            if (cand / "sam2" / "build_sam.py").exists():
                return cand
    return None


def ensure_local_sam2_import():
    workspace_root = find_workspace_root()
    if workspace_root is not None:
        text = str(workspace_root)
        if text not in sys.path:
            sys.path.insert(0, text)
    import sam2  # noqa

    return sam2


def normalize_config_name(raw_config: str, sam2_pkg_dir: Path) -> str:
    config_text = str(raw_config).strip()
    if not config_text:
        die("Empty --config")

    config_dir = sam2_pkg_dir / "configs"
    norm = config_text.replace("\\", "/")
    path_obj = Path(config_text)

    def as_hydra_name(path_value: Path) -> Optional[str]:
        try:
            rel = path_value.resolve().relative_to(config_dir.resolve())
            return str(rel).replace("\\", "/")
        except Exception:
            return None

    if path_obj.exists():
        hydra_name = as_hydra_name(path_obj)
        if hydra_name is not None:
            return hydra_name

    marker = "/configs/"
    if marker in norm:
        return norm.split(marker, 1)[1]
    if norm.startswith("configs/"):
        return norm[8:]

    candidates = []
    basename = Path(norm).name
    if basename:
        for match in config_dir.rglob(basename):
            hydra_name = as_hydra_name(match)
            if hydra_name is not None:
                candidates.append(hydra_name)
    candidates = unique_keep_order(candidates)
    if len(candidates) == 1:
        return candidates[0]

    guess = (config_dir / norm).resolve()
    hydra_name = as_hydra_name(guess)
    if hydra_name is not None and guess.exists():
        return hydra_name

    return norm


def ensure_exists(path_value: Path, name: str):
    if not path_value.exists():
        die(f"Missing {name}: {path_value}")


def build_summary(
    rows: List[Dict[str, Any]],
    timing_rows: List[Dict[str, Any]],
    total_prop_frames: int,
    total_video_frames: int,
    total_eval_frames: int,
    mode: str,
    resolved_config_name: str,
) -> Dict[str, Any]:
    valid_rows = [row for row in rows if int(row["n_frames"]) > 0]
    mean_j = float(np.mean([row["J"] for row in valid_rows])) if valid_rows else 0.0
    mean_f = float(np.mean([row["F"] for row in valid_rows])) if valid_rows else 0.0
    mean_jf = 0.5 * (mean_j + mean_f)
    total_init_time_sec = float(sum(row["init_time_sec"] for row in timing_rows))
    total_prop_only_time_sec = float(sum(row["prop_only_time_sec"] for row in timing_rows))
    total_save_io_time_sec = float(sum(row["save_io_time_sec"] for row in timing_rows))
    total_eval_time_sec = float(sum(row["eval_time_sec"] for row in timing_rows))
    total_image_encoder_time_sec = float(
        sum(row.get("image_encoder_time_sec", 0.0) for row in timing_rows)
    )
    total_memory_attention_time_sec = float(
        sum(row.get("memory_attention_time_sec", 0.0) for row in timing_rows)
    )
    total_memory_attention_kernel_time_sec = float(
        sum(row.get("memory_attention_kernel_time_sec", 0.0) for row in timing_rows)
    )
    total_memory_attention_path_time_sec = float(
        sum(row.get("memory_attention_path_time_sec", 0.0) for row in timing_rows)
    )
    total_video_pipeline_time_sec = float(
        sum(row["video_pipeline_time_sec"] for row in timing_rows)
    )
    avg_prop_only_fps = (
        float(total_prop_frames) / total_prop_only_time_sec
        if total_prop_only_time_sec > 0
        else 0.0
    )
    avg_video_pipeline_fps = (
        float(total_prop_frames) / total_video_pipeline_time_sec
        if total_video_pipeline_time_sec > 0
        else 0.0
    )
    return {
        "mode": mode,
        "resolved_config": resolved_config_name,
        "num_videos": len(timing_rows),
        "num_objects": len(valid_rows),
        "total_frames": int(total_prop_frames),
        "total_prop_frames": int(total_prop_frames),
        "total_video_frames": int(total_video_frames),
        "total_eval_frames": int(total_eval_frames),
        "mean_J": mean_j,
        "mean_F": mean_f,
        "mean_JF": mean_jf,
        "total_time_sec": total_video_pipeline_time_sec,
        "prop_time_sec": total_prop_only_time_sec,
        "total_init_time_sec": total_init_time_sec,
        "total_prop_only_time_sec": total_prop_only_time_sec,
        "total_save_io_time_sec": total_save_io_time_sec,
        "total_eval_time_sec": total_eval_time_sec,
        "total_image_encoder_time_sec": total_image_encoder_time_sec,
        "total_memory_attention_time_sec": total_memory_attention_time_sec,
        "total_memory_attention_kernel_time_sec": total_memory_attention_kernel_time_sec,
        "total_memory_attention_path_time_sec": total_memory_attention_path_time_sec,
        "total_video_pipeline_time_sec": total_video_pipeline_time_sec,
        "avg_prop_fps": avg_prop_only_fps,
        "avg_prop_only_fps": avg_prop_only_fps,
        "avg_video_pipeline_fps": avg_video_pipeline_fps,
    }


def main():
    args = parse_args()
    mode_cfg = resolve_mode_config(args)
    mode_cfg["mode"] = args.mode

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = make_run_dir(out_root, args.mode)
    if mode_cfg.get("anchor_debug_enabled", False) and not mode_cfg.get(
        "anchor_debug_dump_jsonl", None
    ):
        mode_cfg["anchor_debug_dump_jsonl"] = str(run_dir / "anchor_debug.jsonl")
    if mode_cfg.get("insurance_debug_enabled", False) and not mode_cfg.get(
        "insurance_debug_dump_jsonl", None
    ):
        mode_cfg["insurance_debug_dump_jsonl"] = str(run_dir / "insurance_debug.jsonl")
    if mode_cfg.get("diversity_debug_enabled", False) and not mode_cfg.get(
        "diversity_debug_dump_jsonl", None
    ):
        mode_cfg["diversity_debug_dump_jsonl"] = str(run_dir / "diversity_debug.jsonl")
    if mode_cfg.get("cfm_debug_enabled", False) and not mode_cfg.get(
        "cfm_debug_dump_jsonl", None
    ):
        mode_cfg["cfm_debug_dump_jsonl"] = str(run_dir / "cfm_debug.jsonl")
    if mode_cfg.get("ema_history_debug_enabled", False) and not mode_cfg.get(
        "ema_history_debug_dump_jsonl", None
    ):
        mode_cfg["ema_history_debug_dump_jsonl"] = str(
            run_dir / "ema_history_debug.jsonl"
        )
    args.anchor_debug = bool(mode_cfg.get("anchor_debug_enabled", False))
    args.anchor_debug_log_every = int(mode_cfg.get("anchor_debug_log_every", 0))
    args.anchor_debug_dump_jsonl = mode_cfg.get("anchor_debug_dump_jsonl", None)
    args.insurance_debug = bool(mode_cfg.get("insurance_debug_enabled", False))
    args.insurance_debug_log_every = int(mode_cfg.get("insurance_debug_log_every", 0))
    args.insurance_debug_dump_jsonl = mode_cfg.get("insurance_debug_dump_jsonl", None)
    args.diversity_debug = bool(mode_cfg.get("diversity_debug_enabled", False))
    args.diversity_debug_log_every = int(mode_cfg.get("diversity_debug_log_every", 0))
    args.diversity_debug_dump_jsonl = mode_cfg.get("diversity_debug_dump_jsonl", None)
    args.cfm_debug = bool(mode_cfg.get("cfm_debug_enabled", False))
    args.cfm_debug_log_every = int(mode_cfg.get("cfm_debug_log_every", 0))
    args.cfm_debug_dump_jsonl = mode_cfg.get("cfm_debug_dump_jsonl", None)
    args.ema_history_debug = bool(mode_cfg.get("ema_history_debug_enabled", False))
    args.ema_history_debug_log_every = int(
        mode_cfg.get("ema_history_debug_log_every", 0)
    )
    args.ema_history_debug_dump_jsonl = mode_cfg.get(
        "ema_history_debug_dump_jsonl", None
    )
    effective_args = public_args_dict(args)

    log_fp, orig_stdout, orig_stderr = setup_run_logging(run_dir)
    overall_start = time.perf_counter()
    try:
        args_dump = {
            "argv": sys.argv,
            "config_files": list(args.config_file or []),
            "effective_args": effective_args,
            "effective_mode_cfg": mode_cfg,
            "run_dir": str(run_dir),
            "cli_override_keys": list(getattr(args, "_cli_override_keys", [])),
            "yaml_unknown_keys": list(getattr(args, "_yaml_unknown_keys", [])),
        }
        write_json(run_dir / "args.json", args_dump)

        print(f"[RUN DIR] {run_dir}")
        print(f"[CONFIG FILES] {json.dumps(list(args.config_file or []), ensure_ascii=False)}")
        if getattr(args, "_cli_override_keys", None):
            print(
                f"[CLI OVERRIDES] "
                f"{json.dumps(list(getattr(args, '_cli_override_keys', [])), ensure_ascii=False)}"
            )
        if getattr(args, "_yaml_unknown_keys", None):
            print(
                f"[WARN] ignored unknown YAML keys: "
                f"{json.dumps(list(getattr(args, '_yaml_unknown_keys', [])), ensure_ascii=False)}"
            )
        print(f"[EFFECTIVE ARGS] {json.dumps(effective_args, ensure_ascii=False, indent=2)}")
        print(f"[EFFECTIVE MODE] {json.dumps(mode_cfg, ensure_ascii=False, indent=2)}")
        print(
            "[ANCHOR DEBUG] "
            f"enabled={mode_cfg.get('anchor_debug_enabled', False)} "
            f"log_every={mode_cfg.get('anchor_debug_log_every', 0)} "
            f"dump_jsonl={mode_cfg.get('anchor_debug_dump_jsonl', None)}"
        )
        print(
            "[INSURANCE DEBUG] "
            f"enabled={mode_cfg.get('insurance_debug_enabled', False)} "
            f"log_every={mode_cfg.get('insurance_debug_log_every', 0)} "
            f"dump_jsonl={mode_cfg.get('insurance_debug_dump_jsonl', None)}"
        )
        print(
            "[DIVERSITY DEBUG] "
            f"enabled={mode_cfg.get('diversity_debug_enabled', False)} "
            f"log_every={mode_cfg.get('diversity_debug_log_every', 0)} "
            f"dump_jsonl={mode_cfg.get('diversity_debug_dump_jsonl', None)}"
        )

        per_object_rows, timing_rows, summary = run_eval(args, mode_cfg, run_dir)
        total_end_to_end_time_sec = float(time.perf_counter() - overall_start)
        summary["config_files"] = list(args.config_file or [])
        summary["force_fp32"] = bool(args.force_fp32)
        summary["precision_policy"] = get_precision_backend_state(
            args.device, bool(args.force_fp32)
        )
        summary["module_timing"] = bool(args.module_timing)
        summary["effective_args"] = effective_args
        summary["effective_mode_cfg"] = mode_cfg
        summary["anchor_debug_enabled"] = bool(
            mode_cfg.get("anchor_debug_enabled", False)
        )
        summary["anchor_debug_log_every"] = int(
            mode_cfg.get("anchor_debug_log_every", 0)
        )
        summary["anchor_debug_dump_jsonl"] = mode_cfg.get(
            "anchor_debug_dump_jsonl", None
        )
        summary["insurance_debug_enabled"] = bool(
            mode_cfg.get("insurance_debug_enabled", False)
        )
        summary["insurance_debug_log_every"] = int(
            mode_cfg.get("insurance_debug_log_every", 0)
        )
        summary["insurance_debug_dump_jsonl"] = mode_cfg.get(
            "insurance_debug_dump_jsonl", None
        )
        summary["diversity_debug_enabled"] = bool(
            mode_cfg.get("diversity_debug_enabled", False)
        )
        summary["diversity_debug_log_every"] = int(
            mode_cfg.get("diversity_debug_log_every", 0)
        )
        summary["diversity_debug_dump_jsonl"] = mode_cfg.get(
            "diversity_debug_dump_jsonl", None
        )
        summary["total_end_to_end_time_sec"] = total_end_to_end_time_sec
        summary["avg_end_to_end_fps"] = (
            float(summary["total_prop_frames"]) / float(total_end_to_end_time_sec)
            if total_end_to_end_time_sec > 0
            else 0.0
        )

        per_video_csv_rows = []
        for row in per_object_rows:
            per_video_csv_rows.append(
                {
                    "video": row["video"],
                    "obj_id": row["obj_id"],
                    "n_frames": row["n_frames"],
                    "J": f"{row['J']:.6f}",
                    "F": f"{row['F']:.6f}",
                    "JF": f"{row['JF']:.6f}",
                    "prompt_idx": row["prompt_idx"],
                    "saved_masks": row["saved_masks"],
                }
            )

        write_csv(
            run_dir / "per_video.csv",
            fieldnames=["video", "obj_id", "n_frames", "J", "F", "JF", "prompt_idx", "saved_masks"],
            rows=per_video_csv_rows,
        )

        timing_csv_rows = []
        for row in timing_rows:
            timing_csv_rows.append(
                {
                    "video": row["video"],
                    "n_objects": row["n_objects"],
                    "n_frames": row["n_frames"],
                    "prop_frames": row["prop_frames"],
                    "num_video_frames": row["num_video_frames"],
                    "num_prompted_objects": row["num_prompted_objects"],
                    "propagate_frames": row["propagate_frames"],
                    "eval_frames": row["eval_frames"],
                    "init_time_sec": f"{row['init_time_sec']:.6f}",
                    "prop_only_time_sec": f"{row['prop_only_time_sec']:.6f}",
                    "save_io_time_sec": f"{row['save_io_time_sec']:.6f}",
                    "eval_time_sec": f"{row['eval_time_sec']:.6f}",
                    "image_encoder_time_sec": f"{row.get('image_encoder_time_sec', 0.0):.6f}",
                    "memory_attention_time_sec": f"{row.get('memory_attention_time_sec', 0.0):.6f}",
                    "memory_attention_kernel_time_sec": f"{row.get('memory_attention_kernel_time_sec', 0.0):.6f}",
                    "memory_attention_path_time_sec": f"{row.get('memory_attention_path_time_sec', 0.0):.6f}",
                    "video_pipeline_time_sec": f"{row['video_pipeline_time_sec']:.6f}",
                    "prop_only_fps": f"{row['prop_only_fps']:.6f}",
                    "video_pipeline_fps": f"{row['video_pipeline_fps']:.6f}",
                    "time_sec": f"{row['time_sec']:.6f}",
                    "fps": f"{row['fps']:.6f}",
                }
            )
        write_csv(
            run_dir / "timing.csv",
            fieldnames=[
                "video",
                "n_objects",
                "n_frames",
                "prop_frames",
                "num_video_frames",
                "num_prompted_objects",
                "propagate_frames",
                "eval_frames",
                "init_time_sec",
                "prop_only_time_sec",
                "save_io_time_sec",
                "eval_time_sec",
                "image_encoder_time_sec",
                "memory_attention_time_sec",
                "memory_attention_kernel_time_sec",
                "memory_attention_path_time_sec",
                "video_pipeline_time_sec",
                "prop_only_fps",
                "video_pipeline_fps",
                "time_sec",
                "fps",
            ],
            rows=timing_csv_rows,
        )

        write_json(run_dir / "summary.json", summary)

        print("\n========== LVOS2 Summary ==========")
        print(f"mode         : {summary['mode']}")
        print(f"videos       : {summary['num_videos']}")
        print(f"objects      : {summary['num_objects']}")
        print(f"total_frames : {summary['total_frames']}")
        print(f"mean_J       : {summary['mean_J']:.4f}")
        print(f"mean_F       : {summary['mean_F']:.4f}")
        print(f"mean_JF      : {summary['mean_JF']:.4f}")
        print(f"init_time_sec: {summary['total_init_time_sec']:.2f}")
        print(f"prop_time_sec: {summary['total_prop_only_time_sec']:.2f}")
        print(f"save_io_sec  : {summary['total_save_io_time_sec']:.2f}")
        print(f"eval_time_sec: {summary['total_eval_time_sec']:.2f}")
        print(f"img_enc_sec  : {summary['total_image_encoder_time_sec']:.2f}")
        print(
            "mem_attn_sec : "
            f"{summary['total_memory_attention_time_sec']:.2f} (main), "
            f"{summary['total_memory_attention_kernel_time_sec']:.2f} (kernel), "
            f"{summary['total_memory_attention_path_time_sec']:.2f} (path)"
        )
        print(f"video_time   : {summary['total_video_pipeline_time_sec']:.2f}")
        print(f"prop_only_fps: {summary['avg_prop_only_fps']:.2f}")
        print(f"video_fps    : {summary['avg_video_pipeline_fps']:.2f}")
        print(f"e2e_time_sec : {summary['total_end_to_end_time_sec']:.2f}")
        print(f"e2e_fps      : {summary['avg_end_to_end_fps']:.2f}")
        print("===================================")
        print(f"[OUTPUT] args.json     -> {run_dir / 'args.json'}")
        print(f"[OUTPUT] summary.json  -> {run_dir / 'summary.json'}")
        print(f"[OUTPUT] per_video.csv -> {run_dir / 'per_video.csv'}")
        print(f"[OUTPUT] timing.csv    -> {run_dir / 'timing.csv'}")
        print(f"[OUTPUT] run.log       -> {run_dir / 'run.log'}")
    finally:
        restore_run_logging(log_fp, orig_stdout, orig_stderr)


def hydra_bool_str(value: Any) -> str:
    return "true" if bool(value) else "false"


def normalize_cfm_runtime_profile(value: Any) -> str:
    profile = str(
        value if value is not None else DEFAULT_CFM_RUNTIME_PROFILE
    ).strip().lower()
    if profile not in {"current", "original"}:
        die(f"Unsupported cfm_runtime_profile={value!r}")
    return profile


def get_cfm_runtime_profile(mode_cfg: Dict[str, Any]) -> str:
    return normalize_cfm_runtime_profile(mode_cfg.get("cfm_runtime_profile", None))


def get_suppressed_cfm_mode_keys(mode_cfg: Dict[str, Any]) -> List[str]:
    if get_cfm_runtime_profile(mode_cfg) != "original":
        return []
    return list(CURRENT_ONLY_CFM_MODE_KEYS)


def build_model_runtime_hydra_overrides(mode_cfg: Dict[str, Any]) -> List[str]:
    overrides = [
        f"++model.mem_keep_ratio={float(mode_cfg['mem_keep_ratio'])}",
        f"++model.anchor_enabled={hydra_bool_str(mode_cfg['enable_anchor'])}",
        f"++model.anchor_ratio={float(mode_cfg['anchor_ratio'])}",
        f"++model.anchor_min_tokens={int(mode_cfg['anchor_min_tokens'])}",
        f"++model.anchor_max_tokens={int(mode_cfg['anchor_max_tokens'])}",
        f"++model.anchor_lambda={float(mode_cfg['anchor_lambda'])}",
        f"++model.anchor_selection_strategy={mode_cfg.get('anchor_selection_strategy', 'topk')}",
        f"++model.usage_anchor_fusion_mode={mode_cfg['usage_anchor_fusion_mode']}",
        f"++model.anchor_debug_enabled={hydra_bool_str(mode_cfg.get('anchor_debug_enabled', False))}",
        f"++model.anchor_debug_log_every={int(mode_cfg.get('anchor_debug_log_every', 0))}",
        f"++model.enable_insurance_bank={hydra_bool_str(mode_cfg['enable_insurance'])}",
        f"++model.insurance_occl_thr={float(mode_cfg['insurance_occl_thr'])}",
        f"++model.insurance_max_frames={int(mode_cfg['insurance_max_frames'])}",
        f"++model.insurance_debug={hydra_bool_str(mode_cfg.get('insurance_debug_enabled', False))}",
        f"++model.insurance_debug_log_every={int(mode_cfg.get('insurance_debug_log_every', 0))}",
        f"++model.enable_diversity_bank={hydra_bool_str(mode_cfg['enable_diversity_bank'])}",
        f"++model.diversity_keep_ratio={float(mode_cfg['diversity_keep_ratio'])}",
        f"++model.diversity_min_tokens={int(mode_cfg['diversity_min_tokens'])}",
        f"++model.diversity_max_tokens={int(mode_cfg['diversity_max_tokens'])}",
        f"++model.diversity_usage_min={float(mode_cfg['diversity_usage_min'])}",
        f"++model.diversity_risk_gate={hydra_bool_str(mode_cfg['diversity_risk_gate'])}",
        f"++model.diversity_risk_thr={float(mode_cfg['diversity_risk_thr'])}",
        f"++model.diversity_debug={hydra_bool_str(mode_cfg.get('diversity_debug_enabled', False))}",
        f"++model.diversity_debug_log_every={int(mode_cfg.get('diversity_debug_log_every', 0))}",
        f"++model.enable_cross_frame_merge={hydra_bool_str(mode_cfg['enable_cross_frame_merge'])}",
        f"++model.cfm_group_strategy={mode_cfg['cfm_group_strategy']}",
        f"++model.cfm_k_max={int(mode_cfg['cfm_k_max'])}",
        f"++model.cfm_group_size_max={int(mode_cfg['cfm_group_size_max'])}",
        f"++model.cfm_tau_frame={float(mode_cfg['cfm_tau_frame'])}",
        f"++model.cfm_use_quality_weighted_desc={hydra_bool_str(mode_cfg['cfm_use_quality_weighted_desc'])}",
        f"++model.cfm_use_facility_location={hydra_bool_str(mode_cfg['cfm_use_facility_location'])}",
        f"++model.cfm_dest_ratio={float(mode_cfg['cfm_dest_ratio'])}",
        f"++model.cfm_tau_merge={float(mode_cfg['cfm_tau_merge'])}",
        f"++model.cfm_rho_newest={float(mode_cfg['cfm_rho_newest'])}",
        f"++model.cfm_merge_reducer={mode_cfg['cfm_merge_reducer']}",
        f"++model.cfm_use_cache={hydra_bool_str(mode_cfg['cfm_use_cache'])}",
        f"++model.cfm_direct_merge_all_old_tail={hydra_bool_str(mode_cfg['cfm_direct_merge_all_old_tail'])}",
        f"++model.cfm_require_stride1={hydra_bool_str(mode_cfg['cfm_require_stride1'])}",
        f"++model.cfm_expected_obj_ptr_layout={mode_cfg['cfm_expected_obj_ptr_layout']}",
        f"++model.cfm_disable_on_ptr_layout_mismatch={hydra_bool_str(mode_cfg['cfm_disable_on_ptr_layout_mismatch'])}",
        f"++model.cfm_debug={hydra_bool_str(mode_cfg.get('cfm_debug_enabled', False))}",
        f"++model.cfm_debug_log_every={int(mode_cfg.get('cfm_debug_log_every', 0))}",
        f"++model.enable_ema_history_bank={hydra_bool_str(mode_cfg.get('enable_ema_history_bank', False))}",
        f"++model.ema_history_bank_mode={mode_cfg.get('ema_history_bank_mode', DEFAULT_EMA_HISTORY_BANK_MODE)}",
        f"++model.ema_history_decay={float(mode_cfg.get('ema_history_decay', DEFAULT_EMA_HISTORY_DECAY))}",
        f"++model.ema_history_fuse_rho_latest={float(mode_cfg.get('ema_history_fuse_rho_latest', DEFAULT_EMA_HISTORY_FUSE_RHO_LATEST))}",
        f"++model.ema_history_replace_old_tail_in_attn={hydra_bool_str(mode_cfg.get('ema_history_replace_old_tail_in_attn', True))}",
        f"++model.ema_history_update_policy={mode_cfg.get('ema_history_update_policy', DEFAULT_EMA_HISTORY_UPDATE_POLICY)}",
        f"++model.ema_history_soft_gate={hydra_bool_str(mode_cfg.get('ema_history_soft_gate', True))}",
        f"++model.ema_history_score_thr={float(mode_cfg.get('ema_history_score_thr', DEFAULT_EMA_HISTORY_SCORE_THR))}",
        f"++model.ema_history_score_temp={float(mode_cfg.get('ema_history_score_temp', DEFAULT_EMA_HISTORY_SCORE_TEMP))}",
        f"++model.ema_history_score_gate={mode_cfg.get('ema_history_score_gate', DEFAULT_EMA_HISTORY_SCORE_GATE)}",
        f"++model.ema_history_score_beta={float(mode_cfg.get('ema_history_score_beta', DEFAULT_EMA_HISTORY_SCORE_BETA))}",
        f"++model.ema_history_resident_prune={hydra_bool_str(mode_cfg.get('ema_history_resident_prune', DEFAULT_EMA_HISTORY_RESIDENT_PRUNE))}",
        f"++model.ema_history_area_gate={hydra_bool_str(mode_cfg.get('ema_history_area_gate', DEFAULT_EMA_HISTORY_AREA_GATE))}",
        f"++model.ema_history_area_change_thr={float(mode_cfg.get('ema_history_area_change_thr', DEFAULT_EMA_HISTORY_AREA_CHANGE_THR))}",
        f"++model.ema_history_area_temp={float(mode_cfg.get('ema_history_area_temp', DEFAULT_EMA_HISTORY_AREA_TEMP))}",
        f"++model.ema_history_min_area={float(mode_cfg.get('ema_history_min_area', DEFAULT_EMA_HISTORY_MIN_AREA))}",
        f"++model.ema_history_debug={hydra_bool_str(mode_cfg.get('ema_history_debug_enabled', False))}",
        f"++model.ema_history_debug_log_every={int(mode_cfg.get('ema_history_debug_log_every', 0))}",
    ]
    if get_cfm_runtime_profile(mode_cfg) == "current":
        overrides.extend(
            [
                f"++model.cfm_arch={mode_cfg['cfm_arch']}",
                f"++model.cfm_guard_recent={int(mode_cfg['cfm_guard_recent'])}",
                f"++model.cfm_persistent_basis_source={mode_cfg['cfm_persistent_basis_source']}",
                f"++model.cfm_persistent_basis_ratio={float(mode_cfg['cfm_persistent_basis_ratio'])}",
                f"++model.cfm_persistent_basis_min_tokens={int(mode_cfg['cfm_persistent_basis_min_tokens'])}",
                f"++model.cfm_persistent_basis_max_tokens={int(mode_cfg['cfm_persistent_basis_max_tokens'])}",
                f"++model.cfm_persistent_tail_blend={float(mode_cfg['cfm_persistent_tail_blend'])}",
                f"++model.cfm_persistent_tail_decay={float(mode_cfg['cfm_persistent_tail_decay'])}",
                f"++model.cfm_persistent_min_token_saving={int(mode_cfg['cfm_persistent_min_token_saving'])}",
                f"++model.cfm_persistent_min_reduction_ratio={float(mode_cfg['cfm_persistent_min_reduction_ratio'])}",
                f"++model.cfm_compact_cond_enabled={hydra_bool_str(mode_cfg['cfm_compact_cond_enabled'])}",
                f"++model.cfm_compact_cond_min_tokens={int(mode_cfg['cfm_compact_cond_min_tokens'])}",
                f"++model.cfm_compact_cond_max_tokens={int(mode_cfg['cfm_compact_cond_max_tokens'])}",
                f"++model.cfm_compact_cond_context_expand_ratio={float(mode_cfg['cfm_compact_cond_context_expand_ratio'])}",
                f"++model.cfm_compact_cond_global_ratio={float(mode_cfg['cfm_compact_cond_global_ratio'])}",
                f"++model.cfm_compact_cond_full_refresh_interval={int(mode_cfg['cfm_compact_cond_full_refresh_interval'])}",
                f"++model.cfm_compact_cond_support_ratio={float(mode_cfg['cfm_compact_cond_support_ratio'])}",
                f"++model.cfm_compact_cond_context_min_tokens={int(mode_cfg['cfm_compact_cond_context_min_tokens'])}",
                f"++model.cfm_compact_cond_context_min_ratio={float(mode_cfg['cfm_compact_cond_context_min_ratio'])}",
                f"++model.cfm_compact_cond_boundary_width={int(mode_cfg['cfm_compact_cond_boundary_width'])}",
                f"++model.cfm_compact_cond_boundary_ratio={float(mode_cfg['cfm_compact_cond_boundary_ratio'])}",
                f"++model.cfm_compact_cond_boundary_min_tokens={int(mode_cfg['cfm_compact_cond_boundary_min_tokens'])}",
                f"++model.cfm_compact_cond_bucket_tokens='{mode_cfg['cfm_compact_cond_bucket_tokens']}'",
                f"++model.cfm_cond_device_cache_enabled={hydra_bool_str(mode_cfg['cfm_cond_device_cache_enabled'])}",
                f"++model.cfm_compact_latest_enabled={hydra_bool_str(mode_cfg['cfm_compact_latest_enabled'])}",
                f"++model.cfm_compact_latest_ratio={float(mode_cfg['cfm_compact_latest_ratio'])}",
                f"++model.cfm_compact_latest_min_tokens={int(mode_cfg['cfm_compact_latest_min_tokens'])}",
                f"++model.cfm_compact_latest_max_tokens={int(mode_cfg['cfm_compact_latest_max_tokens'])}",
                f"++model.cfm_compact_latest_focus_ratio={float(mode_cfg['cfm_compact_latest_focus_ratio'])}",
                f"++model.cfm_compact_latest_support_ratio={float(mode_cfg['cfm_compact_latest_support_ratio'])}",
                f"++model.cfm_compact_latest_context_min_tokens={int(mode_cfg['cfm_compact_latest_context_min_tokens'])}",
                f"++model.cfm_compact_latest_context_min_ratio={float(mode_cfg['cfm_compact_latest_context_min_ratio'])}",
                f"++model.cfm_compact_latest_boundary_width={int(mode_cfg['cfm_compact_latest_boundary_width'])}",
                f"++model.cfm_compact_latest_boundary_ratio={float(mode_cfg['cfm_compact_latest_boundary_ratio'])}",
                f"++model.cfm_compact_latest_boundary_min_tokens={int(mode_cfg['cfm_compact_latest_boundary_min_tokens'])}",
                f"++model.cfm_compact_latest_bucket_tokens='{mode_cfg['cfm_compact_latest_bucket_tokens']}'",
                f"++model.cfm_compact_latest_context_kernel={int(mode_cfg['cfm_compact_latest_context_kernel'])}",
                f"++model.cfm_compact_latest_mode={mode_cfg['cfm_compact_latest_mode']}",
                f"++model.cfm_compact_latest_focus_expand_ratio={float(mode_cfg['cfm_compact_latest_focus_expand_ratio'])}",
                f"++model.cfm_compact_latest_global_focus_suppress={float(mode_cfg['cfm_compact_latest_global_focus_suppress'])}",
                f"++model.cfm_compact_latest_carryover_min_tokens={int(mode_cfg['cfm_compact_latest_carryover_min_tokens'])}",
            ]
        )
    return overrides


def build_predictor(
    args: argparse.Namespace,
    mode_cfg: Dict[str, Any],
):
    configure_precision_backend(args.device, bool(args.force_fp32))
    sam2 = ensure_local_sam2_import()
    from sam2.build_sam import build_sam2_video_predictor, load_bypass_ckpt_for_swr

    sam2_pkg_dir = Path(sam2.__file__).resolve().parent
    config_name = normalize_config_name(args.config, sam2_pkg_dir)
    print(f"[SAM2] package={sam2.__file__}")
    print(f"[CONFIG] requested={args.config}")
    print(f"[CONFIG] normalized={config_name}")

    predictor = build_sam2_video_predictor(
        config_file=config_name,
        ckpt_path=args.checkpoint,
        device=args.device,
        mode="eval",
        hydra_overrides_extra=build_model_runtime_hydra_overrides(mode_cfg),
        vos_optimized=False,
        use_swr=bool(mode_cfg["use_swr"]),
        swr_wb_theta=float(mode_cfg["swr_wb_theta"]),
        swr_theta_obj=float(mode_cfg.get("swr_theta_obj", DEFAULT_SWR_THETA_OBJ)),
        swr_dilation=int(mode_cfg.get("swr_dilation", 0) or 0),
        swr_dilate_mask=bool(mode_cfg.get("swr_dilate_mask", False)),
        swr_dilate_kernel_size=int(mode_cfg.get("swr_dilate_kernel_size", 5) or 5),
        swr_full_fallback_enable=bool(mode_cfg.get("swr_full_fallback_enable", False)),
        swr_full_fallback_every=int(mode_cfg.get("swr_full_fallback_every", 0) or 0),
        swr_full_fallback_on_low_conf=bool(
            mode_cfg.get("swr_full_fallback_on_low_conf", False)
        ),
        swr_full_fallback_area_change_thr=float(
            mode_cfg.get("swr_full_fallback_area_change_thr", 0.0) or 0.0
        ),
        swr_full_fallback_exact_encoder=bool(
            mode_cfg.get("swr_full_fallback_exact_encoder", False)
        ),
        swr_anchor_rescue_enable=bool(mode_cfg.get("swr_anchor_rescue_enable", False)),
        swr_anchor_rescue_wb_theta=float(
            mode_cfg.get("swr_anchor_rescue_wb_theta", 0.5)
        ),
        swr_anchor_rescue_max_win=int(
            mode_cfg.get("swr_anchor_rescue_max_win", 0) or 0
        ),
        swr_anchor_rescue_only_when_risky=bool(
            mode_cfg.get("swr_anchor_rescue_only_when_risky", True)
        ),
        tarr_delay=bool(mode_cfg.get("tarr_delay", False)),
        swr_window_dump_jsonl=mode_cfg.get("swr_window_dump_jsonl"),
        swr_log_every=int(max(0, args.swr_log_every)),
        swr_debug=bool(args.swr_debug or args.swr_log_every > 0),
        swr_bypass_layers=mode_cfg["swr_bypass_layers"],
        swr_route_segments=mode_cfg.get("swr_route_segments"),
        swr_bypass_adapter_type=mode_cfg.get("swr_bypass_adapter_type", "bottleneck"),
        swr_replace_stage2_with_single_bypass=bool(args.swr_replace_stage2_single_bypass),
    )

    bypass_info = None
    if mode_cfg["use_swr"] and args.bypass_ckpt:
        bypass_info = load_bypass_ckpt_for_swr(
            predictor,
            bypass_ckpt_path=args.bypass_ckpt,
            key_anchor="trunk.blocks.",
            strict=True,
        )

    if bool(args.force_fp32):
        try:
            if hasattr(predictor, "model"):
                predictor.model = predictor.model.float()
            if hasattr(predictor, "sam2_model"):
                predictor.sam2_model = predictor.sam2_model.float()
        except Exception as exc:
            print(f"[WARN] cannot force predictor model float(): {exc}")
        torch.set_default_dtype(torch.float32)

    apply_runtime_predictor_config(predictor, mode_cfg)
    apply_predictor_runtime_controls(predictor, args)
    report_predictor_setup(predictor, mode_cfg, bypass_info)
    return predictor, config_name, bypass_info


def apply_runtime_predictor_config(predictor, mode_cfg: Dict[str, Any]):
    assignments = {
        "mem_keep_ratio": float(mode_cfg["mem_keep_ratio"]),
        "anchor_enabled": bool(mode_cfg["enable_anchor"]),
        "anchor_ratio": float(mode_cfg["anchor_ratio"]),
        "anchor_min_tokens": int(mode_cfg["anchor_min_tokens"]),
        "anchor_max_tokens": int(mode_cfg["anchor_max_tokens"]),
        "anchor_lambda": float(mode_cfg["anchor_lambda"]),
        "anchor_selection_strategy": str(mode_cfg.get("anchor_selection_strategy", "topk")),
        "usage_anchor_fusion_mode": str(mode_cfg["usage_anchor_fusion_mode"]),
        "anchor_debug_enabled": bool(mode_cfg.get("anchor_debug_enabled", False)),
        "anchor_debug_log_every": int(mode_cfg.get("anchor_debug_log_every", 0)),
        "anchor_debug_dump_jsonl": mode_cfg.get("anchor_debug_dump_jsonl", None),
        "enable_insurance_bank": bool(mode_cfg["enable_insurance"]),
        "insurance_occl_thr": float(mode_cfg["insurance_occl_thr"]),
        "insurance_max_frames": int(mode_cfg["insurance_max_frames"]),
        "insurance_debug": bool(mode_cfg.get("insurance_debug_enabled", False)),
        "insurance_debug_log_every": int(
            mode_cfg.get("insurance_debug_log_every", 0)
        ),
        "insurance_debug_dump_jsonl": mode_cfg.get(
            "insurance_debug_dump_jsonl", None
        ),
        "enable_diversity_bank": bool(mode_cfg["enable_diversity_bank"]),
        "diversity_keep_ratio": float(mode_cfg["diversity_keep_ratio"]),
        "diversity_min_tokens": int(mode_cfg["diversity_min_tokens"]),
        "diversity_max_tokens": int(mode_cfg["diversity_max_tokens"]),
        "diversity_usage_min": float(mode_cfg["diversity_usage_min"]),
        "diversity_risk_gate": bool(mode_cfg["diversity_risk_gate"]),
        "diversity_risk_thr": float(mode_cfg["diversity_risk_thr"]),
        "diversity_debug": bool(mode_cfg.get("diversity_debug_enabled", False)),
        "diversity_debug_log_every": int(
            mode_cfg.get("diversity_debug_log_every", 0)
        ),
        "diversity_debug_dump_jsonl": mode_cfg.get(
            "diversity_debug_dump_jsonl", None
        ),
        "enable_cross_frame_merge": bool(mode_cfg["enable_cross_frame_merge"]),
        "cfm_group_strategy": str(mode_cfg["cfm_group_strategy"]),
        "cfm_k_max": int(mode_cfg["cfm_k_max"]),
        "cfm_group_size_max": int(mode_cfg["cfm_group_size_max"]),
        "cfm_tau_frame": float(mode_cfg["cfm_tau_frame"]),
        "cfm_use_quality_weighted_desc": bool(
            mode_cfg["cfm_use_quality_weighted_desc"]
        ),
        "cfm_use_facility_location": bool(mode_cfg["cfm_use_facility_location"]),
        "cfm_dest_ratio": float(mode_cfg["cfm_dest_ratio"]),
        "cfm_tau_merge": float(mode_cfg["cfm_tau_merge"]),
        "cfm_rho_newest": float(mode_cfg["cfm_rho_newest"]),
        "cfm_merge_reducer": str(mode_cfg["cfm_merge_reducer"]),
        "cfm_use_cache": bool(mode_cfg["cfm_use_cache"]),
        "cfm_direct_merge_all_old_tail": bool(
            mode_cfg["cfm_direct_merge_all_old_tail"]
        ),
        "cfm_require_stride1": bool(mode_cfg["cfm_require_stride1"]),
        "cfm_expected_obj_ptr_layout": str(mode_cfg["cfm_expected_obj_ptr_layout"]),
        "cfm_disable_on_ptr_layout_mismatch": bool(
            mode_cfg["cfm_disable_on_ptr_layout_mismatch"]
        ),
        "cfm_debug": bool(mode_cfg.get("cfm_debug_enabled", False)),
        "cfm_debug_log_every": int(mode_cfg.get("cfm_debug_log_every", 0)),
        "cfm_debug_dump_jsonl": mode_cfg.get("cfm_debug_dump_jsonl", None),
        "enable_ema_history_bank": bool(
            mode_cfg.get("enable_ema_history_bank", False)
        ),
        "ema_history_bank_mode": str(
            mode_cfg.get("ema_history_bank_mode", DEFAULT_EMA_HISTORY_BANK_MODE)
        ),
        "ema_history_decay": float(
            mode_cfg.get("ema_history_decay", DEFAULT_EMA_HISTORY_DECAY)
        ),
        "ema_history_fuse_rho_latest": float(
            mode_cfg.get(
                "ema_history_fuse_rho_latest", DEFAULT_EMA_HISTORY_FUSE_RHO_LATEST
            )
        ),
        "ema_history_replace_old_tail_in_attn": bool(
            mode_cfg.get("ema_history_replace_old_tail_in_attn", True)
        ),
        "ema_history_update_policy": str(
            mode_cfg.get(
                "ema_history_update_policy", DEFAULT_EMA_HISTORY_UPDATE_POLICY
            )
        ),
        "ema_history_soft_gate": bool(mode_cfg.get("ema_history_soft_gate", True)),
        "ema_history_score_thr": float(
            mode_cfg.get("ema_history_score_thr", DEFAULT_EMA_HISTORY_SCORE_THR)
        ),
        "ema_history_score_temp": float(
            mode_cfg.get("ema_history_score_temp", DEFAULT_EMA_HISTORY_SCORE_TEMP)
        ),
        "ema_history_score_gate": str(
            mode_cfg.get("ema_history_score_gate", DEFAULT_EMA_HISTORY_SCORE_GATE)
        ),
        "ema_history_score_beta": float(
            mode_cfg.get("ema_history_score_beta", DEFAULT_EMA_HISTORY_SCORE_BETA)
        ),
        "ema_history_resident_prune": bool(
            mode_cfg.get("ema_history_resident_prune", DEFAULT_EMA_HISTORY_RESIDENT_PRUNE)
        ),
        "ema_history_area_gate": bool(
            mode_cfg.get("ema_history_area_gate", DEFAULT_EMA_HISTORY_AREA_GATE)
        ),
        "ema_history_area_change_thr": float(
            mode_cfg.get(
                "ema_history_area_change_thr",
                DEFAULT_EMA_HISTORY_AREA_CHANGE_THR,
            )
        ),
        "ema_history_area_temp": float(
            mode_cfg.get("ema_history_area_temp", DEFAULT_EMA_HISTORY_AREA_TEMP)
        ),
        "ema_history_min_area": float(
            mode_cfg.get("ema_history_min_area", DEFAULT_EMA_HISTORY_MIN_AREA)
        ),
        "ema_history_debug": bool(
            mode_cfg.get("ema_history_debug_enabled", False)
        ),
        "ema_history_debug_log_every": int(
            mode_cfg.get("ema_history_debug_log_every", 0)
        ),
        "ema_history_debug_dump_jsonl": mode_cfg.get(
            "ema_history_debug_dump_jsonl", None
        ),
        "dump_retained_tokens": bool(mode_cfg.get("dump_retained_tokens", False)),
        "dump_frames": str(mode_cfg.get("dump_frames", "") or ""),
        "dump_video": str(mode_cfg.get("dump_video", "") or ""),
        "dump_token_dir": mode_cfg.get("dump_token_dir", None),
        "dump_method_name": "ours",
        "swr_route_segments": mode_cfg.get("swr_route_segments", None),
        "swr_bypass_adapter_type": str(
            mode_cfg.get("swr_bypass_adapter_type", "bottleneck")
        ),
        "swr_anchor_rescue_enable": bool(
            mode_cfg.get("swr_anchor_rescue_enable", False)
        ),
        "swr_anchor_rescue_wb_theta": float(
            mode_cfg.get("swr_anchor_rescue_wb_theta", 0.5)
        ),
        "swr_anchor_rescue_max_win": int(
            mode_cfg.get("swr_anchor_rescue_max_win", 0) or 0
        ),
        "swr_anchor_rescue_only_when_risky": bool(
            mode_cfg.get("swr_anchor_rescue_only_when_risky", True)
        ),
        "tarr_delay": bool(mode_cfg.get("tarr_delay", False)),
    }
    if get_cfm_runtime_profile(mode_cfg) == "current":
        assignments.update(
            {
                "cfm_arch": str(mode_cfg["cfm_arch"]),
                "cfm_guard_recent": int(mode_cfg["cfm_guard_recent"]),
                "cfm_persistent_basis_source": str(
                    mode_cfg["cfm_persistent_basis_source"]
                ),
                "cfm_persistent_basis_ratio": float(
                    mode_cfg["cfm_persistent_basis_ratio"]
                ),
                "cfm_persistent_basis_min_tokens": int(
                    mode_cfg["cfm_persistent_basis_min_tokens"]
                ),
                "cfm_persistent_basis_max_tokens": int(
                    mode_cfg["cfm_persistent_basis_max_tokens"]
                ),
                "cfm_persistent_tail_blend": float(
                    mode_cfg["cfm_persistent_tail_blend"]
                ),
                "cfm_persistent_tail_decay": float(
                    mode_cfg["cfm_persistent_tail_decay"]
                ),
                "cfm_persistent_min_token_saving": int(
                    mode_cfg["cfm_persistent_min_token_saving"]
                ),
                "cfm_persistent_min_reduction_ratio": float(
                    mode_cfg["cfm_persistent_min_reduction_ratio"]
                ),
                "cfm_compact_cond_enabled": bool(
                    mode_cfg["cfm_compact_cond_enabled"]
                ),
                "cfm_compact_cond_min_tokens": int(
                    mode_cfg["cfm_compact_cond_min_tokens"]
                ),
                "cfm_compact_cond_max_tokens": int(
                    mode_cfg["cfm_compact_cond_max_tokens"]
                ),
                "cfm_compact_cond_context_expand_ratio": float(
                    mode_cfg["cfm_compact_cond_context_expand_ratio"]
                ),
                "cfm_compact_cond_global_ratio": float(
                    mode_cfg["cfm_compact_cond_global_ratio"]
                ),
                "cfm_compact_cond_full_refresh_interval": int(
                    mode_cfg["cfm_compact_cond_full_refresh_interval"]
                ),
                "cfm_compact_cond_support_ratio": float(
                    mode_cfg["cfm_compact_cond_support_ratio"]
                ),
                "cfm_compact_cond_context_min_tokens": int(
                    mode_cfg["cfm_compact_cond_context_min_tokens"]
                ),
                "cfm_compact_cond_context_min_ratio": float(
                    mode_cfg["cfm_compact_cond_context_min_ratio"]
                ),
                "cfm_compact_cond_boundary_width": int(
                    mode_cfg["cfm_compact_cond_boundary_width"]
                ),
                "cfm_compact_cond_boundary_ratio": float(
                    mode_cfg["cfm_compact_cond_boundary_ratio"]
                ),
                "cfm_compact_cond_boundary_min_tokens": int(
                    mode_cfg["cfm_compact_cond_boundary_min_tokens"]
                ),
                "cfm_compact_cond_bucket_tokens": predictor._cfm_normalize_budget_tokens(
                    mode_cfg["cfm_compact_cond_bucket_tokens"]
                )
                if hasattr(predictor, "_cfm_normalize_budget_tokens")
                else str(mode_cfg["cfm_compact_cond_bucket_tokens"]),
                "cfm_cond_device_cache_enabled": bool(
                    mode_cfg["cfm_cond_device_cache_enabled"]
                ),
                "cfm_compact_latest_enabled": bool(
                    mode_cfg["cfm_compact_latest_enabled"]
                ),
                "cfm_compact_latest_ratio": float(
                    mode_cfg["cfm_compact_latest_ratio"]
                ),
                "cfm_compact_latest_min_tokens": int(
                    mode_cfg["cfm_compact_latest_min_tokens"]
                ),
                "cfm_compact_latest_max_tokens": int(
                    mode_cfg["cfm_compact_latest_max_tokens"]
                ),
                "cfm_compact_latest_focus_ratio": float(
                    mode_cfg["cfm_compact_latest_focus_ratio"]
                ),
                "cfm_compact_latest_support_ratio": float(
                    mode_cfg["cfm_compact_latest_support_ratio"]
                ),
                "cfm_compact_latest_context_min_tokens": int(
                    mode_cfg["cfm_compact_latest_context_min_tokens"]
                ),
                "cfm_compact_latest_context_min_ratio": float(
                    mode_cfg["cfm_compact_latest_context_min_ratio"]
                ),
                "cfm_compact_latest_boundary_width": int(
                    mode_cfg["cfm_compact_latest_boundary_width"]
                ),
                "cfm_compact_latest_boundary_ratio": float(
                    mode_cfg["cfm_compact_latest_boundary_ratio"]
                ),
                "cfm_compact_latest_boundary_min_tokens": int(
                    mode_cfg["cfm_compact_latest_boundary_min_tokens"]
                ),
                "cfm_compact_latest_bucket_tokens": predictor._cfm_normalize_budget_tokens(
                    mode_cfg["cfm_compact_latest_bucket_tokens"]
                )
                if hasattr(predictor, "_cfm_normalize_budget_tokens")
                else str(mode_cfg["cfm_compact_latest_bucket_tokens"]),
                "cfm_compact_latest_context_kernel": int(
                    mode_cfg["cfm_compact_latest_context_kernel"]
                ),
                "cfm_compact_latest_mode": str(
                    mode_cfg["cfm_compact_latest_mode"]
                ),
                "cfm_compact_latest_focus_expand_ratio": float(
                    mode_cfg["cfm_compact_latest_focus_expand_ratio"]
                ),
                "cfm_compact_latest_global_focus_suppress": float(
                    mode_cfg["cfm_compact_latest_global_focus_suppress"]
                ),
                "cfm_compact_latest_carryover_min_tokens": int(
                    mode_cfg["cfm_compact_latest_carryover_min_tokens"]
                ),
            }
        )
    targets = []
    for target in (
        predictor,
        getattr(predictor, "model", None),
        getattr(predictor, "sam2_model", None),
    ):
        if target is None:
            continue
        if any(target is existing for existing in targets):
            continue
        targets.append(target)
    for attr_name, value in assignments.items():
        applied = False
        for target in targets:
            if hasattr(target, attr_name):
                setattr(target, attr_name, value)
                applied = True
        if not applied:
            print(f"[WARN] predictor has no attribute: {attr_name}")


def report_predictor_setup(predictor, mode_cfg: Dict[str, Any], bypass_info: Optional[Dict[str, Any]]):
    image_encoder = getattr(predictor, "image_encoder", None)
    trunk = getattr(image_encoder, "trunk", None) if image_encoder is not None else None
    print(
        f"[PREDICTOR] class={predictor.__class__.__name__}, "
        f"image_encoder={image_encoder.__class__.__name__ if image_encoder is not None else 'N/A'}, "
        f"trunk={trunk.__class__.__name__ if trunk is not None else 'N/A'}"
    )
    print(
        "[MODE CFG] "
        f"mode={mode_cfg.get('mode', 'unknown')} "
        f"topk_enabled={mode_cfg['topk_enabled']} mem_keep_ratio={mode_cfg['mem_keep_ratio']} "
        f"insurance={mode_cfg['enable_insurance']} "
        f"anchor={mode_cfg['enable_anchor']} "
        f"diversity={mode_cfg['enable_diversity_bank']} "
        f"swr={mode_cfg['use_swr']} "
        f"tarr_delay={mode_cfg.get('tarr_delay', False)}"
    )
    print(
        "[ANCHOR CFG] "
        f"ratio={mode_cfg['anchor_ratio']} "
        f"min={mode_cfg['anchor_min_tokens']} "
        f"max={mode_cfg['anchor_max_tokens']} "
        f"lambda={mode_cfg['anchor_lambda']} "
        f"fusion={mode_cfg['usage_anchor_fusion_mode']}"
    )
    print(
        "[ANCHOR DEBUG CFG] "
        f"enabled={mode_cfg.get('anchor_debug_enabled', False)} "
        f"log_every={mode_cfg.get('anchor_debug_log_every', 0)} "
        f"dump_jsonl={mode_cfg.get('anchor_debug_dump_jsonl', None)}"
    )
    print(
        "[DIVERSITY CFG] "
        f"ratio={mode_cfg['diversity_keep_ratio']} "
        f"min={mode_cfg['diversity_min_tokens']} "
        f"max={mode_cfg['diversity_max_tokens']} "
        f"usage_min={mode_cfg['diversity_usage_min']} "
        f"risk_gate={mode_cfg['diversity_risk_gate']} "
        f"risk_thr={mode_cfg['diversity_risk_thr']}"
    )
    print(
        "[DIVERSITY DEBUG CFG] "
        f"enabled={mode_cfg.get('diversity_debug_enabled', False)} "
        f"log_every={mode_cfg.get('diversity_debug_log_every', 0)} "
        f"dump_jsonl={mode_cfg.get('diversity_debug_dump_jsonl', None)}"
    )
    print(
        "[CFM CFG] "
        f"profile={get_cfm_runtime_profile(mode_cfg)} "
        f"enabled={mode_cfg.get('enable_cross_frame_merge', False)} "
        f"strategy={mode_cfg.get('cfm_group_strategy', None)} "
        f"k_max={mode_cfg.get('cfm_k_max', None)} "
        f"group_size_max={mode_cfg.get('cfm_group_size_max', None)} "
        f"tau_frame={mode_cfg.get('cfm_tau_frame', None)} "
        f"facility_location={mode_cfg.get('cfm_use_facility_location', False)} "
        f"use_cache={mode_cfg.get('cfm_use_cache', None)} "
        f"direct_merge_all_old_tail={mode_cfg.get('cfm_direct_merge_all_old_tail', False)} "
        f"require_stride1={mode_cfg.get('cfm_require_stride1', None)} "
        f"ptr_layout={mode_cfg.get('cfm_expected_obj_ptr_layout', None)}"
    )
    suppressed_cfm_keys = get_suppressed_cfm_mode_keys(mode_cfg)
    if suppressed_cfm_keys:
        print(
            "[CFM PROFILE MASK] "
            f"ignored_incompatible_fields={','.join(suppressed_cfm_keys)}"
        )
    print(
        "[CFM DEBUG CFG] "
        f"enabled={mode_cfg.get('cfm_debug_enabled', False)} "
        f"log_every={mode_cfg.get('cfm_debug_log_every', 0)} "
        f"dump_jsonl={mode_cfg.get('cfm_debug_dump_jsonl', None)}"
    )
    if bypass_info is not None:
        print(
            "[SWR][BypassCkpt] "
            f"loaded={bypass_info.get('loaded_keys', 0)} "
            f"layers={bypass_info.get('loaded_layers', 0)} "
            f"skipped={bypass_info.get('skipped_keys', 0)} "
            f"remapped={bypass_info.get('remapped_keys', 0)}"
        )
    if hasattr(predictor, "report_swr_setup_once"):
        predictor.report_swr_setup_once()


def select_videos(args: argparse.Namespace, img_root: Path) -> List[str]:
    fs_videos = sorted([path.name for path in img_root.iterdir() if path.is_dir()])
    fs_video_set = set(fs_videos)

    if args.video_names:
        requested = parse_comma_list(args.video_names)
        source = "video_names"
    elif args.video_list_file:
        with open(args.video_list_file, "r", encoding="utf-8") as handle:
            requested = []
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                requested.append(line)
        requested = unique_keep_order(requested)
        source = "video_list_file"
    elif args.max_videos > 0:
        requested = fs_videos[: int(args.max_videos)]
        source = "max_videos"
    else:
        requested = fs_videos
        source = "all_videos"

    selected = [video for video in requested if video in fs_video_set]
    missing = [video for video in requested if video not in fs_video_set]
    print(f"[VIDEO SELECT] source={source}, requested={len(requested)}, selected={len(selected)}")
    if missing:
        print(f"[WARN] {len(missing)} requested videos not found under JPEGImages: {missing[:10]}")
    if not selected:
        die("No videos selected after filtering")
    return selected


def _bytes_to_mib(num_bytes: int) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def maybe_start_python_mem_report(enabled: bool):
    if enabled and not tracemalloc.is_tracing():
        tracemalloc.start(25)


def reset_cuda_peak_stats(device_text: str):
    if not torch.cuda.is_available() or not str(device_text).startswith("cuda"):
        return
    device = torch.device(device_text)
    device_index = torch.cuda.current_device() if device.index is None else device.index
    torch.cuda.reset_peak_memory_stats(device_index)


def report_cuda_mem(
    tag: str,
    *,
    device_text: Optional[str] = None,
    video_name: Optional[str] = None,
    frame_idx: Optional[int] = None,
    obj_id: Optional[int] = None,
):
    parts = [f"[MEM] {tag}"]
    if video_name is not None:
        parts.append(f"video={video_name}")
    if frame_idx is not None:
        parts.append(f"frame={int(frame_idx)}")
    if obj_id is not None:
        parts.append(f"obj={int(obj_id)}")

    if torch.cuda.is_available() and (
        device_text is None or str(device_text).startswith("cuda")
    ):
        device = torch.device(device_text or "cuda")
        device_index = torch.cuda.current_device() if device.index is None else device.index
        parts.append(
            "alloc={:.1f}MiB reserved={:.1f}MiB max_alloc={:.1f}MiB".format(
                _bytes_to_mib(torch.cuda.memory_allocated(device_index)),
                _bytes_to_mib(torch.cuda.memory_reserved(device_index)),
                _bytes_to_mib(torch.cuda.max_memory_allocated(device_index)),
            )
        )

    if tracemalloc.is_tracing():
        py_current, py_peak = tracemalloc.get_traced_memory()
        parts.append(
            "py_cur={:.1f}MiB py_peak={:.1f}MiB gc={}".format(
                _bytes_to_mib(py_current),
                _bytes_to_mib(py_peak),
                list(gc.get_count()),
            )
        )

    print(" ".join(parts))


def _lookup_obj_id(inference_state, obj_idx) -> Optional[int]:
    if not isinstance(inference_state, dict) or obj_idx is None:
        return None
    obj_idx_to_id = inference_state.get("obj_idx_to_id", {})
    return obj_idx_to_id.get(obj_idx, None)


def install_predictor_memory_probes(predictor, args):
    report_every = max(0, int(getattr(args, "mem_report_every", 0) or 0))
    if report_every <= 0:
        return lambda: None

    restore_fns = []

    original_run_single_frame_inference = getattr(
        predictor, "_run_single_frame_inference", None
    )
    if callable(original_run_single_frame_inference):

        @functools.wraps(original_run_single_frame_inference)
        def wrapped_run_single_frame_inference(*wrapped_args, **wrapped_kwargs):
            inference_state = wrapped_kwargs.get(
                "inference_state", wrapped_args[0] if len(wrapped_args) > 0 else None
            )
            obj_idx = wrapped_kwargs.get(
                "obj_idx", wrapped_args[1] if len(wrapped_args) > 1 else None
            )
            frame_idx = wrapped_kwargs.get(
                "frame_idx", wrapped_args[3] if len(wrapped_args) > 3 else None
            )
            should_report = (
                frame_idx is not None
                and int(frame_idx) % report_every == 0
                and (obj_idx is None or int(obj_idx) == 0)
            )
            if should_report:
                report_cuda_mem(
                    "single_frame_infer.before",
                    device_text=args.device,
                    video_name=None
                    if not isinstance(inference_state, dict)
                    else inference_state.get("video_name", None),
                    frame_idx=int(frame_idx),
                    obj_id=_lookup_obj_id(inference_state, obj_idx),
                )
            out = original_run_single_frame_inference(*wrapped_args, **wrapped_kwargs)
            if should_report:
                report_cuda_mem(
                    "single_frame_infer.after",
                    device_text=args.device,
                    video_name=None
                    if not isinstance(inference_state, dict)
                    else inference_state.get("video_name", None),
                    frame_idx=int(frame_idx),
                    obj_id=_lookup_obj_id(inference_state, obj_idx),
                )
            return out

        predictor._run_single_frame_inference = wrapped_run_single_frame_inference
        restore_fns.append(
            lambda original=original_run_single_frame_inference: setattr(
                predictor, "_run_single_frame_inference", original
            )
        )

    original_run_memory_encoder = getattr(predictor, "_run_memory_encoder", None)
    if callable(original_run_memory_encoder):

        @functools.wraps(original_run_memory_encoder)
        def wrapped_run_memory_encoder(*wrapped_args, **wrapped_kwargs):
            inference_state = wrapped_kwargs.get(
                "inference_state", wrapped_args[0] if len(wrapped_args) > 0 else None
            )
            frame_idx = wrapped_kwargs.get(
                "frame_idx", wrapped_args[1] if len(wrapped_args) > 1 else None
            )
            should_report = frame_idx is not None and int(frame_idx) % report_every == 0
            if should_report:
                report_cuda_mem(
                    "memory_encoder.before",
                    device_text=args.device,
                    video_name=None
                    if not isinstance(inference_state, dict)
                    else inference_state.get("video_name", None),
                    frame_idx=int(frame_idx),
                )
            out = original_run_memory_encoder(*wrapped_args, **wrapped_kwargs)
            if should_report:
                report_cuda_mem(
                    "memory_encoder.after",
                    device_text=args.device,
                    video_name=None
                    if not isinstance(inference_state, dict)
                    else inference_state.get("video_name", None),
                    frame_idx=int(frame_idx),
                )
            return out

        predictor._run_memory_encoder = wrapped_run_memory_encoder
        restore_fns.append(
            lambda original=original_run_memory_encoder: setattr(
                predictor, "_run_memory_encoder", original
            )
        )

    def _restore():
        for restore_fn in restore_fns:
            restore_fn()

    return _restore


def cleanup_inference_state(
    predictor,
    state,
    *,
    device_text: str,
    video_name: Optional[str] = None,
    cuda_cleanup: bool = True,
):
    if state is not None:
        try:
            if hasattr(predictor, "reset_state"):
                predictor.reset_state(state)
        except Exception as exc:
            print(f"[WARN] reset_state cleanup failed for {video_name}: {exc}")
        if isinstance(state, dict):
            state.clear()
    gc.collect()
    if cuda_cleanup and torch.cuda.is_available() and str(device_text).startswith("cuda"):
        torch.cuda.empty_cache()


def apply_predictor_runtime_controls(predictor, args: argparse.Namespace):
    if hasattr(predictor, "swr_force_fp32"):
        predictor.swr_force_fp32 = bool(args.force_fp32)
    for target in iter_unique_predictor_targets(predictor):
        if hasattr(target, "enable_module_timing"):
            target.enable_module_timing = bool(args.module_timing)
        if hasattr(target, "module_timing_sync_cuda"):
            target.module_timing_sync_cuda = bool(args.module_timing)
        if hasattr(target, "dump_retained_tokens"):
            target.dump_retained_tokens = bool(args.dump_retained_tokens)
        if hasattr(target, "dump_frames"):
            target.dump_frames = str(args.dump_frames or "")
        if hasattr(target, "dump_video"):
            target.dump_video = str(args.dump_video or "")
        if hasattr(target, "dump_token_dir"):
            target.dump_token_dir = None if args.dump_token_dir in (None, "") else str(args.dump_token_dir)
        if hasattr(target, "dump_method_name"):
            target.dump_method_name = "ours"


def iter_unique_predictor_targets(predictor):
    targets = []
    for target in (
        predictor,
        getattr(predictor, "model", None),
        getattr(predictor, "sam2_model", None),
    ):
        if target is None:
            continue
        if any(target is existing for existing in targets):
            continue
        targets.append(target)
    return targets


def reset_predictor_module_timing(predictor):
    for target in iter_unique_predictor_targets(predictor):
        if hasattr(target, "reset_module_timing_stats"):
            target.reset_module_timing_stats()


def collect_predictor_module_timing(predictor) -> Dict[str, float]:
    base_keys = [
        "image_encoder_time_sec",
        "memory_attention_time_sec",
        "memory_attention_kernel_time_sec",
        "memory_attention_path_time_sec",
        "memory_fetch_sec",
        "memory_pack_concat_sec",
        "memory_cpu_gpu_transfer_sec",
        "memory_attention_input_build_sec",
        "memory_attention_forward_sec",
        "memory_bank_tokens_before",
        "memory_bank_tokens_after",
        "cond_memory_tokens",
        "noncond_memory_tokens_before",
        "noncond_memory_tokens_after",
        "merged_old_tail_tokens",
        "insurance_memory_tokens",
        "obj_ptr_tokens",
        "memory_attention_input_tokens",
        "memory_bank_bytes_before",
        "memory_bank_bytes_after",
        "cond_memory_bytes",
        "noncond_memory_bytes_before",
        "noncond_memory_bytes_after",
        "merged_old_tail_bytes",
        "insurance_memory_bytes",
        "obj_ptr_bytes",
        "memory_attention_input_bytes",
        "memory_bank_tokens_before_max",
        "memory_bank_tokens_after_max",
        "memory_bank_bytes_before_max",
        "memory_bank_bytes_after_max",
        "memory_attention_input_tokens_max",
        "memory_attention_input_bytes_max",
        "cuda_peak_allocated_mb",
        "cuda_peak_reserved_mb",
    ]
    max_keys = {
        "memory_bank_tokens_before_max",
        "memory_bank_tokens_after_max",
        "memory_bank_bytes_before_max",
        "memory_bank_bytes_after_max",
        "memory_attention_input_tokens_max",
        "memory_attention_input_bytes_max",
        "cuda_peak_allocated_mb",
        "cuda_peak_reserved_mb",
    }
    totals = {
        key: 0.0 for key in base_keys
    }
    for target in iter_unique_predictor_targets(predictor):
        if not hasattr(target, "get_module_timing_stats"):
            continue
        stats = target.get_module_timing_stats()
        for key, value in stats.items():
            value = float(value or 0.0)
            if key in max_keys or key.endswith("_max"):
                totals[key] = max(float(totals.get(key, 0.0)), value)
            else:
                totals[key] = float(totals.get(key, 0.0)) + value
    return totals


def make_autocast_context(device_text: str, force_fp32: bool):
    if bool(force_fp32):
        return nullcontext()
    if str(device_text).startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def get_precision_backend_state(device_text: str, force_fp32: bool) -> Dict[str, Any]:
    cuda_active = str(device_text).startswith("cuda") and torch.cuda.is_available()
    if bool(force_fp32):
        mode = "strict_fp32"
    elif cuda_active:
        mode = "bf16"
    else:
        mode = "fp32_cpu"
    return {
        "mode": mode,
        "autocast": "cuda_bfloat16" if mode == "bf16" else "disabled",
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": (
            bool(torch.backends.cuda.matmul.allow_tf32) if cuda_active else None
        ),
        "cudnn_allow_tf32": (
            bool(torch.backends.cudnn.allow_tf32) if cuda_active else None
        ),
    }


def configure_precision_backend(
    device_text: str, force_fp32: bool
) -> Dict[str, Any]:
    """Apply the public BF16 or strict-FP32 execution policy."""
    strict_fp32 = bool(force_fp32)
    torch.set_float32_matmul_precision("highest" if strict_fp32 else "high")
    if strict_fp32 and str(device_text).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    state = get_precision_backend_state(device_text, force_fp32)
    print(f"[PRECISION] {json.dumps(state, sort_keys=True)}")
    return state


def make_run_dir(out_root: Path, mode: str) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = out_root / f"{timestamp}_{mode}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def gather_prompt_mask(
    ann_vid: Path,
    obj_id: int,
    first_stem: str,
    first_gt_lab: Optional[np.ndarray],
    start_stem: str,
    gt_stems_all: List[str],
    stem2idx: Dict[str, int],
) -> Tuple[Optional[int], Optional[str], Optional[np.ndarray]]:
    prompt_stem = first_stem
    prompt_idx = 0
    gt_lab = first_gt_lab
    gt_png = ann_vid / f"{prompt_stem}.png"

    if gt_lab is None or (not gt_png.exists()):
        prompt_stem = start_stem
        prompt_idx = stem2idx.get(prompt_stem, None)
        gt_png = ann_vid / f"{prompt_stem}.png"
        if prompt_idx is None or (not gt_png.exists()):
            start_int = safe_int_stem(start_stem)
            candidate = None
            if start_int is not None:
                for stem in gt_stems_all:
                    value = safe_int_stem(stem)
                    if value is None:
                        continue
                    if value >= start_int and (ann_vid / f"{stem}.png").exists():
                        candidate = stem
                        break
            if candidate is None and gt_stems_all:
                candidate = gt_stems_all[0]
            if candidate is None:
                return None, None, None
            prompt_stem = candidate
            prompt_idx = stem2idx.get(prompt_stem, None)
            gt_png = ann_vid / f"{prompt_stem}.png"
        if prompt_idx is None or (not gt_png.exists()):
            return None, None, None
        gt_lab = load_label_png(gt_png)

    if gt_lab is None:
        return None, None, None

    if gt_lab.max() <= 1:
        gt_mask = gt_lab > 0
    else:
        gt_mask = gt_lab == int(obj_id)

    if gt_mask.sum() == 0 and prompt_stem == first_stem:
        start_png = ann_vid / f"{start_stem}.png"
        if start_stem in stem2idx and start_png.exists():
            gt_lab2 = load_label_png(start_png)
            gt_mask2 = (gt_lab2 == int(obj_id)) if gt_lab2.max() > 1 else (gt_lab2 > 0)
            if gt_mask2.sum() > 0:
                prompt_stem = start_stem
                prompt_idx = stem2idx[start_stem]
                gt_mask = gt_mask2

    if gt_mask.sum() == 0:
        return None, None, None
    return int(prompt_idx), prompt_stem, gt_mask


def run_eval(
    args: argparse.Namespace,
    mode_cfg: Dict[str, Any],
    run_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    lvos_root = Path(args.lvos_root)
    img_root = lvos_root / "JPEGImages"
    ann_root = lvos_root / "Annotations"
    meta_path = Path(args.meta_json)
    out_root = run_dir / "predictions"
    mp4_cache_dir = Path(args.out_root) / "_mp4_cache"

    ensure_exists(lvos_root, "LVOS root")
    ensure_exists(img_root, "JPEGImages root")
    ensure_exists(ann_root, "Annotations root")
    ensure_exists(meta_path, "meta.json")
    ensure_exists(Path(args.checkpoint), "checkpoint")
    if args.video_list_file:
        ensure_exists(Path(args.video_list_file), "video_list_file")
    if args.bypass_ckpt:
        ensure_exists(Path(args.bypass_ckpt), "bypass_ckpt")
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        die("CUDA device requested but torch.cuda.is_available() is False")

    maybe_start_python_mem_report(bool(args.python_mem_report))
    predictor, resolved_config_name, _ = build_predictor(args, mode_cfg)
    restore_predictor_memory_probes = install_predictor_memory_probes(predictor, args)
    report_cuda_mem("model.loaded", device_text=args.device)
    meta = load_meta(meta_path)
    videos = select_videos(args, img_root)

    total_prop_frames = 0
    total_video_frames = 0
    total_eval_frames = 0
    per_object_rows: List[Dict[str, Any]] = []
    timing_rows: List[Dict[str, Any]] = []

    autocast_ctx = make_autocast_context(args.device, bool(args.force_fp32))
    try:
        with torch.inference_mode():
            with autocast_ctx:
                for video_index, vid in enumerate(videos, start=1):
                    # Whole-video wall time: init + propagate + save I/O + eval + bookkeeping.
                    video_start = time.perf_counter()
                    reset_predictor_module_timing(predictor)
                    img_vid = img_root / vid
                    ann_vid = ann_root / vid
                    if not (img_vid.exists() and ann_vid.exists()):
                        print(f"[WARN] skip {vid}: missing image or annotation directory")
                        continue

                    frames = list_sorted(img_vid, exts=(".jpg", ".jpeg"))
                    gt_pngs = list_sorted(ann_vid, exts=(".png",))
                    if not frames or not gt_pngs:
                        print(f"[WARN] skip {vid}: empty frames or annotations")
                        continue

                    stem2idx = {path.stem: idx for idx, path in enumerate(frames)}
                    gt_stems_all = [path.stem for path in gt_pngs if path.stem in stem2idx]
                    if not gt_stems_all:
                        print(f"[WARN] skip {vid}: no GT stems match frame stems")
                        continue

                    meta_vid = meta.get(vid, None)
                    if not (
                        isinstance(meta_vid, dict)
                        and "objects" in meta_vid
                        and isinstance(meta_vid["objects"], dict)
                    ):
                        print(f"[WARN] skip {vid}: not found or malformed in meta.json")
                        continue

                    obj_infos = []
                    for obj_id_text, info in meta_vid["objects"].items():
                        try:
                            obj_id = int(obj_id_text)
                        except Exception:
                            continue
                        if not (
                            isinstance(info, dict)
                            and "frame_range" in info
                            and isinstance(info["frame_range"], dict)
                        ):
                            continue
                        frame_range = info["frame_range"]
                        start_stem = str(frame_range.get("start", "")).strip()
                        end_stem = str(frame_range.get("end", "")).strip()
                        if not start_stem or not end_stem:
                            continue
                        obj_infos.append((obj_id, start_stem, end_stem))

                    if not obj_infos:
                        print(f"[WARN] skip {vid}: no valid objects in meta.json entry")
                        continue

                    obj_infos = sorted(obj_infos, key=lambda item: item[0])
                    if int(args.max_objects_per_video) > 0:
                        obj_infos = obj_infos[: int(args.max_objects_per_video)]

                    state = None
                    report_cuda_mem(
                        "video.start.before_init", device_text=args.device, video_name=vid
                    )
                    reset_cuda_peak_stats(args.device)
                    try:
                        # Init time covers inference-state creation and first-frame prompt injection.
                        init_start = time.perf_counter()
                        state, init_mode = init_state_with_fallback(
                            predictor,
                            img_vid,
                            vid,
                            mp4_cache_dir=mp4_cache_dir,
                            offload_video_to_cpu=bool(args.offload_video_to_cpu),
                            offload_state_to_cpu=bool(args.offload_state_to_cpu),
                        )
                        state["video_name"] = vid
                        report_cuda_mem(
                            "video.start.after_init",
                            device_text=args.device,
                            video_name=vid,
                        )

                        obj_eval_stems: Dict[int, List[str]] = {}
                        obj_prompt_idx: Dict[int, int] = {}
                        obj_target_hw: Optional[Tuple[int, int]] = None
                        prompt_ok = 0
                        prompt_fail = 0

                        first_stem = frames[0].stem
                        first_gt_png = ann_vid / f"{first_stem}.png"
                        first_gt_lab = (
                            load_label_png(first_gt_png) if first_gt_png.exists() else None
                        )

                        for obj_id, start_stem, end_stem in obj_infos:
                            prompt_idx, prompt_stem, gt_mask = gather_prompt_mask(
                                ann_vid=ann_vid,
                                obj_id=obj_id,
                                first_stem=first_stem,
                                first_gt_lab=first_gt_lab,
                                start_stem=start_stem,
                                gt_stems_all=gt_stems_all,
                                stem2idx=stem2idx,
                            )
                            if prompt_idx is None or prompt_stem is None or gt_mask is None:
                                print(f"  [WARN] {vid}/{obj_id}: cannot find usable prompt mask")
                                prompt_fail += 1
                                continue

                            if obj_target_hw is None:
                                obj_target_hw = gt_mask.shape

                            ok = add_mask_prompt_first_choice(
                                predictor,
                                state,
                                int(prompt_idx),
                                int(obj_id),
                                gt_mask,
                            )
                            if not ok:
                                print(f"  [WARN] {vid}/{obj_id}: add mask prompt failed")
                                prompt_fail += 1
                                continue

                            obj_prompt_idx[int(obj_id)] = int(prompt_idx)
                            eval_stems = in_range_stems(gt_stems_all, start_stem, end_stem)
                            if not eval_stems:
                                print(
                                    f"  [WARN] {vid}/{obj_id}: empty eval stems after frame_range filter"
                                )
                                prompt_fail += 1
                                continue
                            obj_eval_stems[int(obj_id)] = eval_stems
                            prompt_ok += 1

                        init_time_sec = float(time.perf_counter() - init_start)

                        if prompt_ok == 0:
                            print(f"[WARN] skip {vid}: no objects successfully prompted")
                            continue

                        gt_idx_set = set()
                        for stems in obj_eval_stems.values():
                            for stem in stems:
                                idx = stem2idx.get(stem, None)
                                if idx is not None:
                                    gt_idx_set.add(idx)
                        if not gt_idx_set:
                            print(f"[WARN] skip {vid}: empty gt_idx_set after filtering")
                            continue

                        total_video_frames += len(frames)
                        total_eval_frames += sum(len(stems) for stems in obj_eval_stems.values())

                        print(
                            f"[{video_index}/{len(videos)}] {vid}: "
                            f"frames={len(frames)} objs(meta)={len(obj_infos)} "
                            f"prompted={prompt_ok} prompt_fail={prompt_fail} init={init_mode}"
                        )

                        saved_per_obj = {obj_id: 0 for obj_id in obj_eval_stems.keys()}
                        target_hw = obj_target_hw
                        video_prop_frames = 0
                        save_io_time_sec = 0.0

                        report_cuda_mem(
                            "propagate.before", device_text=args.device, video_name=vid
                        )
                        reset_cuda_peak_stats(args.device)
                        # Prop time is the wall time of the propagation loop with save I/O removed.
                        prop_loop_start = time.perf_counter()
                        for frame_idx, out_ids, out_masks in predictor.propagate_in_video(state):
                            total_prop_frames += 1
                            video_prop_frames += 1
                            if int(args.mem_report_every) > 0 and (
                                int(frame_idx) % int(args.mem_report_every) == 0
                            ):
                                report_cuda_mem(
                                    "propagate.frame",
                                    device_text=args.device,
                                    video_name=vid,
                                    frame_idx=int(frame_idx),
                                )
                            if frame_idx not in gt_idx_set:
                                continue

                            frame_stem = frames[frame_idx].stem
                            obj_to_slot = {int(obj_id): slot for slot, obj_id in enumerate(out_ids)}
                            for obj_id in obj_eval_stems.keys():
                                if frame_stem not in obj_eval_stems[obj_id]:
                                    continue
                                slot = obj_to_slot.get(int(obj_id), None)
                                if slot is None:
                                    continue
                                pred_bool = pred_to_bool(out_masks[slot], target_hw=target_hw)
                                out_path = out_root / vid / str(obj_id) / f"{frame_stem}.png"
                                save_io_start = time.perf_counter()
                                save_bool_mask_png(pred_bool, out_path)
                                save_io_time_sec += float(time.perf_counter() - save_io_start)
                                saved_per_obj[obj_id] += 1
                        prop_loop_wall_time_sec = float(time.perf_counter() - prop_loop_start)
                        prop_only_time_sec = max(0.0, prop_loop_wall_time_sec - save_io_time_sec)
                        report_cuda_mem(
                            "propagate.after", device_text=args.device, video_name=vid
                        )

                        # Eval time only covers metric computation from saved predictions and GT.
                        eval_start = time.perf_counter()
                        for obj_id, stems in obj_eval_stems.items():
                            pred_dir = out_root / vid / str(obj_id)
                            row = eval_object(pred_dir, ann_vid, int(obj_id), stems)
                            row["video"] = vid
                            row["prompt_idx"] = int(obj_prompt_idx.get(obj_id, -1))
                            row["saved_masks"] = int(saved_per_obj.get(obj_id, 0))
                            per_object_rows.append(row)
                            print(
                                f"  obj={obj_id:>3d} prompt_idx={row['prompt_idx']:>6d} "
                                f"saved={row['saved_masks']:>4d} "
                                f"J={row['J']:.4f} F={row['F']:.4f} JF={row['JF']:.4f}"
                            )
                        eval_time_sec = float(time.perf_counter() - eval_start)

                        video_time_sec = float(time.perf_counter() - video_start)
                        module_timing = collect_predictor_module_timing(predictor)
                        prop_only_fps = (
                            float(video_prop_frames) / prop_only_time_sec
                            if prop_only_time_sec > 0
                            else 0.0
                        )
                        video_pipeline_fps = (
                            float(video_prop_frames) / video_time_sec
                            if video_time_sec > 0
                            else 0.0
                        )
                        timing_rows.append(
                            {
                                "video": vid,
                                "n_objects": prompt_ok,
                                "n_frames": len(frames),
                                "prop_frames": video_prop_frames,
                                "num_video_frames": len(frames),
                                "num_prompted_objects": prompt_ok,
                                "propagate_frames": video_prop_frames,
                                "eval_frames": sum(len(stems) for stems in obj_eval_stems.values()),
                                "init_time_sec": init_time_sec,
                                "prop_only_time_sec": prop_only_time_sec,
                                "save_io_time_sec": save_io_time_sec,
                                "eval_time_sec": eval_time_sec,
                                "image_encoder_time_sec": float(
                                    module_timing["image_encoder_time_sec"]
                                ),
                                "memory_attention_time_sec": float(
                                    module_timing["memory_attention_time_sec"]
                                ),
                                "memory_attention_kernel_time_sec": float(
                                    module_timing["memory_attention_kernel_time_sec"]
                                ),
                                "memory_attention_path_time_sec": float(
                                    module_timing["memory_attention_path_time_sec"]
                                ),
                                "video_pipeline_time_sec": video_time_sec,
                                "prop_only_fps": prop_only_fps,
                                "video_pipeline_fps": video_pipeline_fps,
                                "time_sec": video_time_sec,
                                "fps": video_pipeline_fps,
                            }
                        )
                    finally:
                        cleanup_inference_state(
                            predictor,
                            state,
                            device_text=args.device,
                            video_name=vid,
                            cuda_cleanup=bool(args.cuda_cleanup_per_video),
                        )
                        report_cuda_mem(
                            "video.end.after_cleanup",
                            device_text=args.device,
                            video_name=vid,
                        )
    finally:
        restore_predictor_memory_probes()

    summary = build_summary(
        rows=per_object_rows,
        timing_rows=timing_rows,
        total_prop_frames=total_prop_frames,
        total_video_frames=total_video_frames,
        total_eval_frames=total_eval_frames,
        mode=args.mode,
        resolved_config_name=resolved_config_name,
    )
    return per_object_rows, timing_rows, summary


def list_sorted(frames_dir: Path, exts=(".jpg", ".jpeg", ".png")) -> List[Path]:
    items = [p for p in frames_dir.iterdir() if p.suffix.lower() in exts]
    return sorted(items)


def load_label_png(path_value: Path) -> np.ndarray:
    arr = np.array(Image.open(path_value))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.int32)


def load_mask_bool(path_value: Path) -> np.ndarray:
    arr = np.array(Image.open(path_value))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr > 0


def save_bool_mask_png(mask_bool: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask_bool.astype(np.uint8) * 255, mode="L").save(out_path)


def frames_dir_to_mp4(frames_dir: Path, out_mp4: Path, fps: int):
    frames = list_sorted(frames_dir, exts=(".jpg", ".jpeg"))
    if not frames:
        die(f"No frames found in {frames_dir}")

    first = cv2.imread(str(frames[0]))
    if first is None:
        die(f"Failed to read first frame: {frames[0]}")
    height, width = first.shape[:2]

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        die(f"Failed to open VideoWriter for {out_mp4}")

    for frame_path in frames:
        image = cv2.imread(str(frame_path))
        if image is None:
            die(f"Failed to read frame: {frame_path}")
        if image.shape[0] != height or image.shape[1] != width:
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        writer.write(image)
    writer.release()


def init_state_with_fallback(
    predictor,
    frames_dir: Path,
    video_id: str,
    mp4_cache_dir: Path,
    offload_video_to_cpu: bool = False,
    offload_state_to_cpu: bool = False,
) -> Tuple[Any, str]:
    try:
        return (
            predictor.init_state(
                str(frames_dir),
                offload_video_to_cpu=bool(offload_video_to_cpu),
                offload_state_to_cpu=bool(offload_state_to_cpu),
            ),
            "dir",
        )
    except Exception as exc:
        print(f"[INFO] init_state(dir) failed for {video_id}, fallback to mp4: {exc}")

    mp4_path = mp4_cache_dir / f"{video_id}.mp4"
    if not mp4_path.exists():
        frames_dir_to_mp4(frames_dir, mp4_path, fps=DEFAULT_MP4_FPS)
    return (
        predictor.init_state(
            str(mp4_path),
            offload_video_to_cpu=bool(offload_video_to_cpu),
            offload_state_to_cpu=bool(offload_state_to_cpu),
        ),
        "mp4",
    )


def safe_int_stem(stem: str) -> Optional[int]:
    try:
        return int(stem)
    except Exception:
        return None


def in_range_stems(all_stems: List[str], start_stem: str, end_stem: str) -> List[str]:
    start_int = safe_int_stem(start_stem)
    end_int = safe_int_stem(end_stem)
    if start_int is None or end_int is None:
        return list(all_stems)

    out = []
    for stem in all_stems:
        value = safe_int_stem(stem)
        if value is None:
            continue
        if start_int <= value <= end_int:
            out.append(stem)
    return out


def mask_to_box_xyxy(mask_bool: np.ndarray) -> Optional[np.ndarray]:
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def _to_2d_tensor(mask_value: torch.Tensor) -> torch.Tensor:
    if not isinstance(mask_value, torch.Tensor):
        mask_value = torch.as_tensor(mask_value)
    mask_value = mask_value.squeeze()
    if mask_value.ndim == 3:
        if mask_value.shape[0] in (1, 3):
            mask_value = mask_value[0]
        elif mask_value.shape[-1] in (1, 3):
            mask_value = mask_value[..., 0]
        else:
            mask_value = mask_value[0]
    if mask_value.ndim != 2:
        raise ValueError(f"Cannot convert mask to 2D, got shape {tuple(mask_value.shape)}")
    return mask_value


def pred_to_bool(pred_tensor: torch.Tensor, target_hw=None) -> np.ndarray:
    mask_2d = _to_2d_tensor(pred_tensor).float()
    mask_np = mask_2d.detach().cpu().numpy()
    if target_hw is not None:
        target_hw = tuple(target_hw)
        if mask_np.shape != target_hw and mask_np.T.shape == target_hw:
            mask_np = mask_np.T

    if mask_np.min() < -0.5 or mask_np.max() > 1.5:
        return mask_np > 0.0
    return mask_np > 0.5


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def seg2bmap(seg: np.ndarray) -> np.ndarray:
    seg = seg.astype(np.uint8)
    eroded = cv2.erode(seg, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return (seg ^ eroded).astype(np.uint8)


def boundary_f_measure(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0

    height, width = pred.shape
    diag = math.sqrt(height * height + width * width)
    tol = max(1, int(round(0.008 * diag)))

    pred_boundary = seg2bmap(pred)
    gt_boundary = seg2bmap(gt)

    pred_dt = cv2.distanceTransform((1 - pred_boundary).astype(np.uint8), cv2.DIST_L2, 3)
    gt_dt = cv2.distanceTransform((1 - gt_boundary).astype(np.uint8), cv2.DIST_L2, 3)

    match_pred = (pred_boundary > 0) & (gt_dt <= tol)
    match_gt = (gt_boundary > 0) & (pred_dt <= tol)

    num_pred = int((pred_boundary > 0).sum())
    num_gt = int((gt_boundary > 0).sum())

    precision = float(match_pred.sum()) / float(num_pred) if num_pred > 0 else 0.0
    recall = float(match_gt.sum()) / float(num_gt) if num_gt > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def eval_object(pred_dir: Path, gt_dir: Path, obj_id: int, frame_stems: List[str]) -> Dict[str, Any]:
    j_scores = []
    f_scores = []
    used = 0
    for stem in frame_stems:
        gt_png = gt_dir / f"{stem}.png"
        pred_png = pred_dir / f"{stem}.png"
        if (not gt_png.exists()) or (not pred_png.exists()):
            continue

        gt_lab = load_label_png(gt_png)
        if gt_lab.max() <= 1:
            gt_mask = gt_lab > 0
        else:
            gt_mask = gt_lab == int(obj_id)
        pred_mask = load_mask_bool(pred_png)

        j_scores.append(mask_iou(pred_mask, gt_mask))
        f_scores.append(boundary_f_measure(pred_mask, gt_mask))
        used += 1

    if used == 0:
        return {
            "video": gt_dir.parent.name,
            "obj_id": int(obj_id),
            "n_frames": 0,
            "J": 0.0,
            "F": 0.0,
            "JF": 0.0,
        }

    mean_j = float(np.mean(j_scores))
    mean_f = float(np.mean(f_scores))
    return {
        "video": gt_dir.parent.name,
        "obj_id": int(obj_id),
        "n_frames": used,
        "J": mean_j,
        "F": mean_f,
        "JF": 0.5 * (mean_j + mean_f),
    }


def load_meta(meta_path: Path) -> Dict[str, Any]:
    with open(meta_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and "videos" in data and isinstance(data["videos"], dict):
        return data["videos"]
    if isinstance(data, dict):
        return data
    die(f"Unsupported meta.json format: {meta_path}")


def add_mask_prompt_first_choice(
    predictor,
    state,
    frame_idx: int,
    obj_id: int,
    mask_bool: np.ndarray,
) -> bool:
    mask_u8 = mask_bool.astype(np.uint8)
    if hasattr(predictor, "add_new_mask"):
        try:
            predictor.add_new_mask(state, frame_idx=frame_idx, obj_id=int(obj_id), mask=mask_u8)
            return True
        except TypeError:
            try:
                predictor.add_new_mask(state, frame_idx, int(obj_id), mask_u8)
                return True
            except Exception:
                pass
        except Exception:
            pass

    if hasattr(predictor, "add_new_points_or_box"):
        box = mask_to_box_xyxy(mask_bool)
        if box is None:
            return False
        try:
            predictor.add_new_points_or_box(state, frame_idx=frame_idx, obj_id=int(obj_id), box=box)
            return True
        except TypeError:
            try:
                predictor.add_new_points_or_box(state, frame_idx, int(obj_id), box=box)
                return True
            except Exception:
                return False
        except Exception:
            return False

    return False


def write_json(path_value: Path, data: Dict[str, Any]):
    path_value.parent.mkdir(parents=True, exist_ok=True)
    with open(path_value, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def write_csv(path_value: Path, fieldnames: List[str], rows: List[Dict[str, Any]]):
    path_value.parent.mkdir(parents=True, exist_ok=True)
    with open(path_value, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8") if streams else "utf-8"

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)


def setup_run_logging(run_dir: Path):
    log_path = run_dir / "run.log"
    log_fp = open(log_path, "w", encoding="utf-8")
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    sys.stdout = TeeStream(orig_stdout, log_fp)
    sys.stderr = TeeStream(orig_stderr, log_fp)
    return log_fp, orig_stdout, orig_stderr


def restore_run_logging(log_fp, orig_stdout, orig_stderr):
    sys.stdout = orig_stdout
    sys.stderr = orig_stderr
    log_fp.close()


if __name__ == "__main__":
    main()
