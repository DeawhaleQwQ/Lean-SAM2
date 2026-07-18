"""LVOSv2 inference runner used by the Lean-SAM2 public entry point."""

import gc
import os
import random
import sys
import json
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

import lvos.runner as lvos_runner
from lvos.runner import (
    apply_runtime_predictor_config,
    apply_predictor_runtime_controls,
    build_model_runtime_hydra_overrides,
    build_summary,
    collect_predictor_module_timing,
    cleanup_inference_state,
    configure_precision_backend,
    ensure_exists,
    ensure_local_sam2_import,
    get_precision_backend_state,
    install_predictor_memory_probes,
    make_run_dir,
    maybe_start_python_mem_report,
    normalize_config_name,
    parse_args,
    public_args_dict,
    report_cuda_mem,
    report_predictor_setup,
    reset_cuda_peak_stats,
    resolve_mode_config,
    restore_run_logging,
    safe_int_stem,
    select_videos,
    setup_run_logging,
    reset_predictor_module_timing,
    write_csv,
    write_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DEFAULT_CONFIG = str(
    REPO_ROOT / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_b+.yaml"
)
LOCAL_DEFAULT_CHECKPOINT = str(
    REPO_ROOT / "checkpoints" / "sam2.1_hiera_base_plus.pt"
)
LOCAL_DEFAULT_LVOS_ROOT = str(REPO_ROOT / "datasets" / "LVOSv2" / "valid")
LOCAL_DEFAULT_META_JSON = str(REPO_ROOT / "datasets" / "LVOSv2" / "valid" / "meta.json")
LOCAL_DEFAULT_OUT_ROOT = str(REPO_ROOT / "outputs" / "lvos_inference")

lvos_runner.DEFAULT_CONFIG = LOCAL_DEFAULT_CONFIG
lvos_runner.DEFAULT_CHECKPOINT = LOCAL_DEFAULT_CHECKPOINT
lvos_runner.DEFAULT_LVOS_ROOT = LOCAL_DEFAULT_LVOS_ROOT
lvos_runner.DEFAULT_META_JSON = LOCAL_DEFAULT_META_JSON
lvos_runner.DEFAULT_OUT_ROOT = LOCAL_DEFAULT_OUT_ROOT

# Follow the separate-per-object prompting flow used by the public VOS entry point.
OFFICIAL_SCORE_THRESH = 0.0
OFFICIAL_ALIGNMENT = {
    "inference_flow": "lvos_separate_per_object",
    "apply_postprocessing": False,
    "use_all_masks": False,
    # LVOS in vos_inference_main.py uses packed multi-object PNG, not per-object PNG dirs.
    "per_obj_png_file": False,
    # non_overlap_masks follows per_obj_png_file semantics in official scripts.
    "non_overlap_masks": True,
    "prompt_source": "input_mask_dir_scan_only",
    "eval_frame_source": "all_annotation_frames_without_meta",
    "autocast": "cuda_bfloat16_when_force_fp32_is_disabled",
    "seed": 1234,
    "predictor_lifecycle": "rebuild_per_video",
}

DAVIS_PALETTE = b"\x00\x00\x00\x80\x00\x00\x00\x80\x00\x80\x80\x00\x00\x00\x80\x80\x00\x80\x00\x80\x80\x80\x80\x80@\x00\x00\xc0\x00\x00@\x80\x00\xc0\x80\x00@\x00\x80\xc0\x00\x80@\x80\x80\xc0\x80\x80\x00@\x00\x80@\x00\x00\xc0\x00\x80\xc0\x00\x00@\x80\x80@\x80\x00\xc0\x80\x80\xc0\x80@@\x00\xc0@\x00@\xc0\x00\xc0\xc0\x00@@\x80\xc0@\x80@\xc0\x80\xc0\xc0\x80\x00\x00@\x80\x00@\x00\x80@\x80\x80@\x00\x00\xc0\x80\x00\xc0\x00\x80\xc0\x80\x80\xc0@\x00@@\x00\xc0@\x80@\xc0\x80@@\x00\xc0@\x00\xc0\xc0\x80\xc0\xc0\x80 \x00\x00\xa0\x00\x00 \x80\x00\xa0\x80\x00 \x00\x80\xa0\x00\x80 \x80\x80\xa0\x80\x80`\x00\x00\xe0\x00\x00`\x80\x00\xe0\x80\x00`\x00\x80\xe0\x00\x80`\x80\x80\xe0\x80\x80 \x00@\xa0\x00@ \x80@\xa0\x80@ \x00\xc0\xa0\x00\xc0 \x80\xc0\xa0\x80\xc0`\x00@\xe0\x00@`\x80@\xe0\x80@`\x00\xc0\xe0\x00\xc0`\x80\xc0\xe0\x80\xc0 \x00 \xa0\x00  \x80 \xa0\x80  \x00\xa0\xa0\x00\xa0 \x80\xa0\xa0\x80\xa0`\x00 \xe0\x00 `\x80 \xe0\x80 `\x00\xa0\xe0\x00\xa0`\x80\xa0\xe0\x80\xa0 \x00`\xa0\x00` \x80`\xa0\x80` \x00\xe0\xa0\x00\xe0 \x80\xe0\xa0\x80\xe0`\x00`\xe0\x00``\x80`\xe0\x80``\x00\xe0\xe0\x00\xe0`\x80\xe0\xe0\x80\xe0\x00@\x00\x80@\x00\x00\xc0\x00\x80\xc0\x00\x00@\x80\x80@\x80\x00\xc0\x80\x80\xc0\x80@\x00@\xc0\x00@@\x80@\xc0\x80@@\x00\xc0\xc0\x00\xc0@\x80\xc0\xc0\x80\xc0\x00@ \x80@ \x00\xc0 \x80\xc0 \x00@\xa0\x80@\xa0\x00\xc0\xa0\x80\xc0\xa0@@ \xc0@ @@@\xa0\xc0@\xa0@\xc0\xa0\xc0\xc0\xa0\x00@@\x80@@\x00\xc0@\x80\xc0@\x00@\xc0\x80@\xc0\x00\xc0\xc0\x80\xc0\xc0@@@\xc0@@@\xc0@\xc0\xc0@\xc0@\xc0\xc0\xc0\xc0\xc0 \x00\x00\xa0\x00\x00 \x80\x00\xa0\x80\x00 \x00\x80\xa0\x00\x80 \x80\x80\xa0\x80\x80`\x00\x00\xe0\x00\x00`\x80\x00\xe0\x80\x00`\x00\x80\xe0\x00\x80`\x80\x80\xe0\x80\x80 \x00@\xa0\x00@ \x80@\xa0\x80@ \x00\xc0\xa0\x00\xc0 \x80\xc0\xa0\x80\xc0`\x00@\xe0\x00@`\x80@\xe0\x80@`\x00\xc0\xe0\x00\xc0`\x80\xc0\xe0\x80\xc0 \x00 \xa0\x00  \x80 \xa0\x80  \x00\xa0\xa0\x00\xa0 \x80\xa0\xa0\x80\xa0`\x00 \xe0\x00 `\x80 \xe0\x80 `\x00\xa0\xe0\x00\xa0`\x80\xa0\xe0\x80\xa0 \x00`\xa0\x00` \x80`\xa0\x80` \x00\xe0\xa0\x00\xe0 \x80\xe0\xa0\x80\xe0`\x00`\xe0\x00``\x80`\xe0\x80``\x00\xe0\xe0\x00\xe0`\x80\xe0\xe0\x80\xe0"


def load_ann_png(path: Path):
    mask = Image.open(path)
    palette = mask.getpalette()
    mask = np.array(mask).astype(np.uint8)
    return mask, palette


def save_ann_png(path: Path, mask: np.ndarray, palette) -> None:
    assert mask.dtype == np.uint8
    assert mask.ndim == 2
    path.parent.mkdir(parents=True, exist_ok=True)
    output_mask = Image.fromarray(mask)
    output_mask.putpalette(palette)
    output_mask.save(path)


def get_per_obj_mask(mask: np.ndarray) -> Dict[int, np.ndarray]:
    object_ids = np.unique(mask)
    object_ids = object_ids[object_ids > 0].tolist()
    return {int(object_id): (mask == object_id) for object_id in object_ids}


def put_per_obj_mask(
    per_obj_mask: Dict[int, np.ndarray], height: int, width: int
) -> np.ndarray:
    packed_mask = np.zeros((height, width), dtype=np.uint8)
    for object_id in sorted(per_obj_mask, reverse=True):
        object_mask = np.asarray(per_obj_mask[object_id]).reshape(height, width)
        packed_mask[object_mask] = int(object_id)
    return packed_mask


def save_packed_masks_png(
    out_path: Path,
    per_obj_output_mask: Dict[int, np.ndarray],
    height: int,
    width: int,
    output_palette,
) -> None:
    packed_mask = put_per_obj_mask(per_obj_output_mask, height, width)
    save_ann_png(out_path, packed_mask.astype(np.uint8), output_palette)


def list_sorted_numeric(frames_dir: Path, exts: Tuple[str, ...]) -> List[Path]:
    items = [p for p in frames_dir.iterdir() if p.suffix.lower() in exts]

    def _sort_key(path_value: Path):
        stem_int = safe_int_stem(path_value.stem)
        if stem_int is None:
            return (1, path_value.stem)
        return (0, stem_int)

    return sorted(items, key=_sort_key)


def infer_lvos_dataset_split(lvos_root: Path) -> Dict[str, str]:
    root = Path(lvos_root)
    return {
        "dataset_name": root.parent.name or root.name,
        "split_name": root.name,
    }


def load_lvos_meta_stats(meta_json: Optional[str]) -> Dict[str, Any]:
    if not meta_json:
        return {"meta_status": "not_provided", "meta_path": None}
    meta_path = Path(meta_json)
    if not meta_path.exists():
        return {"meta_status": "missing", "meta_path": str(meta_path)}
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        videos = payload.get("videos", payload)
        total_objects = 0
        start_hist = Counter()
        for video_data in videos.values():
            objects = video_data.get("objects", {}) if isinstance(video_data, dict) else {}
            total_objects += len(objects)
            for obj_data in objects.values():
                frame_range = obj_data.get("frame_range", {}) if isinstance(obj_data, dict) else {}
                start_value = frame_range.get("start", None)
                if start_value is not None:
                    start_hist[str(start_value)] += 1
        return {
            "meta_status": "loaded",
            "meta_path": str(meta_path),
            "meta_total_videos": int(len(videos)),
            "meta_total_objects": int(total_objects),
            "meta_object_start_hist_top10": start_hist.most_common(10),
        }
    except Exception as exc:
        return {
            "meta_status": "error",
            "meta_path": str(meta_path),
            "meta_error": repr(exc),
        }


def load_masks_from_dir(
    input_mask_dir: Path,
    video_name: str,
    frame_name: str,
    per_obj_png_file: bool,
    allow_missing: bool = False,
):
    if not per_obj_png_file:
        input_mask_path = input_mask_dir / video_name / f"{frame_name}.png"
        if allow_missing and not input_mask_path.exists():
            return {}, None
        input_mask, input_palette = load_ann_png(input_mask_path)
        per_obj_input_mask = get_per_obj_mask(input_mask)
    else:
        per_obj_input_mask = {}
        input_palette = None
        video_dir = input_mask_dir / video_name
        if not video_dir.exists():
            return {}, None
        for object_name in os.listdir(video_dir):
            object_id = int(object_name)
            input_mask_path = video_dir / object_name / f"{frame_name}.png"
            if allow_missing and not input_mask_path.exists():
                continue
            input_mask, input_palette = load_ann_png(input_mask_path)
            per_obj_input_mask[object_id] = input_mask > 0
    return per_obj_input_mask, input_palette


def make_autocast_context_aligned(args) -> Any:
    if bool(args.force_fp32):
        return nullcontext()
    if str(args.device).startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def set_seed_aligned(seed: int = 1234) -> None:
    """Mirror EffSAM2's deterministic setup for baseline alignment runs."""
    seed = int(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set as {seed}")


def resolve_aligned_run_mode(args) -> str:
    value = str(getattr(args, "aligned_run_mode", "speed-only") or "speed-only")
    value = value.strip().lower()
    if value not in {"speed-only", "full-eval"}:
        raise SystemExit(f"Unsupported aligned_run_mode={value!r}")
    return value


def resolve_aligned_propagate_impl(args, mode_cfg: Dict[str, Any]) -> str:
    value = str(getattr(args, "aligned_propagate_impl", "auto") or "auto")
    value = value.strip().lower()
    if value not in {"auto", "plain", "wj"}:
        raise SystemExit(f"Unsupported aligned_propagate_impl={value!r}")
    if value == "auto":
        return "wj" if bool(mode_cfg.get("use_swr", False)) else "plain"
    return value


def pick_propagate_fn(predictor, propagate_impl: str):
    if propagate_impl == "plain":
        return predictor.propagate_in_video, "plain"
    if propagate_impl == "wj":
        propagate_fn = getattr(predictor, "propagate_in_video_wj", None)
        if propagate_fn is None:
            raise SystemExit(
                "aligned propagate_impl=wj requested, but predictor has no propagate_in_video_wj"
            )
        return propagate_fn, "wj"
    raise SystemExit(f"Unsupported resolved propagate_impl={propagate_impl!r}")


def build_timing_summary_aligned(
    timing_rows: List[Dict[str, Any]],
    total_prop_frames: int,
    total_video_frames: int,
    total_eval_frames: int,
    report_time_sec: float,
) -> Dict[str, Any]:
    def _sum_float(key: str) -> float:
        return float(sum(float(row.get(key, 0.0) or 0.0) for row in timing_rows))

    total_input_scan_time_sec = _sum_float("input_scan_time_sec")
    total_predictor_build_time_sec = _sum_float("predictor_build_time_sec")
    total_init_time_sec = _sum_float("init_time_sec")
    total_prompt_time_sec = _sum_float("prompt_time_sec")
    total_propagate_time_sec = _sum_float("propagate_time_sec")
    total_save_io_time_sec = _sum_float("save_io_time_sec")
    total_inference_time_sec = _sum_float("inference_time_sec")
    total_eval_time_sec = _sum_float("eval_time_sec")
    total_full_pipeline_time_sec = _sum_float("full_pipeline_time_sec")
    total_effsam2_like_pipeline_time_sec = _sum_float("effsam2_like_pipeline_time_sec")
    total_image_encoder_time_sec = _sum_float("image_encoder_time_sec")
    total_memory_attention_time_sec = _sum_float("memory_attention_time_sec")
    total_memory_attention_kernel_time_sec = _sum_float(
        "memory_attention_kernel_time_sec"
    )
    total_memory_attention_path_time_sec = _sum_float(
        "memory_attention_path_time_sec"
    )
    inference_fps = (
        float(total_prop_frames) / total_inference_time_sec
        if total_inference_time_sec > 0.0
        else 0.0
    )
    full_pipeline_fps = (
        float(total_prop_frames) / total_full_pipeline_time_sec
        if total_full_pipeline_time_sec > 0.0
        else 0.0
    )
    return {
        "timing_protocol": "aligned_inference_timing_v1",
        "timing_boundary_primary": "init_state+prompt+propagate+save_mask",
        "timing_boundary_aux": "input_scan+inference+eval+report",
        "full_pipeline_time_sec_source": (
            "per-video outer wall from video_start; includes video prep, "
            "annotation scan, predictor build/model load, inference, and "
            "internal eval in full-eval mode; excludes report writing and cleanup"
        ),
        "effsam2_like_pipeline_time_sec_source": (
            "input_scan_time_sec + inference_time_sec; added for boundary audit "
            "against EffSAM2 LVOS wrapper"
        ),
        "num_videos": len(timing_rows),
        "total_prop_frames": int(total_prop_frames),
        "total_video_frames": int(total_video_frames),
        "total_eval_frames": int(total_eval_frames),
        "total_input_scan_time_sec": total_input_scan_time_sec,
        "total_predictor_build_time_sec": total_predictor_build_time_sec,
        "total_init_time_sec": total_init_time_sec,
        "total_prompt_time_sec": total_prompt_time_sec,
        "total_propagate_time_sec": total_propagate_time_sec,
        "total_save_io_time_sec": total_save_io_time_sec,
        "total_inference_time_sec": total_inference_time_sec,
        "total_eval_time_sec": total_eval_time_sec,
        "report_time_sec": float(report_time_sec),
        "total_full_pipeline_time_sec": total_full_pipeline_time_sec,
        "total_effsam2_like_pipeline_time_sec": total_effsam2_like_pipeline_time_sec,
        "avg_inference_fps": inference_fps,
        "avg_full_pipeline_fps": full_pipeline_fps,
        "total_image_encoder_time_sec": total_image_encoder_time_sec,
        "total_memory_attention_time_sec": total_memory_attention_time_sec,
        "total_memory_attention_kernel_time_sec": total_memory_attention_kernel_time_sec,
        "total_memory_attention_path_time_sec": total_memory_attention_path_time_sec,
    }


def recover_awr_mode_cfg_from_yaml(args, mode_cfg: Dict[str, Any]) -> None:
    keys = {
        "swr_anchor_rescue_enable": bool,
        "swr_anchor_rescue_wb_theta": float,
        "swr_anchor_rescue_max_win": int,
        "swr_anchor_rescue_only_when_risky": bool,
        "tarr_delay": bool,
    }
    try:
        import yaml
    except Exception:
        return
    for cfg_file in list(getattr(args, "config_file", None) or []):
        path = Path(cfg_file)
        if not path.exists():
            continue
        data = yaml.safe_load(path.read_text()) or {}
        if not isinstance(data, dict):
            continue
        for key, caster in keys.items():
            if key not in data:
                continue
            value = data[key]
            if caster is bool:
                if isinstance(value, str):
                    value = value.strip().lower() in {"1", "true", "yes", "y", "on"}
                else:
                    value = bool(value)
            elif caster is int:
                value = int(value or 0)
            elif caster is float:
                value = float(value)
            mode_cfg[key] = value


def assert_lean_sam2_predictor(predictor, mode_cfg, bypass_info):
    """Fail loudly instead of silently evaluating a SAM2 baseline."""
    required_cfg = {
        "TAMP anchor pruning": bool(mode_cfg.get("enable_anchor", False)),
        "TCIM EMA history": bool(mode_cfg.get("enable_ema_history_bank", False)),
        "TCIM insurance memory": bool(mode_cfg.get("enable_insurance", False)),
        "TARR routing": bool(mode_cfg.get("use_swr", False)),
    }
    disabled = [name for name, enabled in required_cfg.items() if not enabled]
    if disabled:
        raise RuntimeError(
            "Lean-SAM2 configuration is incomplete; disabled components: "
            + ", ".join(disabled)
        )

    predictor_name = predictor.__class__.__name__
    encoder_name = getattr(predictor, "image_encoder", object()).__class__.__name__
    if "SWR" not in predictor_name or "SWR" not in encoder_name:
        raise RuntimeError(
            "Lean-SAM2 model target was not instantiated "
            f"(predictor={predictor_name}, image_encoder={encoder_name})."
        )
    if not bypass_info or int(bypass_info.get("loaded_keys", 0)) <= 0:
        raise RuntimeError("TARR bypass checkpoint was not loaded.")

    runtime_checks = {
        "anchor_enabled": True,
        "enable_ema_history_bank": True,
        "enable_insurance_bank": True,
    }
    mismatches = []
    for attr, expected in runtime_checks.items():
        actual = getattr(predictor, attr, None)
        if actual is not expected:
            mismatches.append(f"{attr}={actual!r}")
    if mismatches:
        raise RuntimeError(
            "Lean-SAM2 runtime self-check failed: " + ", ".join(mismatches)
        )
    print(
        "[LEAN-SAM2 CHECK] TAMP=on TCIM=on TARR=on "
        f"bypass_keys={int(bypass_info['loaded_keys'])}"
    )


def build_predictor_official_aligned(
    args,
    mode_cfg: Dict[str, Any],
    *,
    per_obj_png_file=None,
    apply_postprocessing=None,
    require_full_lean=False,
):
    configure_precision_backend(args.device, bool(args.force_fp32))
    sam2 = ensure_local_sam2_import()
    from sam2.build_sam import build_sam2_video_predictor, load_bypass_ckpt_for_swr

    sam2_pkg_dir = Path(sam2.__file__).resolve().parent
    config_name = normalize_config_name(args.config, sam2_pkg_dir)
    print(f"[SAM2] package={sam2.__file__}")
    print(f"[CONFIG] requested={args.config}")
    print(f"[CONFIG] normalized={config_name}")

    if per_obj_png_file is None:
        per_obj_png_file = bool(OFFICIAL_ALIGNMENT["per_obj_png_file"])
    else:
        per_obj_png_file = bool(per_obj_png_file)
    if apply_postprocessing is None:
        apply_postprocessing = bool(OFFICIAL_ALIGNMENT["apply_postprocessing"])
    else:
        apply_postprocessing = bool(apply_postprocessing)
    hydra_overrides_extra = build_model_runtime_hydra_overrides(mode_cfg)
    hydra_overrides_extra += [
        "++model.non_overlap_masks=" + ("false" if per_obj_png_file else "true")
    ]
    print(
        "[ALIGN] official flow overrides: "
        f"apply_postprocessing={apply_postprocessing} "
        f"per_obj_png_file={per_obj_png_file} "
        f"non_overlap_masks={not per_obj_png_file}"
    )

    predictor = build_sam2_video_predictor(
        config_file=config_name,
        ckpt_path=args.checkpoint,
        device=args.device,
        mode="eval",
        hydra_overrides_extra=hydra_overrides_extra,
        apply_postprocessing=apply_postprocessing,
        vos_optimized=False,
        use_swr=bool(mode_cfg["use_swr"]),
        swr_wb_theta=float(mode_cfg["swr_wb_theta"]),
        swr_theta_obj=float(mode_cfg.get("swr_theta_obj", lvos_runner.DEFAULT_SWR_THETA_OBJ)),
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
        swr_window_dump_jsonl=mode_cfg.get("swr_window_dump_jsonl"),
        swr_anchor_rescue_enable=bool(mode_cfg.get("swr_anchor_rescue_enable", False)),
        swr_anchor_rescue_wb_theta=float(mode_cfg.get("swr_anchor_rescue_wb_theta", 0.5)),
        swr_anchor_rescue_max_win=int(mode_cfg.get("swr_anchor_rescue_max_win", 0) or 0),
        swr_anchor_rescue_only_when_risky=bool(
            mode_cfg.get("swr_anchor_rescue_only_when_risky", True)
        ),
        tarr_delay=bool(mode_cfg.get("tarr_delay", False)),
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
    if require_full_lean:
        assert_lean_sam2_predictor(predictor, mode_cfg, bypass_info)
    return predictor, config_name, bypass_info


def collect_video_specs_no_meta(args, vid: str, img_vid: Path, ann_vid: Path):
    frames = list_sorted_numeric(img_vid, exts=(".jpg", ".jpeg"))
    gt_pngs = list_sorted_numeric(ann_vid, exts=(".png",))
    if not frames or not gt_pngs:
        print(f"[WARN] skip {vid}: empty frames or annotations")
        return None
    stem2idx = {path.stem: idx for idx, path in enumerate(frames)}
    gt_stems_all = [path.stem for path in gt_pngs if path.stem in stem2idx]
    if not gt_stems_all:
        print(f"[WARN] skip {vid}: no GT stems match frame stems")
        return None
    return frames, stem2idx, gt_stems_all


def collect_inputs_per_object_from_annotations(
    ann_vid: Path,
    frames: List[Path],
    per_obj_png_file: bool,
    use_all_masks: bool,
    max_objects_per_video: int,
):
    inputs_per_object = defaultdict(dict)
    input_palette = None
    for idx, frame_path in enumerate(frames):
        frame_name = frame_path.stem
        if per_obj_png_file or (ann_vid / f"{frame_name}.png").exists():
            per_obj_input_mask, input_palette = load_masks_from_dir(
                input_mask_dir=ann_vid.parent,
                video_name=ann_vid.name,
                frame_name=frame_name,
                per_obj_png_file=per_obj_png_file,
                allow_missing=True,
            )
            for object_id, object_mask in per_obj_input_mask.items():
                if not np.any(object_mask):
                    continue
                if len(inputs_per_object[object_id]) > 0 and not use_all_masks:
                    continue
                inputs_per_object[int(object_id)][idx] = object_mask.astype(bool)

    object_ids = sorted(inputs_per_object)
    if max_objects_per_video > 0:
        object_ids = object_ids[:max_objects_per_video]
    inputs_per_object = {obj_id: inputs_per_object[obj_id] for obj_id in object_ids}
    return inputs_per_object, input_palette


def collect_eval_stems_per_object(ann_vid: Path, gt_stems_all: List[str], object_ids: List[int]):
    # No meta.json: evaluate on all annotation frames; absent frames naturally become empty GT.
    return {int(obj_id): list(gt_stems_all) for obj_id in object_ids}


def eval_object_from_packed(
    pred_video_dir: Path, gt_dir: Path, obj_id: int, frame_stems: List[str]
) -> Dict[str, Any]:
    j_scores = []
    f_scores = []
    used = 0
    for stem in frame_stems:
        gt_png = gt_dir / f"{stem}.png"
        pred_png = pred_video_dir / f"{stem}.png"
        if (not gt_png.exists()) or (not pred_png.exists()):
            continue

        gt_lab = lvos_runner.load_label_png(gt_png)
        if gt_lab.max() <= 1:
            gt_mask = gt_lab > 0
        else:
            gt_mask = gt_lab == int(obj_id)

        pred_lab, _ = load_ann_png(pred_png)
        if pred_lab.max() <= 1 and int(obj_id) == 1:
            pred_mask = pred_lab > 0
        else:
            pred_mask = pred_lab == int(obj_id)

        j_scores.append(lvos_runner.mask_iou(pred_mask, gt_mask))
        f_scores.append(lvos_runner.boundary_f_measure(pred_mask, gt_mask))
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


def run_lvos_video(
    args,
    predictor,
    propagate_impl: str,
    vid: str,
    img_vid: Path,
    frames: List[Path],
    input_palette,
    inputs_per_object: Dict[int, Dict[int, np.ndarray]],
    obj_eval_stems: Dict[int, List[str]],
    out_root: Path,
):
    object_ids = sorted(inputs_per_object)
    height = None
    width = None
    output_scores_per_object = defaultdict(dict)
    saved_per_obj = {obj_id: 0 for obj_id in object_ids}
    obj_prompt_idx = {obj_id: min(sorted(inputs_per_object[obj_id])) for obj_id in object_ids}
    video_prop_frames = 0
    init_time_sec = 0.0
    prompt_time_sec = 0.0
    propagate_time_sec = 0.0
    save_io_time_sec = 0.0
    state = None
    report_cuda_mem("video.start.before_init", device_text=args.device, video_name=vid)
    reset_cuda_peak_stats(args.device)
    propagate_fn, propagate_impl_used = pick_propagate_fn(predictor, propagate_impl)
    try:
        init_start = time.perf_counter()
        state = predictor.init_state(
            video_path=str(img_vid),
            async_loading_frames=False,
            offload_video_to_cpu=bool(args.offload_video_to_cpu),
            offload_state_to_cpu=bool(args.offload_state_to_cpu),
        )
        init_time_sec += float(time.perf_counter() - init_start)
        state["video_name"] = vid
        frame_name_map = [p.stem for p in frames]
        for target in (predictor, getattr(predictor, "model", None), getattr(predictor, "sam2_model", None)):
            if target is None:
                continue
            try:
                setattr(target, "_retained_dump_current_video", vid)
                setattr(target, "_retained_dump_frame_idx_to_name", frame_name_map)
            except Exception:
                pass
        height = int(state["video_height"])
        width = int(state["video_width"])
        report_cuda_mem("video.start.after_init", device_text=args.device, video_name=vid)

        for object_id in object_ids:
            input_frame_inds = sorted(inputs_per_object[object_id])
            prompt_start = time.perf_counter()
            predictor.reset_state(state)
            for input_frame_idx in input_frame_inds:
                predictor.add_new_mask(
                    inference_state=state,
                    frame_idx=input_frame_idx,
                    obj_id=int(object_id),
                    mask=inputs_per_object[object_id][input_frame_idx].astype(np.uint8),
                )
            prompt_time_sec += float(time.perf_counter() - prompt_start)

            report_cuda_mem(
                "propagate.before",
                device_text=args.device,
                video_name=vid,
                obj_id=int(object_id),
            )
            reset_cuda_peak_stats(args.device)
            prop_start = time.perf_counter()
            for out_frame_idx, _, out_mask_logits in propagate_fn(
                state,
                start_frame_idx=min(input_frame_inds),
                reverse=False,
            ):
                if int(args.mem_report_every) > 0 and (
                    int(out_frame_idx) % int(args.mem_report_every) == 0
                ):
                    report_cuda_mem(
                        "propagate.frame",
                        device_text=args.device,
                        video_name=vid,
                        frame_idx=int(out_frame_idx),
                        obj_id=int(object_id),
                    )
                obj_scores = out_mask_logits.cpu().numpy()
                output_scores_per_object[object_id][out_frame_idx] = obj_scores
                video_prop_frames += 1
            propagate_time_sec += float(time.perf_counter() - prop_start)
            report_cuda_mem(
                "propagate.after",
                device_text=args.device,
                video_name=vid,
                obj_id=int(object_id),
            )

        output_palette = input_palette or DAVIS_PALETTE
        per_obj_png_file = bool(OFFICIAL_ALIGNMENT["per_obj_png_file"])
        score_thresh = float(OFFICIAL_SCORE_THRESH)

        for frame_idx, frame_path in enumerate(frames):
            frame_stem = frame_path.stem
            scores = torch.full(
                size=(len(object_ids), 1, height, width),
                fill_value=-1024.0,
                dtype=torch.float32,
            )
            for i, object_id in enumerate(object_ids):
                if frame_idx in output_scores_per_object[object_id]:
                    scores[i] = torch.from_numpy(output_scores_per_object[object_id][frame_idx])

            if not per_obj_png_file:
                scores = predictor._apply_non_overlapping_constraints(scores)

            per_obj_output_mask: Dict[int, np.ndarray] = {}
            for i, object_id in enumerate(object_ids):
                if frame_stem not in obj_eval_stems[object_id]:
                    continue
                pred_bool = (scores[i] > score_thresh).cpu().numpy().squeeze()
                per_obj_output_mask[int(object_id)] = pred_bool
                saved_per_obj[object_id] += 1
            if per_obj_output_mask:
                out_path = out_root / vid / f"{frame_stem}.png"
                save_io_start = time.perf_counter()
                save_packed_masks_png(
                    out_path=out_path,
                    per_obj_output_mask=per_obj_output_mask,
                    height=height,
                    width=width,
                    output_palette=output_palette,
                )
                save_io_time_sec += float(time.perf_counter() - save_io_start)
            for object_id in object_ids:
                output_scores_per_object[object_id].pop(frame_idx, None)
            if int(args.mem_report_every) > 0 and (
                int(frame_idx) % int(args.mem_report_every) == 0
            ):
                report_cuda_mem(
                    "save.frame",
                    device_text=args.device,
                    video_name=vid,
                    frame_idx=int(frame_idx),
                )

        return (
            saved_per_obj,
            obj_prompt_idx,
            video_prop_frames,
            init_time_sec,
            prompt_time_sec,
            propagate_time_sec,
            save_io_time_sec,
            propagate_impl_used,
        )
    finally:
        output_scores_per_object.clear()
        cleanup_inference_state(
            predictor,
            state,
            device_text=args.device,
            video_name=vid,
            cuda_cleanup=bool(args.cuda_cleanup_per_video),
        )
        report_cuda_mem("video.end.after_cleanup", device_text=args.device, video_name=vid)


def run_lvos_evaluation(args, mode_cfg: Dict[str, Any], run_dir: Path):
    lvos_root = Path(args.lvos_root)
    img_root = lvos_root / "JPEGImages"
    ann_root = lvos_root / "Annotations"
    out_root = run_dir / "predictions"

    ensure_exists(lvos_root, "LVOS root")
    ensure_exists(img_root, "JPEGImages root")
    ensure_exists(ann_root, "Annotations root")
    ensure_exists(Path(args.checkpoint), "checkpoint")
    if args.video_list_file:
        ensure_exists(Path(args.video_list_file), "video_list_file")
    if args.bypass_ckpt:
        ensure_exists(Path(args.bypass_ckpt), "bypass_ckpt")
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA device requested but torch.cuda.is_available() is False")

    maybe_start_python_mem_report(bool(args.python_mem_report))
    sam2 = ensure_local_sam2_import()
    sam2_pkg_dir = Path(sam2.__file__).resolve().parent
    resolved_config_name = normalize_config_name(args.config, sam2_pkg_dir)
    videos = select_videos(args, img_root)

    dataset_info = infer_lvos_dataset_split(lvos_root)
    meta_stats = load_lvos_meta_stats(getattr(args, "meta_json", None))
    skipped_reason_counts = Counter()
    skipped_videos: List[Dict[str, str]] = []
    prompt_idx_counter = Counter()
    video_hw_counter = Counter()
    total_objects_discovered = 0
    total_objects_prompted = 0

    print(
        "[BASELINE DIAG][DATASET] "
        f"dataset={dataset_info['dataset_name']} split={dataset_info['split_name']} "
        f"requested_videos={len(videos)} meta={json.dumps(meta_stats, ensure_ascii=False)}"
    )
    print(
        "[BASELINE DIAG][PROTOCOL] "
        "task=semi-supervised prompt_type=mask "
        "prompt_frame=first_available_gt_mask_per_object "
        f"use_all_masks={OFFICIAL_ALIGNMENT['use_all_masks']} "
        "extra_refine=False re_prompt=False "
        f"predictions_format=packed_multi_object_png result_save_path={out_root}"
    )
    print(
        "[BASELINE DIAG][MODEL] "
        f"config={args.config} resolved_config={resolved_config_name} "
        f"checkpoint={args.checkpoint} device={args.device} force_fp32={bool(args.force_fp32)}"
    )

    total_prop_frames = 0
    total_video_frames = 0
    total_eval_frames = 0
    per_object_rows: List[Dict[str, Any]] = []
    timing_rows: List[Dict[str, Any]] = []
    aligned_run_mode = resolve_aligned_run_mode(args)
    propagate_impl = resolve_aligned_propagate_impl(args, mode_cfg)

    autocast_ctx = make_autocast_context_aligned(args)
    with torch.inference_mode():
        with autocast_ctx:
            for video_index, vid in enumerate(videos, start=1):
                predictor = None
                restore_predictor_memory_probes = None
                try:
                    video_start = time.perf_counter()
                    img_vid = img_root / vid
                    ann_vid = ann_root / vid
                    if not (img_vid.exists() and ann_vid.exists()):
                        reason = "missing_image_or_annotation_directory"
                        skipped_reason_counts[reason] += 1
                        skipped_videos.append({"video": vid, "reason": reason})
                        print(f"[WARN] skip {vid}: missing image or annotation directory")
                        continue

                    video_specs = collect_video_specs_no_meta(args, vid, img_vid, ann_vid)
                    if video_specs is None:
                        reason = "empty_or_mismatched_frames_annotations"
                        skipped_reason_counts[reason] += 1
                        skipped_videos.append({"video": vid, "reason": reason})
                        continue
                    frames, stem2idx, gt_stems_all = video_specs
                    total_video_frames += len(frames)
                    try:
                        with Image.open(frames[0]) as first_frame_image:
                            video_hw_counter[f"{first_frame_image.height}x{first_frame_image.width}"] += 1
                    except Exception:
                        video_hw_counter["unknown"] += 1

                    input_scan_start = time.perf_counter()
                    inputs_per_object, input_palette = collect_inputs_per_object_from_annotations(
                        ann_vid=ann_vid,
                        frames=frames,
                        per_obj_png_file=bool(OFFICIAL_ALIGNMENT["per_obj_png_file"]),
                        use_all_masks=bool(OFFICIAL_ALIGNMENT["use_all_masks"]),
                        max_objects_per_video=int(args.max_objects_per_video),
                    )
                    input_scan_time_sec = float(time.perf_counter() - input_scan_start)

                    if not inputs_per_object:
                        reason = "no_objects_discovered_from_annotation_masks"
                        skipped_reason_counts[reason] += 1
                        skipped_videos.append({"video": vid, "reason": reason})
                        print(f"[WARN] skip {vid}: no objects discovered from annotation masks")
                        continue

                    object_ids = sorted(inputs_per_object)
                    total_objects_discovered += len(object_ids)
                    obj_eval_stems = collect_eval_stems_per_object(
                        ann_vid, gt_stems_all, object_ids
                    )
                    total_eval_frames += sum(len(stems) for stems in obj_eval_stems.values())

                    print(
                        f"[{video_index}/{len(videos)}] {vid}: frames={len(frames)} objs={len(object_ids)} "
                        f"input_source=annotation_scan use_all_masks={OFFICIAL_ALIGNMENT['use_all_masks']}"
                    )

                    predictor_build_start = time.perf_counter()
                    predictor, resolved_config_name, _ = build_predictor_official_aligned(
                        args,
                        mode_cfg,
                        require_full_lean=bool(args.require_full_lean),
                    )
                    predictor_build_time_sec = float(
                        time.perf_counter() - predictor_build_start
                    )
                    restore_predictor_memory_probes = install_predictor_memory_probes(
                        predictor, args
                    )
                    report_cuda_mem(
                        "model.loaded",
                        device_text=args.device,
                        video_name=vid,
                    )
                    reset_predictor_module_timing(predictor)
                    (
                        saved_per_obj,
                        obj_prompt_idx,
                        video_prop_frames,
                        init_time_sec,
                        prompt_time_sec,
                        propagate_time_sec,
                        save_io_time_sec,
                        propagate_impl_used,
                    ) = run_lvos_video(
                        args=args,
                        predictor=predictor,
                        propagate_impl=propagate_impl,
                        vid=vid,
                        img_vid=img_vid,
                        frames=frames,
                        input_palette=input_palette,
                        inputs_per_object=inputs_per_object,
                        obj_eval_stems=obj_eval_stems,
                        out_root=out_root,
                    )
                    total_prop_frames += int(video_prop_frames)
                    total_objects_prompted += len(object_ids)
                    prompt_idx_counter.update(int(v) for v in obj_prompt_idx.values())
                    module_timing = collect_predictor_module_timing(predictor)

                    eval_time_sec = 0.0
                    if aligned_run_mode == "full-eval":
                        eval_start = time.perf_counter()
                        for obj_id, stems in obj_eval_stems.items():
                            row = eval_object_from_packed(
                                out_root / vid, ann_vid, int(obj_id), stems
                            )
                            row["video"] = vid
                            row["prompt_idx"] = int(obj_prompt_idx.get(obj_id, -1))
                            row["saved_masks"] = int(saved_per_obj.get(obj_id, 0))
                            per_object_rows.append(row)
                            print(
                                f"  obj={obj_id:>3d} prompt_idx={row['prompt_idx']:>6d} "
                                f"saved={row['saved_masks']:>4d} J={row['J']:.4f} "
                                f"F={row['F']:.4f} JF={row['JF']:.4f}"
                            )
                        eval_time_sec = float(time.perf_counter() - eval_start)

                    inference_time_sec = (
                        float(init_time_sec)
                        + float(prompt_time_sec)
                        + float(propagate_time_sec)
                        + float(save_io_time_sec)
                    )
                    effsam2_like_pipeline_time_sec = float(input_scan_time_sec) + float(
                        inference_time_sec
                    )
                    video_time_sec = float(time.perf_counter() - video_start)
                    timing_rows.append(
                        {
                            "video": vid,
                            "num_video_frames": int(len(frames)),
                            "num_objects": int(len(object_ids)),
                            "num_eval_frames": int(
                                sum(len(stems) for stems in obj_eval_stems.values())
                            ),
                            "input_scan_time_sec": input_scan_time_sec,
                            "predictor_build_time_sec": predictor_build_time_sec,
                            "init_time_sec": init_time_sec,
                            "prompt_time_sec": prompt_time_sec,
                            "propagate_time_sec": propagate_time_sec,
                            "prop_only_time_sec": propagate_time_sec,
                            "save_io_time_sec": save_io_time_sec,
                            "inference_time_sec": inference_time_sec,
                            "eval_time_sec": eval_time_sec,
                            "report_time_sec": 0.0,
                            "full_pipeline_time_sec": video_time_sec,
                            "effsam2_like_pipeline_time_sec": effsam2_like_pipeline_time_sec,
                            "video_pipeline_time_sec": video_time_sec,
                            "video_prop_frames": int(video_prop_frames),
                            "propagate_impl": propagate_impl_used,
                            **module_timing,
                        }
                    )
                finally:
                    if restore_predictor_memory_probes is not None:
                        restore_predictor_memory_probes()
                    if predictor is not None:
                        del predictor
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.clear_autocast_cache()
                        torch.cuda.empty_cache()

    summary = build_summary(
        rows=per_object_rows,
        timing_rows=timing_rows,
        total_prop_frames=total_prop_frames,
        total_video_frames=total_video_frames,
        total_eval_frames=total_eval_frames,
        mode=args.mode,
        resolved_config_name=resolved_config_name,
    )
    summary["official_alignment"] = dict(OFFICIAL_ALIGNMENT)
    summary["evaluation_enabled"] = aligned_run_mode == "full-eval"
    summary["aligned_run_mode"] = aligned_run_mode
    summary["aligned_propagate_impl"] = propagate_impl
    summary["predictions_format"] = "packed_multi_object_png"
    summary["usage_anchor_fusion_mode"] = mode_cfg.get(
        "usage_anchor_fusion_mode", None
    )
    diagnostic_payload = {
        "dataset_name": dataset_info["dataset_name"],
        "split_name": dataset_info["split_name"],
        "lvos_root": str(lvos_root),
        "meta_stats": meta_stats,
        "requested_videos": int(len(videos)),
        "evaluated_videos": int(len(timing_rows)),
        "skipped_videos": int(sum(skipped_reason_counts.values())),
        "skipped_reason_counts": dict(skipped_reason_counts),
        "skipped_video_examples": skipped_videos[:20],
        "total_objects_discovered": int(total_objects_discovered),
        "evaluated_objects": int(total_objects_prompted),
        "skipped_objects": int(max(0, total_objects_discovered - total_objects_prompted)),
        "prompt_type": "mask",
        "prompt_frame_policy": "first_available_gt_mask_per_object",
        "prompt_frame_index_hist": dict(sorted(prompt_idx_counter.items())),
        "extra_refine": False,
        "re_prompt": False,
        "additional_condition_frames": bool(OFFICIAL_ALIGNMENT["use_all_masks"]),
        "model_name": Path(str(args.config)).stem,
        "checkpoint_path": str(args.checkpoint),
        "config_path": str(args.config),
        "resolved_config": str(resolved_config_name),
        "input_resolution_hist": dict(video_hw_counter),
        "result_save_path": str(out_root),
        "metrics_internal_JF": summary.get("mean_JF", None),
        "metrics_internal_J": summary.get("mean_J", None),
        "metrics_internal_F": summary.get("mean_F", None),
        "metrics_official_Js": None,
        "metrics_official_Fs": None,
        "metrics_official_Ju": None,
        "metrics_official_Fu": None,
        "official_metric_note": "Run tools/evaluation_method.py on predictions for official seen/unseen metrics.",
    }
    summary["baseline_protocol_diagnostics"] = diagnostic_payload
    print("[BASELINE DIAG][SUMMARY]")
    print(json.dumps(diagnostic_payload, ensure_ascii=False, indent=2))
    return per_object_rows, timing_rows, summary


def main():
    args = parse_args()
    if getattr(args, "aligned_seed_enabled", None) is None:
        args.aligned_seed_enabled = True
    if bool(args.aligned_seed_enabled):
        set_seed_aligned(int(getattr(args, "aligned_seed", OFFICIAL_ALIGNMENT["seed"])))
    else:
        print("[SEED] aligned seed disabled")
    mode_cfg = resolve_mode_config(args)
    recover_awr_mode_cfg_from_yaml(args, mode_cfg)
    mode_cfg["mode"] = args.mode

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = make_run_dir(out_root, args.mode)
    if mode_cfg.get("anchor_debug_enabled", False) and not mode_cfg.get(
        "anchor_debug_dump_jsonl", None
    ):
        mode_cfg["anchor_debug_dump_jsonl"] = str(run_dir / "anchor_debug.jsonl")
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
        print(f"[ARGS] {json.dumps(effective_args, ensure_ascii=False, indent=2)}")
        print(f"[MODE CFG] {json.dumps(mode_cfg, ensure_ascii=False, indent=2)}")
        print(f"[ALIGNMENT] {json.dumps(OFFICIAL_ALIGNMENT, ensure_ascii=False, indent=2)}")
        print(
            "[DIVERSITY DEBUG] "
            f"enabled={mode_cfg.get('diversity_debug_enabled', False)} "
            f"log_every={mode_cfg.get('diversity_debug_log_every', 0)} "
            f"dump_jsonl={mode_cfg.get('diversity_debug_dump_jsonl', None)}"
        )

        rows, timing_rows, summary = run_lvos_evaluation(args, mode_cfg, run_dir)
        summary["config_files"] = list(args.config_file or [])
        summary["force_fp32"] = bool(args.force_fp32)
        summary["precision_policy"] = get_precision_backend_state(
            args.device, bool(args.force_fp32)
        )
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
        summary["diversity_debug_enabled"] = bool(
            mode_cfg.get("diversity_debug_enabled", False)
        )
        summary["diversity_debug_log_every"] = int(
            mode_cfg.get("diversity_debug_log_every", 0)
        )
        summary["diversity_debug_dump_jsonl"] = mode_cfg.get(
            "diversity_debug_dump_jsonl", None
        )

        per_object_fields = list(rows[0].keys()) if rows else [
            "video",
            "obj_id",
            "n_frames",
            "J",
            "F",
            "JF",
            "prompt_idx",
            "saved_masks",
        ]
        timing_fields = [
            "video",
            "num_video_frames",
            "num_objects",
            "num_eval_frames",
            "input_scan_time_sec",
            "predictor_build_time_sec",
            "init_time_sec",
            "prompt_time_sec",
            "propagate_time_sec",
            "prop_only_time_sec",
            "save_io_time_sec",
            "inference_time_sec",
            "eval_time_sec",
            "report_time_sec",
            "full_pipeline_time_sec",
            "effsam2_like_pipeline_time_sec",
            "video_pipeline_time_sec",
            "video_prop_frames",
            "image_encoder_time_sec",
            "memory_attention_time_sec",
            "memory_attention_kernel_time_sec",
            "memory_attention_path_time_sec",
            "propagate_impl",
        ]
        if timing_rows:
            extra_timing_fields = [
                key for key in timing_rows[0].keys() if key not in timing_fields
            ]
            timing_fields.extend(extra_timing_fields)
        normalized_timing_rows = []
        for row in timing_rows:
            normalized_row = {}
            for key in timing_fields:
                if key == "video":
                    normalized_row[key] = row.get(key, "")
                elif key == "propagate_impl":
                    normalized_row[key] = str(row.get(key, ""))
                elif key.startswith("num_") or key == "video_prop_frames":
                    normalized_row[key] = int(row.get(key, 0) or 0)
                else:
                    normalized_row[key] = float(row.get(key, 0.0) or 0.0)
            normalized_timing_rows.append(normalized_row)
        report_start = time.perf_counter()
        if rows:
            write_csv(run_dir / "per_object_metrics.csv", per_object_fields, rows)
        write_csv(run_dir / "timing.csv", timing_fields, normalized_timing_rows)
        write_csv(
            run_dir / "per_video_timing.csv",
            timing_fields,
            normalized_timing_rows,
        )
        report_time_sec = float(time.perf_counter() - report_start)
        timing_summary = build_timing_summary_aligned(
            timing_rows=timing_rows,
            total_prop_frames=int(summary.get("total_prop_frames", 0)),
            total_video_frames=int(summary.get("total_video_frames", 0)),
            total_eval_frames=int(summary.get("total_eval_frames", 0)),
            report_time_sec=report_time_sec,
        )
        summary["timing_protocol"] = timing_summary["timing_protocol"]
        summary["timing_boundary_primary"] = timing_summary["timing_boundary_primary"]
        summary["timing_boundary_aux"] = timing_summary["timing_boundary_aux"]
        summary["total_input_scan_time_sec"] = timing_summary["total_input_scan_time_sec"]
        summary["total_predictor_build_time_sec"] = timing_summary[
            "total_predictor_build_time_sec"
        ]
        summary["total_prompt_time_sec"] = timing_summary["total_prompt_time_sec"]
        summary["total_propagate_time_sec"] = timing_summary["total_propagate_time_sec"]
        summary["total_inference_time_sec"] = timing_summary["total_inference_time_sec"]
        summary["report_time_sec"] = timing_summary["report_time_sec"]
        summary["total_full_pipeline_time_sec"] = timing_summary[
            "total_full_pipeline_time_sec"
        ]
        summary["total_effsam2_like_pipeline_time_sec"] = timing_summary[
            "total_effsam2_like_pipeline_time_sec"
        ]
        summary["avg_inference_fps"] = timing_summary["avg_inference_fps"]
        summary["avg_full_pipeline_fps"] = timing_summary["avg_full_pipeline_fps"]
        write_json(run_dir / "summary.json", summary)
        write_json(run_dir / "timing_summary.json", timing_summary)

        total_elapsed = float(time.perf_counter() - overall_start)
        print("\n[SUMMARY]")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"[DONE] total_elapsed_sec={total_elapsed:.3f}")
    finally:
        restore_run_logging(log_fp, orig_stdout, orig_stderr)


if __name__ == "__main__":
    main()
