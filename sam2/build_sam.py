# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
from typing import Dict, Optional, Sequence

import torch
from hydra import compose, initialize_config_dir, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import MissingConfigException
from hydra.utils import instantiate
from omegaconf import OmegaConf

import sam2

# Check if the user is running Python from the parent directory of the sam2 repo
# (i.e. the directory where this repo is cloned into) -- this is not supported since
# it could shadow the sam2 package and cause issues.
if os.path.isdir(os.path.join(sam2.__path__[0], "sam2")):
    raise RuntimeError(
        "You're likely running Python from the parent directory of the sam2 repository "
        "(i.e. the directory where https://github.com/facebookresearch/sam2 is cloned into). "
        "This is not supported since the `sam2` Python package could be shadowed by the "
        "repository name (the repository is also named `sam2` and contains the Python package "
        "in `sam2/sam2`). Please run Python from another directory (e.g. from the repo dir "
        "rather than its parent dir, or from your home directory) after installing SAM 2."
    )


HF_MODEL_ID_TO_FILENAMES = {
    "facebook/sam2-hiera-tiny": (
        "configs/sam2/sam2_hiera_t.yaml",
        "sam2_hiera_tiny.pt",
    ),
    "facebook/sam2-hiera-small": (
        "configs/sam2/sam2_hiera_s.yaml",
        "sam2_hiera_small.pt",
    ),
    "facebook/sam2-hiera-base-plus": (
        "configs/sam2/sam2_hiera_b+.yaml",
        "sam2_hiera_base_plus.pt",
    ),
    "facebook/sam2-hiera-large": (
        "configs/sam2/sam2_hiera_l.yaml",
        "sam2_hiera_large.pt",
    ),
    "facebook/sam2.1-hiera-tiny": (
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        "sam2.1_hiera_tiny.pt",
    ),
    "facebook/sam2.1-hiera-small": (
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        "sam2.1_hiera_small.pt",
    ),
    "facebook/sam2.1-hiera-base-plus": (
        "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "sam2.1_hiera_base_plus.pt",
    ),
    "facebook/sam2.1-hiera-large": (
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        "sam2.1_hiera_large.pt",
    ),
}

_HYDRA_WARNED_MODULE_FAIL = False
_HYDRA_WARNED_ASSERT_FAIL = False


def _bool_str(v: bool) -> str:
    return "true" if bool(v) else "false"


def _ensure_hydra_initialized():
    if GlobalHydra.instance().is_initialized():
        return
    try:
        initialize_config_module(config_module="sam2", version_base="1.2")
        return
    except Exception:
        pass

    config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "configs"))
    initialize_config_dir(config_dir=config_dir, version_base="1.2")


def _compose_cfg(config_file: str, overrides):
    global _HYDRA_WARNED_MODULE_FAIL, _HYDRA_WARNED_ASSERT_FAIL
    cfg_name = str(config_file).replace("\\", "/")
    try:
        return compose(config_name=cfg_name, overrides=overrides)
    except MissingConfigException as ex:
        # Typical case on some environments:
        # "Primary config module 'sam2' not found."
        if not _HYDRA_WARNED_MODULE_FAIL:
            logging.warning("Hydra module compose failed: %s; retry with config_dir.", ex)
            _HYDRA_WARNED_MODULE_FAIL = True
    except AssertionError as ex:
        # "GlobalHydra is not initialized" etc.
        if not _HYDRA_WARNED_ASSERT_FAIL:
            logging.warning("Hydra compose assert failed: %s; retry with config_dir.", ex)
            _HYDRA_WARNED_ASSERT_FAIL = True

    gh = GlobalHydra.instance()
    if gh.is_initialized():
        gh.clear()
    config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "configs"))
    initialize_config_dir(config_dir=config_dir, version_base="1.2")

    names_to_try = []
    cfg_name = cfg_name[8:] if cfg_name.startswith("configs/") else cfg_name
    names_to_try.append(cfg_name)
    if cfg_name.endswith(".yaml"):
        names_to_try.append(cfg_name[:-5])
    else:
        names_to_try.append(cfg_name + ".yaml")

    last_err = None
    for name in names_to_try:
        try:
            return compose(config_name=name, overrides=overrides)
        except Exception as ex:
            last_err = ex
            continue
    if last_err is not None:
        raise last_err
    raise RuntimeError("Hydra compose failed with unknown error.")


def _safe_torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # for older torch versions without weights_only
        return torch.load(path, map_location="cpu")


def _state_dict_from_checkpoint(ckpt_obj) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict):
        if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
            return ckpt_obj["model"]
        if "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
            return ckpt_obj["state_dict"]
        if all(isinstance(k, str) for k in ckpt_obj.keys()):
            return ckpt_obj
    raise RuntimeError("Unsupported checkpoint format; expected dict-like state_dict.")


def _is_swr_model(model) -> bool:
    name = model.__class__.__name__
    if name == "SAM2VideoPredictorWithSWR":
        return True
    return hasattr(model, "swr_selector")


def _load_checkpoint(model, ckpt_path: Optional[str], allow_bypass_missing: bool = False):
    if ckpt_path is None:
        return

    ckpt_obj = _safe_torch_load(ckpt_path)
    sd = _state_dict_from_checkpoint(ckpt_obj)
    strict = not allow_bypass_missing
    missing_keys, unexpected_keys = model.load_state_dict(sd, strict=strict)

    if allow_bypass_missing:
        def _is_allowed_missing(k: str) -> bool:
            return ("bypass_branch" in k) or ("_swr_stage2_single_bypass" in k)

        non_bypass_missing = [k for k in missing_keys if not _is_allowed_missing(k)]
        if non_bypass_missing:
            logging.error("Missing non-bypass keys: %s", non_bypass_missing[:30])
            raise RuntimeError("Main SAM2 checkpoint is missing non-bypass parameters.")
        if unexpected_keys:
            logging.error("Unexpected keys: %s", unexpected_keys[:30])
            raise RuntimeError("Unexpected keys found in main SAM2 checkpoint.")
        bypass_missing = sum(
            ("bypass_branch" in k) or ("_swr_stage2_single_bypass" in k)
            for k in missing_keys
        )
        logging.info(
            "Loaded checkpoint with SWR bypass missing allowed: bypass_missing=%d",
            bypass_missing,
        )
        return

    if missing_keys:
        logging.error("Missing keys: %s", missing_keys[:30])
        raise RuntimeError("Missing keys found in checkpoint.")
    if unexpected_keys:
        logging.error("Unexpected keys: %s", unexpected_keys[:30])
        raise RuntimeError("Unexpected keys found in checkpoint.")
    logging.info("Loaded checkpoint successfully.")


def _remap_bypass_key(
    key: str,
    anchor: str = "trunk.blocks.",
    target_prefix: str = "image_encoder.trunk.blocks.",
) -> Optional[str]:
    if "bypass_branch" not in key:
        return None
    if key.startswith(target_prefix):
        return key
    if key.startswith("trunk.blocks."):
        return "image_encoder." + key
    anchor_idx = key.find(anchor)
    if anchor_idx >= 0:
        suffix = key[anchor_idx + len(anchor) :]
        return f"{target_prefix}{suffix}"
    return key


def _remap_block_index_in_bypass_key(
    key: str, src_block_idx: int, dst_block_idx: int
) -> str:
    token_src = f".blocks.{int(src_block_idx)}.bypass_branch."
    token_dst = f".blocks.{int(dst_block_idx)}.bypass_branch."
    if token_src in key:
        return key.replace(token_src, token_dst, 1)
    return key


def load_bypass_ckpt_for_swr(
    model,
    bypass_ckpt_path: Optional[str],
    key_anchor: str = "trunk.blocks.",
    strict: bool = True,
) -> Dict[str, int]:
    """
    Load only bypass_branch.* parameters with optional key remap:
    "trunk.blocks." -> "image_encoder.trunk.blocks."
    """
    info = {
        "raw_keys": 0,
        "bypass_keys": 0,
        "remapped_keys": 0,
        "loaded_keys": 0,
        "skipped_keys": 0,
        "loaded_layers": 0,
        "loaded_stage2_single": 0,
        "partial_adapter_layers": 0,
        "initialized_extra_keys": 0,
    }
    if bypass_ckpt_path is None:
        return info

    ckpt_obj = _safe_torch_load(bypass_ckpt_path)
    sd = _state_dict_from_checkpoint(ckpt_obj)
    # DDP checkpoints often have "module." prefix.
    sd = {
        (k[7:] if isinstance(k, str) and k.startswith("module.") else k): v
        for k, v in sd.items()
    }
    info["raw_keys"] = len(sd)

    # Case A: bare adapter state_dict (only adapter submodule keys),
    # e.g. {"down_project.weight", ..., "norm.bias"}.
    bare_adapter_keys = {
        "down_project.weight",
        "down_project.bias",
        "up_project.weight",
        "up_project.bias",
        "norm.weight",
        "norm.bias",
    }
    if len(sd) > 0 and all((k in bare_adapter_keys) for k in sd.keys()):
        enc = getattr(model, "image_encoder", None)
        trunk = getattr(enc, "trunk", None)
        blocks = getattr(enc, "swr_block_indices", None)
        if not blocks:
            eff = getattr(enc, "swr_effective_final_layer", None)
            if eff is not None:
                blocks = [int(eff)]
            else:
                fg = getattr(enc, "swr_final_global_layer", None)
                blocks = [int(fg)] if fg is not None else []

        if trunk is None or not hasattr(trunk, "blocks") or not blocks:
            msg = "Bypass checkpoint is bare adapter weights, but no target bypass layer found."
            if strict:
                raise RuntimeError(msg)
            logging.warning(msg)
            return info

        loaded_layers = 0
        loaded_stage2_single = 0

        mismatch_msgs = []
        for idx in blocks:
            if idx < 0 or idx >= len(trunk.blocks):
                mismatch_msgs.append(f"target block idx {idx} out of range")
                continue
            blk = trunk.blocks[idx]
            if not hasattr(blk, "bypass_branch"):
                mismatch_msgs.append(f"block {idx} has no bypass_branch")
                continue
            bb_sd = blk.bypass_branch.state_dict()
            missing_in_block = [k for k in bare_adapter_keys if k not in bb_sd]
            if missing_in_block:
                mismatch_msgs.append(
                    f"block {idx} missing adapter keys: {missing_in_block}"
                )
                continue
            shape_bad = []
            for k, v in sd.items():
                if tuple(bb_sd[k].shape) != tuple(v.shape):
                    shape_bad.append(f"{k}: ckpt{tuple(v.shape)} != model{tuple(bb_sd[k].shape)}")
            if shape_bad:
                mismatch_msgs.append(f"block {idx} shape mismatch -> " + "; ".join(shape_bad))
                continue

            extra_model_keys = [k for k in bb_sd.keys() if k not in sd]
            if extra_model_keys:
                missing, unexpected = blk.bypass_branch.load_state_dict(sd, strict=False)
                if unexpected:
                    mismatch_msgs.append(f"block {idx} unexpected adapter keys: {unexpected}")
                    continue
                info["partial_adapter_layers"] += 1
                info["initialized_extra_keys"] += len(missing)
            else:
                blk.bypass_branch.load_state_dict(sd, strict=True)
            loaded_layers += 1

        info["bypass_keys"] = len(sd)
        info["remapped_keys"] = 0
        info["loaded_layers"] = loaded_layers
        info["loaded_stage2_single"] = loaded_stage2_single
        info["loaded_keys"] = loaded_layers * len(sd) + loaded_stage2_single * len(sd)
        if loaded_layers == 0 and loaded_stage2_single == 0:
            detail = " | ".join(mismatch_msgs[:5]) if mismatch_msgs else "no matching bypass layer"
            msg = f"Bare adapter checkpoint did not match any bypass layer. {detail}"
            if strict:
                raise RuntimeError(msg)
            logging.warning(msg)
        elif strict and loaded_layers != len(blocks):
            detail = " | ".join(mismatch_msgs[:5]) if mismatch_msgs else "partial match"
            raise RuntimeError(
                f"Bare adapter checkpoint loaded partially ({loaded_layers}/{len(blocks)} layers). {detail}"
            )
        logging.info(
            "Loaded bare adapter bypass ckpt into %d/%d layer(s), stage2_single=%d: keys_per_layer=%d",
            loaded_layers,
            len(blocks),
            loaded_stage2_single,
            len(sd),
        )
        return info

    remapped = {}
    for k, v in sd.items():
        if "bypass_branch" not in k:
            continue
        info["bypass_keys"] += 1
        nk = _remap_bypass_key(k, anchor=key_anchor)
        if nk is None:
            continue
        remapped[nk] = v
    info["remapped_keys"] = len(remapped)

    if not remapped:
        msg = f"No bypass_branch keys found in bypass checkpoint: {bypass_ckpt_path}"
        if strict:
            raise RuntimeError(msg)
        logging.warning(msg)
        return info

    model_sd = model.state_dict()
    loadable = {}
    for k, v in remapped.items():
        if k not in model_sd:
            info["skipped_keys"] += 1
            continue
        if tuple(model_sd[k].shape) != tuple(v.shape):
            info["skipped_keys"] += 1
            continue
        loadable[k] = v

    # If nothing loadable, try automatic fallback remap:
    # final_global_layer -> effective_final_layer (e.g., 20 -> 19 on base+).
    if not loadable:
        enc = getattr(model, "image_encoder", None)
        src_block = getattr(enc, "swr_final_global_layer", None)
        dst_block = getattr(enc, "swr_effective_final_layer", None)
        if (
            src_block is not None
            and dst_block is not None
            and int(src_block) != int(dst_block)
        ):
            remapped_block = {}
            for k, v in remapped.items():
                k2 = _remap_block_index_in_bypass_key(
                    k, src_block_idx=int(src_block), dst_block_idx=int(dst_block)
                )
                remapped_block[k2] = v

            for k, v in remapped_block.items():
                if k not in model_sd:
                    continue
                if tuple(model_sd[k].shape) != tuple(v.shape):
                    continue
                loadable[k] = v

            if loadable:
                logging.info(
                    "Applied bypass block remap: %s -> %s",
                    int(src_block),
                    int(dst_block),
                )

    if not loadable:
        msg = f"No compatible bypass keys after remap from {bypass_ckpt_path}"
        if strict:
            raise RuntimeError(msg)
        logging.warning(msg)
        return info

    _, unexpected = model.load_state_dict(loadable, strict=False)
    unexpected_bypass = [k for k in unexpected if "bypass_branch" in k]
    if unexpected_bypass:
        logging.error("Unexpected bypass keys: %s", unexpected_bypass[:30])
        raise RuntimeError("Unexpected bypass keys while loading bypass checkpoint.")

    info["loaded_keys"] = len(loadable)
    logging.info(
        "Loaded bypass checkpoint (%s): loaded=%d, skipped=%d",
        bypass_ckpt_path,
        info["loaded_keys"],
        info["skipped_keys"],
    )
    return info


def build_sam2(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    hydra_overrides_extra=[],
    apply_postprocessing=True,
    **kwargs,
):
    _ensure_hydra_initialized()
    if apply_postprocessing:
        hydra_overrides_extra = hydra_overrides_extra.copy()
        hydra_overrides_extra += [
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
        ]

    cfg = _compose_cfg(config_file=config_file, overrides=hydra_overrides_extra)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)
    _load_checkpoint(model, ckpt_path, allow_bypass_missing=False)
    model = model.to(device)
    if mode == "eval":
        model.eval()
    return model


def build_sam2_video_predictor(
    config_file,
    ckpt_path=None,
    device="cuda",
    mode="eval",
    hydra_overrides_extra=[],
    apply_postprocessing=True,
    vos_optimized=False,
    use_swr=False,
    bypass_ckpt_path: Optional[str] = None,
    bypass_ckpt_anchor: str = "trunk.blocks.",
    swr_wb_theta: float = 0.6,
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
    swr_window_dump_jsonl: Optional[str] = None,
    swr_anchor_rescue_enable: bool = False,
    swr_anchor_rescue_wb_theta: float = 0.5,
    swr_anchor_rescue_max_win: int = 0,
    swr_anchor_rescue_only_when_risky: bool = True,
    tarr_delay: bool = False,
    swr_stage_idx: int = 2,
    swr_bottleneck_ratio: float = 0.5,
    swr_final_global_layer: Optional[int] = None,
    swr_bypass_layers: Optional[Sequence[int]] = None,
    swr_replace_stage2_with_single_bypass: bool = False,
    swr_bypass_adapter_type: str = "bottleneck",
    swr_route_segments: Optional[str] = None,
    **kwargs,
):
    _ensure_hydra_initialized()
    hydra_overrides = [
        "++model._target_=sam2.sam2_video_predictor.SAM2VideoPredictor",
    ]
    if vos_optimized:
        hydra_overrides = [
            "++model._target_=sam2.sam2_video_predictor.SAM2VideoPredictorVOS",
            "++model.compile_image_encoder=True",
        ]

    if apply_postprocessing:
        hydra_overrides_extra = hydra_overrides_extra.copy()
        hydra_overrides_extra += [
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
            "++model.binarize_mask_from_pts_for_mem_enc=true",
            "++model.fill_hole_area=8",
        ]

    if use_swr:
        hydra_overrides += [
            "++model._target_=sam2.sam2_video_predictor_swr_wrapper.SAM2VideoPredictorWithSWR",
            "++model.image_encoder._target_=sam2.modeling.image_encoder_swr.ImageEncoderSWR",
            f"++model.swr_wb_theta={float(swr_wb_theta)}",
            f"++model.swr_theta_occ={float(swr_theta_occ)}",
            f"++model.swr_theta_obj={float(swr_theta_obj)}",
            f"++model.swr_dilation={int(swr_dilation)}",
            f"++model.swr_dilate_mask={_bool_str(swr_dilate_mask)}",
            f"++model.swr_dilate_kernel_size={int(swr_dilate_kernel_size)}",
            f"++model.swr_use_saliency={_bool_str(swr_use_saliency)}",
            f"++model.swr_saliency_every={int(swr_saliency_every)}",
            "++model.swr_full_fallback_enable="
            + _bool_str(swr_full_fallback_enable),
            f"++model.swr_full_fallback_every={int(swr_full_fallback_every)}",
            "++model.swr_full_fallback_on_low_conf="
            + _bool_str(swr_full_fallback_on_low_conf),
            "++model.swr_full_fallback_area_change_thr="
            + str(float(swr_full_fallback_area_change_thr)),
            "++model.swr_full_fallback_exact_encoder="
            + _bool_str(swr_full_fallback_exact_encoder),
            f"++model.tarr_delay={_bool_str(tarr_delay)}",
            f"++model.swr_log_every={int(swr_log_every)}",
            f"++model.swr_debug={_bool_str(swr_debug)}",
            f"++model.image_encoder.swr_stage_idx={int(swr_stage_idx)}",
            f"++model.image_encoder.swr_bottleneck_ratio={float(swr_bottleneck_ratio)}",
            f"++model.image_encoder.swr_debug={_bool_str(swr_debug)}",
            f"++model.image_encoder.swr_bypass_adapter_type={str(swr_bypass_adapter_type)}",
            "++model.image_encoder.swr_replace_stage2_with_single_bypass="
            + _bool_str(swr_replace_stage2_with_single_bypass),
        ]
        if swr_final_global_layer is not None:
            hydra_overrides.append(
                f"++model.image_encoder.swr_final_global_layer={int(swr_final_global_layer)}"
            )
        if swr_bypass_layers is not None:
            layer_text = "[" + ",".join(str(int(x)) for x in swr_bypass_layers) + "]"
            hydra_overrides.append(f"++model.image_encoder.swr_bypass_layers={layer_text}")
        if swr_route_segments not in (None, ""):
            hydra_overrides.append(
                f"++model.image_encoder.swr_route_segments='{str(swr_route_segments)}'"
            )
        if swr_window_dump_jsonl:
            hydra_overrides.append(
                f"++model.swr_window_dump_jsonl={str(swr_window_dump_jsonl)}"
            )
        # TARR anchor 窗口补充参数
        if swr_anchor_rescue_enable:
            hydra_overrides += [
                "++model.swr_anchor_rescue_enable=true",
                f"++model.swr_anchor_rescue_wb_theta={float(swr_anchor_rescue_wb_theta)}",
                f"++model.swr_anchor_rescue_max_win={int(swr_anchor_rescue_max_win)}",
                "++model.swr_anchor_rescue_only_when_risky="
                + _bool_str(swr_anchor_rescue_only_when_risky),
            ]

    hydra_overrides.extend(hydra_overrides_extra)

    cfg = _compose_cfg(config_file=config_file, overrides=hydra_overrides)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)

    allow_bypass_missing = bool(use_swr and _is_swr_model(model))
    _load_checkpoint(model, ckpt_path, allow_bypass_missing=allow_bypass_missing)

    if use_swr and bypass_ckpt_path:
        load_bypass_ckpt_for_swr(
            model,
            bypass_ckpt_path=bypass_ckpt_path,
            key_anchor=bypass_ckpt_anchor,
        )

    model = model.to(device)
    if mode == "eval":
        model.eval()
    return model


def _hf_download(model_id):
    from huggingface_hub import hf_hub_download

    config_name, checkpoint_name = HF_MODEL_ID_TO_FILENAMES[model_id]
    ckpt_path = hf_hub_download(repo_id=model_id, filename=checkpoint_name)
    return config_name, ckpt_path


def build_sam2_hf(model_id, **kwargs):
    config_name, ckpt_path = _hf_download(model_id)
    return build_sam2(config_file=config_name, ckpt_path=ckpt_path, **kwargs)


def build_sam2_video_predictor_hf(model_id, **kwargs):
    config_name, ckpt_path = _hf_download(model_id)
    return build_sam2_video_predictor(
        config_file=config_name, ckpt_path=ckpt_path, **kwargs
    )
