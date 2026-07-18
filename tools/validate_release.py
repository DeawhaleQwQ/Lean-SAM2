#!/usr/bin/env python3
import ast
import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "lean_sam2"
PUBLIC_INFERENCE_ENTRYPOINT = ROOT / "tools" / "vos_inference_main.py"
PUBLIC_LVOS_RUNNER = ROOT / "tools" / "lvos_inference.py"
INTERNAL_LVOS_RUNNER = ROOT / "tools" / "lvos" / "runner.py"
PUBLIC_LVOS_EVALUATOR = ROOT / "tools" / "evaluation_method.py"
LVOS_EVALUATOR_MODULES = tuple(
    ROOT / "tools" / "lvos" / filename
    for filename in (
        "lvos_seperate.py",
        "metrics.py",
        "results.py",
        "utils.py",
    )
)
LVOS_SPLIT_FILES = (
    ROOT / "unseen_videos.txt",
    ROOT / "unsupervised_videos.txt",
)
SETUP_PATH = ROOT / "setup.py"

EXPECTED_COMMON = {
    "mem_keep_ratio": 0.25,
    "enable_anchor": True,
    "anchor_ratio": 0.05,
    "anchor_selection_strategy": "diverse",
    "anchor_min_tokens": 8,
    "anchor_max_tokens": 64,
    "anchor_lambda": 2.0,
    "enable_insurance": True,
    "insurance_occl_thr": 0.7,
    "insurance_max_frames": 3,
    "enable_cross_frame_merge": False,
    "cfm_runtime_profile": "original",
    "enable_ema_history_bank": True,
    "ema_history_bank_mode": "fuse_into_latest_old_tail",
    "ema_history_fuse_rho_latest": 0.55,
    "ema_history_score_thr": 0.0,
    "ema_history_score_temp": 0.2,
    "ema_history_score_gate": "smooth_zero_sigmoid",
    "ema_history_score_beta": 1.0,
    "ema_history_area_gate": False,
    "ema_history_resident_prune": True,
    "use_swr": True,
    "swr_theta_obj": 5.0,
    "swr_dilate_mask": True,
    "swr_dilate_kernel_size": 5,
    "swr_full_fallback_enable": True,
    "swr_full_fallback_on_low_conf": True,
    "swr_full_fallback_area_change_thr": 0.5,
    "swr_anchor_rescue_enable": True,
    "swr_anchor_rescue_wb_theta": 0.5,
    "swr_anchor_rescue_only_when_risky": False,
}

FORBIDDEN_CONFIG_KEYS = {"ema_history_decay"}
ALLOWED_SHELL_SCRIPTS = {Path("checkpoints/download_ckpts.sh")}
MACHINE_PREFIXES = (
    "/data/xmu/",
    "/data/ooo/",
    "/home/deawhale/",
    "/home/zys/",
)
IGNORED_RELEASE_FILES = {
    Path("sam2/modeling/image_encoder_swr_legacy.py"),
    Path("tools/unified_lvos_speed_benchmark.py"),
    Path("tools/validate_release.py"),
}


def load_config(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_setup_constants():
    tree = ast.parse(SETUP_PATH.read_text(encoding="utf-8"), filename=str(SETUP_PATH))
    values = {}
    wanted = {
        "NAME",
        "VERSION",
        "DESCRIPTION",
        "URL",
        "AUTHOR",
        "AUTHOR_EMAIL",
        "REQUIRED_PACKAGES",
        "EXTRA_PACKAGES",
    }
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            values[target.id] = ast.literal_eval(node.value)
    missing = sorted(wanted - values.keys())
    if missing:
        raise SystemExit(f"setup.py metadata is missing: {missing}")
    return values


def requirement_names(requirements):
    return {
        re.split(r"[<>=!~\[]", requirement, maxsplit=1)[0].strip().lower()
        for requirement in requirements
    }


def main():
    required_release_files = (
        PUBLIC_INFERENCE_ENTRYPOINT,
        PUBLIC_LVOS_RUNNER,
        INTERNAL_LVOS_RUNNER,
        PUBLIC_LVOS_EVALUATOR,
        *LVOS_EVALUATOR_MODULES,
        *LVOS_SPLIT_FILES,
    )
    for path in required_release_files:
        if not path.is_file():
            raise SystemExit(f"missing required release file: {path}")

    setup_values = load_setup_constants()
    expected_metadata = {
        "NAME": "lean-sam2",
        "VERSION": "0.1.0",
        "URL": "https://github.com/DeawhaleQwQ/Lean-SAM2",
    }
    for key, expected in expected_metadata.items():
        if setup_values[key] != expected:
            raise SystemExit(
                f"setup.py: {key}={setup_values[key]!r}, expected {expected!r}"
            )
    required_names = requirement_names(setup_values["REQUIRED_PACKAGES"])
    if "opencv-python" not in required_names:
        raise SystemExit("setup.py: opencv-python must be a runtime dependency")
    eval_names = requirement_names(setup_values["EXTRA_PACKAGES"].get("eval", []))
    expected_eval_names = {"pandas", "scipy", "scikit-image"}
    if not expected_eval_names.issubset(eval_names):
        missing = sorted(expected_eval_names - eval_names)
        raise SystemExit(f"setup.py: eval extra is missing {missing}")

    runner_source = INTERNAL_LVOS_RUNNER.read_text(encoding="utf-8")
    strict_fp32_markers = (
        'torch.set_float32_matmul_precision("highest" if strict_fp32 else "high")',
        "torch.backends.cuda.matmul.allow_tf32 = False",
        "torch.backends.cudnn.allow_tf32 = False",
    )
    missing_markers = [
        marker for marker in strict_fp32_markers if marker not in runner_source
    ]
    if missing_markers:
        raise SystemExit(f"strict FP32 policy is incomplete: {missing_markers}")

    configs = {
        "base_plus_large": CONFIG_DIR / "lean_sam2.yaml",
        "small": CONFIG_DIR / "lean_sam2_small.yaml",
    }
    for name, path in configs.items():
        if not path.is_file():
            raise SystemExit(f"missing config: {path}")
        cfg = load_config(path)
        for key, expected in EXPECTED_COMMON.items():
            actual = cfg.get(key)
            if actual != expected:
                raise SystemExit(
                    f"{name}: {key}={actual!r}, expected {expected!r}"
                )
        stale_keys = sorted(FORBIDDEN_CONFIG_KEYS.intersection(cfg))
        if stale_keys:
            raise SystemExit(f"{name}: stale no-op keys found: {stale_keys}")

    if load_config(configs["small"]).get("swr_bypass_layers") != [13]:
        raise SystemExit("small config must use swr_bypass_layers=[13]")

    shell_scripts = {
        path.relative_to(ROOT)
        for path in ROOT.rglob("*.sh")
        if ".git" not in path.parts
    }
    unexpected_shell_scripts = sorted(shell_scripts - ALLOWED_SHELL_SCRIPTS)
    missing_official_scripts = sorted(ALLOWED_SHELL_SCRIPTS - shell_scripts)
    if unexpected_shell_scripts:
        raise SystemExit(
            "unexpected shell scripts found in the release tree:\n"
            + "\n".join(map(str, unexpected_shell_scripts))
        )
    if missing_official_scripts:
        raise SystemExit(
            "official upstream shell scripts are missing:\n"
            + "\n".join(map(str, missing_official_scripts))
        )

    duplicate_root_configs = sorted(
        path.relative_to(ROOT)
        for path in (ROOT / "sam2").glob("sam2_hiera_*.yaml")
    )
    if duplicate_root_configs:
        raise SystemExit(
            "duplicate root-level SAM2 configs found:\n"
            + "\n".join(map(str, duplicate_root_configs))
        )

    forbidden = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        name = path.name
        if ".bak" in name or name.endswith("_ori.py") or name.endswith("_备份.py"):
            forbidden.append(str(path.relative_to(ROOT)))
    if forbidden:
        raise SystemExit("backup files found:\n" + "\n".join(forbidden))

    hardcoded = []
    text_suffixes = {".py", ".yaml", ".yml", ".sh", ".toml", ".json"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        relative = path.relative_to(ROOT)
        if relative in IGNORED_RELEASE_FILES or path.suffix not in text_suffixes:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for prefix in MACHINE_PREFIXES:
            if prefix in text:
                hardcoded.append(f"{relative}: {prefix}")
    if hardcoded:
        raise SystemExit(
            "machine-specific absolute paths found:\n" + "\n".join(hardcoded)
        )

    print("Lean-SAM2 release validation passed")


if __name__ == "__main__":
    main()
