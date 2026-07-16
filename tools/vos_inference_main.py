"""Lean-SAM2 inference entry point with publication defaults."""

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_DEFAULTS = {
    "small": {
        "config": "sam2/configs/sam2.1/sam2.1_hiera_s.yaml",
        "checkpoint": "checkpoints/sam2.1_hiera_small.pt",
        "bypass": "checkpoints/bypass_bottleneck_small.pth",
        "method": "configs/lean_sam2/lean_sam2_small.yaml",
    },
    "base+": {
        "config": "sam2/configs/sam2.1/sam2.1_hiera_b+.yaml",
        "checkpoint": "checkpoints/sam2.1_hiera_base_plus.pt",
        "bypass": "checkpoints/bypass_bottleneck_base.pth",
        "method": "configs/lean_sam2/lean_sam2.yaml",
    },
    "large": {
        "config": "sam2/configs/sam2.1/sam2.1_hiera_l.yaml",
        "checkpoint": "checkpoints/sam2.1_hiera_large.pt",
        "bypass": "checkpoints/bypass_bottleneck_large.pth",
        "method": "configs/lean_sam2/lean_sam2.yaml",
    },
}


def repo_path(relative_path):
    return str(REPO_ROOT / relative_path)


def parse_args():
    parser = argparse.ArgumentParser(
        "Lean-SAM2 VOS inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--sam2_model",
        choices=tuple(MODEL_DEFAULTS),
        default="base+",
        help="SAM2.1 backbone; model, method, and bypass files are selected automatically",
    )
    parser.add_argument(
        "--dataset_root",
        "--lvos_root",
        dest="dataset_root",
        required=True,
        help="LVOSv2 split directory containing JPEGImages and Annotations",
    )
    parser.add_argument(
        "--output_mask_dir",
        "--out_root",
        dest="output_mask_dir",
        required=True,
        help="directory used to store predictions and run metadata",
    )
    parser.add_argument(
        "--meta_json",
        default=None,
        help="dataset metadata; defaults to <dataset_root>/meta.json",
    )
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        default="bf16",
        help="inference precision",
    )
    parser.add_argument(
        "--offload_to_cpu",
        action="store_true",
        help="offload video frames and inference state when GPU memory is limited",
    )
    return parser.parse_known_args()


def main():
    args, extra_args = parse_args()
    defaults = MODEL_DEFAULTS[args.sam2_model]
    meta_json = args.meta_json or str(Path(args.dataset_root) / "meta.json")

    runner_args = [
        "lvos_inference.py",
        "--config",
        repo_path(defaults["config"]),
        "--config_file",
        repo_path("configs/runtime/lvos.yaml"),
        "--config_file",
        repo_path(defaults["method"]),
        "--checkpoint",
        repo_path(defaults["checkpoint"]),
        "--bypass_ckpt",
        repo_path(defaults["bypass"]),
        "--lvos_root",
        args.dataset_root,
        "--meta_json",
        meta_json,
        "--out_root",
        args.output_mask_dir,
        "--aligned_run_mode",
        "full-eval",
        "--aligned_propagate_impl",
        "wj",
        "--cuda_cleanup_per_video",
        "--require_full_lean",
    ]

    if args.precision == "bf16":
        runner_args.append("--disable_force_fp32")
    else:
        runner_args.append("--force_fp32")

    if args.offload_to_cpu:
        runner_args.extend(("--offload_video_to_cpu", "--offload_state_to_cpu"))
    else:
        runner_args.extend(("--keep_video_on_gpu", "--keep_state_on_gpu"))

    # Advanced runner options can still be appended explicitly when needed.
    sys.argv = runner_args + extra_args
    from lvos_inference import main as run_inference

    run_inference()


if __name__ == "__main__":
    main()
