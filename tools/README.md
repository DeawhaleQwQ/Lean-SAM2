# Lean-SAM2 Tools

Run all commands in this document from the repository root. The tools are split into public entry points and internal LVOSv2 support modules.

## Entry Points

| File | Purpose |
|---|---|
| `vos_inference_main.py` | Recommended Lean-SAM2 inference entry point. It selects the SAM2.1 model, method configuration, and bypass checkpoint from the backbone name. |
| `lvos_inference.py` | Advanced LVOSv2 runner used by `vos_inference_main.py`. Use it directly only when low-level protocol, timing, or diagnostic options are needed. |
| `vos_inference.py` | Lean-SAM2 inference for DAVIS/MOSE packed masks and SA-V per-object masks. It uses the same frozen model recipe and performs a fail-fast component check. |
| `evaluation_method.py` | LVOSv2 evaluator for saved packed-PNG predictions. |
| `validate_release.py` | Checks the public configuration, repository layout, paths, and release contents. |

The modules under `tools/lvos/` implement shared runner and evaluator internals. They are not intended as user-facing command-line entry points.

## Recommended Inference

The shortest command runs the frozen Base+ recipe on LVOSv2:

```bash
python tools/vos_inference_main.py \
  --dataset_root /path/to/LVOSv2/valid \
  --output_mask_dir outputs/lean_sam2_bplus_lvosv2
```

Select another supported backbone with `--sam2_model small` or `--sam2_model large`:

```bash
python tools/vos_inference_main.py \
  --sam2_model small \
  --dataset_root /path/to/LVOSv2/valid \
  --output_mask_dir outputs/lean_sam2_small_lvosv2
```

The public entry point uses bfloat16 inference and keeps video/state tensors on the GPU by default. Use `--precision fp32` for strict FP32 inference with TF32 disabled, as used by the reported speed protocol, or `--offload_to_cpu` when GPU memory is limited.

Unknown options are forwarded to the advanced LVOSv2 runner. This makes focused overrides possible without duplicating the full low-level command:

```bash
python tools/vos_inference_main.py \
  --dataset_root /path/to/LVOSv2/valid \
  --output_mask_dir outputs/lean_sam2_subset \
  --video_names video_a,video_b \
  --max_objects_per_video 1
```

See [`../CONFIGURATION.md`](../CONFIGURATION.md) for configuration precedence and method parameters.

## Other VOS Datasets

DAVIS/MOSE-style packed masks:

```bash
python tools/vos_inference.py \
  --sam2_model base+ \
  --base_video_dir /path/to/JPEGImages \
  --input_mask_dir /path/to/Annotations \
  --output_mask_dir outputs/lean_sam2_generic
```

Add `--per_obj_png_file` for SA-V-style per-object masks. The runner refuses to start if any full Lean-SAM2 component or the bypass checkpoint is missing. Inspect `lean_sam2_run_config.json` in the output directory to verify the resolved files and active components.

## Advanced LVOSv2 Runner

`lvos_inference.py` exposes the full protocol and profiling interface. The public entry point invokes it with the runtime configuration first and the backbone-specific Lean-SAM2 configuration second:

```bash
python tools/lvos_inference.py \
  --config sam2/configs/sam2.1/sam2.1_hiera_b+.yaml \
  --config_file configs/runtime/lvos.yaml \
  --config_file configs/lean_sam2/lean_sam2.yaml \
  --checkpoint checkpoints/sam2.1_hiera_base_plus.pt \
  --bypass_ckpt checkpoints/bypass_bottleneck_base.pth \
  --lvos_root /path/to/LVOSv2/valid \
  --meta_json /path/to/LVOSv2/valid/meta.json \
  --out_root outputs/lean_sam2_advanced \
  --aligned_run_mode full-eval \
  --aligned_propagate_impl wj \
  --force_fp32
```

Use `python tools/lvos_inference.py --help` for the complete low-level option list.

## LVOSv2 Evaluation

Each run writes packed multi-object PNG predictions under `<run_dir>/predictions`. Evaluate that directory with:

```bash
python tools/evaluation_method.py \
  --lvos_path /path/to/LVOSv2/valid \
  --set valid \
  --task semi-supervised \
  --m_class mp \
  --mp_nums 8 \
  --results_path /path/to/run_dir/predictions
```

The metric implementation is taken from the official
[LVOS evaluation toolkit](https://github.com/LingyiHongfd/lvos-evaluation).
Repository-specific changes are limited to robust split-file lookup and
additional result diagnostics; metric computation is unchanged.

Important run artifacts include:

- `args.json`: command, loaded YAML files, CLI overrides, and the effective configuration.
- `run.log`: complete inference log.
- `predictions/`: packed PNG predictions.
- `summary.json`: run-level counts and timing summary.
- `per_video_timing.csv` and `timing_summary.json`: timing outputs when profiling is enabled.

## Release Validation

Before packaging the repository, run:

```bash
python tools/validate_release.py
```
