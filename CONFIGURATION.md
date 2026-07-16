# Configuration

Lean-SAM2 separates model architecture, method parameters, and runtime controls so that each layer can be changed without duplicating a complete experiment command.

## Configuration Layers

The recommended inference command combines three layers:

1. **SAM2.1 model configuration** under `sam2/configs/sam2.1/` defines the backbone and native SAM2 architecture.
2. **Runtime configuration** in `configs/runtime/lvos.yaml` provides dataset-runner defaults.
3. **Lean-SAM2 method configuration** under `configs/lean_sam2/` defines TAMP, TCIM, and TARR.

When multiple method files or command-line options are supplied, the precedence is:

```text
explicit CLI option > later --config_file > earlier --config_file > parser default
```

Every run stores the resolved values in `args.json`. The `effective_mode_cfg` object in that file is the authoritative record of the method that was executed.

## Backbone Selection

`tools/vos_inference_main.py` resolves the required files automatically:

| `--sam2_model` | SAM2.1 configuration | Lean-SAM2 configuration | Bypass checkpoint |
|---|---|---|---|
| `small` | `sam2/configs/sam2.1/sam2.1_hiera_s.yaml` | `configs/lean_sam2/lean_sam2_small.yaml` | `checkpoints/bypass_bottleneck_small.pth` |
| `base+` | `sam2/configs/sam2.1/sam2.1_hiera_b+.yaml` | `configs/lean_sam2/lean_sam2.yaml` | `checkpoints/bypass_bottleneck_base.pth` |
| `large` | `sam2/configs/sam2.1/sam2.1_hiera_l.yaml` | `configs/lean_sam2/lean_sam2.yaml` | `checkpoints/bypass_bottleneck_large.pth` |

Small uses a backbone-specific bypass insertion layer; Base+ and Large share the method parameters but load different SAM2 and bypass checkpoints.

`tools/vos_inference.py` uses the same mapping for DAVIS, MOSE, and SA-V. It does not fall back to a plain SAM2 predictor: construction fails if the frozen method file, bypass checkpoint, or any of TAMP/TCIM/TARR is missing. The resolved setup is saved as `lean_sam2_run_config.json` next to its predictions.

## Method Configuration

The frozen method YAMLs are grouped by the three Lean-SAM2 components.

### TAMP: Target-Anchored Memory Pruning

| Key | Meaning | Frozen value |
|---|---|---:|
| `mem_keep_ratio` | Fraction of eligible memory tokens retained by pruning. | `0.25` |
| `enable_anchor` | Enables prompt-anchor guidance in memory scoring. | `true` |
| `anchor_ratio` | Candidate foreground-token fraction used for the anchor budget. | `0.05` |
| `anchor_min_tokens` | Minimum anchor budget. | `8` |
| `anchor_max_tokens` | Maximum anchor budget. | `64` |
| `anchor_selection_strategy` | Anchor selection strategy. | `diverse` |
| `anchor_lambda` | Relative contribution of anchor similarity in dual-score pruning. | `2.0` |
| `usage_anchor_fusion_mode` | Rule used to combine usage and anchor evidence. | `mul` |

### TCIM: Temporal Condensation with Insurance Memory

| Key | Meaning | Frozen value |
|---|---|---:|
| `enable_ema_history_bank` | Enables the compact temporal history state. | `true` |
| `ema_history_bank_mode` | Injects history into the latest old-tail memory. | `fuse_into_latest_old_tail` |
| `ema_history_fuse_rho_latest` | Weight assigned to the latest old-tail memory during fusion. | `0.55` |
| `ema_history_update_policy` | Selects the displaced latest memory as the history update source. | `displaced_latest` |
| `ema_history_soft_gate` | Enables confidence-aware history fusion. | `true` |
| `ema_history_score_thr` | Confidence-gate offset. | `0.0` |
| `ema_history_score_temp` | Temperature of the smooth confidence gate. | `0.2` |
| `ema_history_score_gate` | Smooth gate function. | `smooth_zero_sigmoid` |
| `ema_history_resident_prune` | Physically removes historical memories replaced by the compact state. | `true` |
| `enable_insurance` | Enables asynchronous insurance memory. | `true` |
| `insurance_occl_thr` | Reliability threshold used for insurance admission. | `0.7` |
| `insurance_max_frames` | Maximum number of insurance memories. | `3` |

`enable_cross_frame_merge` remains `false`; the frozen method uses the compact EMA history path rather than the earlier cross-frame-merge implementation.

### TARR: Target-Anchored Risk-Aware Routing

| Key | Meaning | Frozen value |
|---|---|---:|
| `use_swr` | Enables routed image encoding and the bypass branch. | `true` |
| `swr_wb_theta` | Foreground-window selection threshold. | `0.7` |
| `swr_theta_obj` | Object-confidence logit threshold used by risk handling. | `5.0` |
| `swr_dilate_mask` | Dilates the routing mask before selecting windows. | `true` |
| `swr_dilate_kernel_size` | Dilation kernel size. | `5` |
| `swr_full_fallback_enable` | Enables risk-triggered full-window encoding. | `true` |
| `swr_full_fallback_on_low_conf` | Triggers fallback on low object confidence. | `true` |
| `swr_full_fallback_area_change_thr` | Mask-area-change threshold for fallback. | `0.5` |
| `swr_anchor_rescue_enable` | Adds windows supported by prompt-anchor affinity. | `true` |
| `swr_anchor_rescue_wb_theta` | Anchor-rescue window threshold. | `0.5` |
| `swr_anchor_rescue_only_when_risky` | Restricts anchor rescue to fallback-risk frames when enabled. | `false` |

The Small configuration additionally sets `swr_bypass_layers: [13]`. Base+ and Large use the backbone defaults through `swr_bypass_layers: null`.

## Runtime Options

The public entry point exposes the options most users need:

| Option | Description | Default |
|---|---|---|
| `--sam2_model` | Selects `small`, `base+`, or `large`. | `base+` |
| `--dataset_root` | LVOSv2 split containing `JPEGImages`, `Annotations`, and `meta.json`. | required |
| `--output_mask_dir` | Root directory for predictions and metadata. | required |
| `--meta_json` | Overrides `<dataset_root>/meta.json`. | dataset default |
| `--precision` | Selects `bf16` or `fp32` inference. | `bf16` |
| `--offload_to_cpu` | Offloads video frames and state tensors to reduce GPU memory. | disabled |

Advanced options accepted by `tools/lvos_inference.py` can be appended to the public command and are forwarded unchanged. For example:

```bash
python tools/vos_inference_main.py \
  --dataset_root /path/to/LVOSv2/valid \
  --output_mask_dir outputs/lean_sam2_subset \
  --video_names video_a,video_b \
  --module_timing
```

## Custom Method Overrides

Keep the frozen files unchanged and place experiment-specific changes in a separate YAML:

```yaml
# configs/custom/my_experiment.yaml
mem_keep_ratio: 0.50
insurance_max_frames: 2
```

Append the custom file after the public entry point arguments so that it is loaded after the frozen method configuration:

```bash
python tools/vos_inference_main.py \
  --dataset_root /path/to/LVOSv2/valid \
  --output_mask_dir outputs/my_experiment \
  --config_file configs/custom/my_experiment.yaml
```

Check `args.json` after launch. Unknown YAML keys are listed in `yaml_unknown_keys` and printed as warnings rather than silently changing the model.

## Output Layout

The output root contains a timestamped run directory:

```text
<output_mask_dir>/
└── <timestamp>_<mode>/
    ├── args.json
    ├── run.log
    ├── predictions/
    ├── summary.json
    ├── per_video_timing.csv
    └── timing_summary.json
```

Timing files are populated when the corresponding profiling options are enabled. Official LVOSv2 seen/unseen metrics are produced separately with `tools/evaluation_method.py`.

## Validation

After changing a frozen configuration or public runner, verify the release from the repository root:

```bash
python tools/validate_release.py
```
