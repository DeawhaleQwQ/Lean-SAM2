# Lean-SAM2: Target-Anchored Memory and Encoder Acceleration for SAM2

Xudong Ouyang, Wenlun Zhang, Yimin Xu, Huazhong Liu, Yunshan Zhong (corresponding author)

**Paper:** [Lean-SAM2: Target-Anchored Memory and Encoder Acceleration for SAM2](https://arxiv.org/abs/2607.19811)

## Introduction

This repository contains the official implementation of **Lean-SAM2**, a lightweight framework for accelerating SAM2 in semi-supervised video object segmentation. Lean-SAM2 jointly reduces redundant memory-attention computation and image-encoder execution while preserving target identity and recovery evidence during recurrent video propagation.

- [Overview](#overview)
- [Create Environment](#create-environment)
- [Prepare Models](#prepare-models)
- [Usage](#usage)
  - [Inference](#inference)
  - [Evaluation](#evaluation)
- [Main Results](#main-results)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## Overview

### Motivation

SAM2 contains substantial redundancy in both memory attention and image encoding. Directly pruning memory tokens or routing image windows, however, can discard target evidence and feed prediction errors back into subsequent frames. This problem becomes especially pronounced in long videos with occlusions, distractors, and target reappearance. Lean-SAM2 therefore treats efficiency and recovery robustness as coupled objectives.

### Method

Lean-SAM2 consists of three complementary components:

- **Target-Anchored Memory Pruning (TAMP)** combines memory-attention usage with prompt-anchor similarity to preserve target-relevant memory tokens under misleading attention.
- **Temporal Condensation with Insurance Memory (TCIM)** condenses redundant historical memories through visibility-gated fusion and retains sparse reliable states for long-term recovery.
- **Target-Anchored Risk-Aware Routing (TARR)** routes target-related windows through the original image encoder, processes background windows with a lightweight bypass, and restores full-window encoding when tracking confidence is low.

<p align="center">
  <img src="assets/framework-leansam-1.png" width="100%" alt="Lean-SAM2 framework">
</p>

## Create Environment

### Prerequisites

Lean-SAM2 requires Python 3.10 or later, PyTorch 2.5.1 or later, torchvision 0.20.1 or later, and a matching CUDA installation. Install PyTorch and torchvision by following the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install Lean-SAM2 from the repository root:

```bash
pip install -e .
```

To install the optional notebook dependencies:

```bash
pip install -e ".[notebooks]"
```

Install the evaluation dependencies before running the LVOSv2 or SA-V evaluators:

```bash
pip install -e ".[eval]"
```

The SAM2 CUDA extension is optional. If it is not needed, install with:

```bash
SAM2_BUILD_CUDA=0 pip install -e .
```

See [INSTALL.md](INSTALL.md) for additional installation notes and troubleshooting.

## Prepare Models

Download the official SAM2.1 checkpoints:

```bash
cd checkpoints && \
./download_ckpts.sh && \
cd ..
```

Lean-SAM2 provides lightweight bypass checkpoints for the supported SAM2.1 backbones:

| Backbone | SAM2.1 checkpoint | Lean-SAM2 bypass |
|---|---|---|
| Small | `checkpoints/sam2.1_hiera_small.pt` | `checkpoints/bypass_bottleneck_small.pth` |
| Base+ | `checkpoints/sam2.1_hiera_base_plus.pt` | `checkpoints/bypass_bottleneck_base.pth` |
| Large | `checkpoints/sam2.1_hiera_large.pt` | `checkpoints/bypass_bottleneck_large.pth` |

## Usage

### Inference

Run Lean-SAM2 on the LVOSv2 validation set with the default SAM2.1-Base+ backbone:

```bash
python tools/vos_inference_main.py \
  --dataset_root /path/to/LVOSv2/valid \
  --output_mask_dir outputs/lean_sam2_bplus_lvosv2
```

Select another backbone with `--sam2_model small` or `--sam2_model large`:

```bash
python tools/vos_inference_main.py \
  --sam2_model large \
  --dataset_root /path/to/LVOSv2/valid \
  --output_mask_dir outputs/lean_sam2_large_lvosv2
```

For DAVIS- or MOSE-style packed PNG masks, use:

```bash
python tools/vos_inference.py \
  --sam2_model base+ \
  --base_video_dir /path/to/JPEGImages \
  --input_mask_dir /path/to/Annotations \
  --output_mask_dir outputs/lean_sam2_vos
```

For SA-V-style per-object masks, use the same command with `--per_obj_png_file`. Model configuration, method configuration, and bypass weights are selected automatically from `--sam2_model`.

Inference defaults to BF16. To reproduce the reported speed results with strict FP32 and TF32 disabled, add `--precision fp32`.

See [tools/README.md](tools/README.md) for advanced options and output files.

### Evaluation

Evaluate LVOSv2 packed-PNG predictions with:

```bash
python tools/evaluation_method.py \
  --lvos_path /path/to/LVOSv2/valid \
  --set valid \
  --task semi-supervised \
  --m_class mp \
  --mp_nums 8 \
  --results_path /path/to/run_dir/predictions
```

The LVOS dataset reader, metrics, and result loader under `tools/lvos` are
sourced from the [official LVOS evaluation toolkit](https://github.com/LingyiHongfd/lvos-evaluation).
Lean-SAM2 only adapts split-file path resolution and result diagnostics; the
official J, F, and V metric computations are unchanged.

Evaluate SA-V per-object predictions with:

```bash
python sav_dataset/sav_evaluator.py \
  --gt_root /path/to/SA-V/Annotations \
  --pred_root /path/to/predictions
```

## Main Results

The following results are measured on LVOSv2 valid. Accuracy is reported as J&F (%), and inference speedup is measured against the SAM2.1 baseline with the same backbone on a single NVIDIA RTX 3090 GPU.

| Backbone | Method | J&F | Speedup |
|---|---|---:|---:|
| Small | SAM2.1 | 81.7 | 1.000x |
| Small | **Lean-SAM2** | **81.6** | **1.433x** |
| Base+ | SAM2.1 | 83.6 | 1.000x |
| Base+ | **Lean-SAM2** | **82.4** | **1.417x** |
| Large | SAM2.1 | 84.2 | 1.000x |
| Large | **Lean-SAM2** | **83.6** | **1.412x** |

## Citation

If you find Lean-SAM2 useful in your research, please cite our paper through
[Google Scholar](https://scholar.google.com/scholar_lookup?arxiv_id=2607.19811).
The full paper is available at [arXiv:2607.19811](https://arxiv.org/abs/2607.19811).

## Acknowledgments

Lean-SAM2 is built on [SAM2](https://github.com/facebookresearch/sam2). Its lightweight image-encoder bypass draws inspiration from the routing branch introduced by [Efficient-SAM2](https://github.com/jingjing0419/Efficient-SAM2). We thank the authors for releasing their code and models.

## License

This repository follows the licenses of SAM2 and its incorporated third-party components. See [LICENSE](LICENSE) and the accompanying license files before redistribution.

---

<div align="center">

**Star this repository if you find it helpful!**

</div>
