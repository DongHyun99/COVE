<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/figures/thumbnail_dark.png">
  <img src="assets/figures/thumbnail_light.png" alt="COVE: Composition and Orchestration of Vision Experts" width="80%">
</picture>

# Learning to Orchestrate Vision Foundation Models for Multi-Task Dense Prediction

**[Donghyun Han](https://donghyun99.github.io/cv/)**<sup>1</sup>, **Yuseok Bae**<sup>1</sup>, **Jung Uk Kim**<sup>2\*</sup>, **Hyung-Il Kim**<sup>3\*</sup>

<sup>1</sup>ETRI, South Korea &nbsp;&nbsp; <sup>2</sup>Kyung Hee University, South Korea &nbsp;&nbsp; <sup>3</sup>Chonnam National University, South Korea

<sup>\*</sup>Corresponding authors

**AAAI 2027**

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](assets/paper/COVE_AAAI2027.pdf)
[![Supplementary](https://img.shields.io/badge/Supplementary-PDF-green.svg)](assets/paper/COVE_AAAI2027_supplementary.pdf)

</div>

## ✨ TL;DR

Must multi-task dense prediction still adapt a backbone, or can it learn only how to *compose* the frozen
representations that vision foundation models already provide? **COVE** (**C**omposition and **O**rchestration of
**V**ision **E**xperts) keeps SAM, DINOv2, and V-JEPA 2.1 frozen and trains only the modules that compose and route
their features.

<p align="center">
  <img src="assets/figures/teaser.svg" alt="Complementary strengths of frozen VFM experts across dense tasks" width="60%">
</p>
<p align="center"><sub>Frozen VFMs have complementary strengths across dense tasks. COVE surpasses every expert on every task on both datasets while training only orchestration and prediction modules.</sub></p>

Our contributions:

- 🧩 **Orchestration instead of adaptation.** Multi-task dense prediction is formulated as orchestrating frozen
  foundation-model representations: no expert fine-tuning, distillation, or additional pretraining.
- 🔗 **Synergy Composer.** Builds composite representations that no single expert provides, via multi-level
  expert-axis cross-attention over each expert pair.
- 🎯 **Counterfactual Credit Assignment (CCA).** Prevents routing collapse by combining Gaussian logit
  perturbation for exploration with leave-one-out contribution targets weighted by detached routing deficits.

## 🔥 News

- **[2026.12.22]** Code is released.
- **[2026.12.02]** COVE is accepted to **AAAI 2027**.

## 📝 Abstract

Vision foundation models (VFMs) exhibit complementary strengths shaped by their pretraining objectives. Yet prevailing
methods for multi-task dense prediction still train an entire backbone, either by fine-tuning it under multi-task
supervision or by distilling multiple VFMs in an additional stage. We ask whether downstream learning can instead
compose the frozen representations already available in foundation models. Dense tasks require composite
representations that no individual expert provides alone. Realizing them is difficult: simple fusion yields only
marginal gains over the best single expert, while learned routing tends to collapse toward candidates that are strong
at initialization, starving newly initialized composers of training signal. We present COVE, which constructs pairwise
composite candidates through Synergy Composers and routes among raw and composite candidates with a Task-Conditioned
Router. To prevent this collapse, COVE combines Gaussian logit perturbation for exploration with counterfactual
supervision weighted by detached routing deficits. On NYUD-v2 and PASCAL-Context, COVE matches or surpasses
ViT-L-based methods on most tasks using a smaller frozen encoder pool and roughly half the inference MACs of the
listed VFM-based competitors, while exceeding the best single frozen expert on every task.

## 💡 Method

<p align="center">
  <img src="assets/figures/overview.svg" alt="Overview of COVE" width="100%">
</p>
<p align="center"><sub><b>Left:</b> Synergy Composers augment three frozen experts into K = 6 raw/composite candidates, routed per task and token. <b>Right:</b> training-only Counterfactual Credit Assignment, where leave-one-out loss gaps measured with deterministic routing supervise the perturbed routing through the deficit-weighted L<sub>cf</sub>.</sub></p>

- **Frozen experts.** SAM-B/16, DINOv2-reg-B/14, and V-JEPA 2.1-B/16 (260M frozen parameters) are resized to a common
  32×32 token grid, and their block-3/6/9/12 features are aligned to d = 768.
- **Synergy Composers.** One composer per expert pair. Its state is initialized from concatenated block-3 features
  and refined by expert-axis cross-attention over blocks 6/9/12. Three experts give K = 6 raw + composite candidates.
- **Task-Conditioned Router.** A lightweight 3-layer ViT encodes image patches together with a task instruction
  (all-mpnet-base-v2). The router then weights the K candidates per task and per token.
- **Counterfactual Credit Assignment (training only).** Gaussian noise on the routing logits (σ₀ = 1, cosine-decayed)
  drives exploration. Every other step, leave-one-out loss gaps measured with the deterministic routing give a target
  distribution, which supervises the perturbed routing through the deficit-weighted loss L_cf. CCA adds no inference
  cost.

## 📊 Main Results

**NYUD-v2**

| Method | Encoder | Params | MACs | Semseg mIoU↑ | Depth RMSE↓ | Normal mErr↓ | Boundary odsF↑ |
|---|---|---|---|---|---|---|---|
| MLoRE | 304M | 551M | 1406G | 55.96 | 0.5076 | 18.33 | 78.43 |
| TaskDiffusion | 307M | 750M | 1920G | 56.66 | 0.5033 | 18.13 | 78.89 |
| AM-RADIO | 320M | 362M | 970G | 59.32 | 0.4698 | 17.46 | 79.41 |
| SAK | 352M | 394M | 1018G | 63.18 | 0.4313 | 16.25 | 79.43 |
| SAM-B/16 (frozen) | 87M | 163M | 254G | 38.70 | 0.6636 | 20.92 | 73.18 |
| DINOv2-B/14 (frozen) | 87M | 163M | 249G | 59.35 | 0.4980 | 18.78 | 67.73 |
| V-JEPA 2.1-B/16 (frozen) | 86M | 163M | 249G | 53.54 | 0.4750 | 18.12 | 72.03 |
| **COVE-B3/16** | 260M (frozen) | 386M | 538G | **64.10** | **0.4179** | 16.49 | **80.46** |

**PASCAL-Context**

| Method | Encoder | Params | MACs | Semseg mIoU↑ | Parsing mIoU↑ | Saliency maxF↑ | Normal mErr↓ | Boundary odsF↑ |
|---|---|---|---|---|---|---|---|---|
| MLoRE | 304M | 407M | 827G | 81.41 | 70.52 | 84.90 | 13.51 | 75.42 |
| TaskDiffusion | 306M | 476M | 1008G | 81.58 | 71.30 | 85.05 | 13.43 | 76.07 |
| AM-RADIO | 320M | 372M | 1141G | 81.11 | 71.50 | **85.17** | 13.49 | 74.80 |
| SAK | 354M | 406M | 1193G | 84.01 | **76.99** | 84.65 | 13.82 | 76.27 |
| SAM-B/16 (frozen) | 87M | 181M | 287G | 69.40 | 65.47 | 82.32 | 15.54 | 78.78 |
| DINOv2-B/14 (frozen) | 87M | 181M | 282G | 82.58 | 74.22 | 79.09 | 17.60 | 74.43 |
| V-JEPA 2.1-B/16 (frozen) | 86M | 181M | 282G | 80.50 | 74.38 | 81.15 | 15.98 | 79.31 |
| **COVE-B3/16** | 260M (frozen) | 405M | 576G | **84.64** | **76.99** | 84.11 | **13.07** | **83.72** |

On NYUD-v2, COVE exceeds the best frozen expert per task by ∆E = +9.74%. Full comparisons, ablations, and expert-pool
controls are in the [paper](assets/paper/COVE_AAAI2027.pdf).

<p align="center">
  <img src="assets/figures/qualitative.svg" alt="Qualitative comparison on PASCAL-Context and NYUD-v2" width="100%">
</p>
<p align="center"><sub>Qualitative comparison with MLoRE and SAK on PASCAL-Context (left) and NYUD-v2 (right).</sub></p>

## ⚙️ Setup

Requires [uv](https://docs.astral.sh/uv/) and CUDA GPUs (the reported runs use 8× RTX A5000).

```bash
git clone https://github.com/DongHyun99/COVE.git
cd COVE
bash scripts/setup.sh
```

`scripts/setup.sh` does the following:

- Runs `uv sync` (Python 3.12, PyTorch cu130).
- Downloads the V-JEPA 2.1 ViT-B weights to `pretrained/`.
- Caches the task-instruction embeddings in `cache/instructions/`.

SAM, DINOv2, and the query-encoder initialization (ViT-B/16 in21k) are fetched from the Hugging Face hub on first use.
After that, `HF_HUB_OFFLINE=1` works.

**Data.** Set `DATA_ROOT` (default `/data1/MTL`) to a directory containing the NYUD-v2 and PASCAL-Context
multi-task splits, which follow the MTI-Net / InvPT protocol:

```
$DATA_ROOT/
  NYUDv2/          images/, segmentation/, depth/, normals/, edge/, gt_sets/
  PASCALContext/   JPEGImages/, semseg/, human_parts/, sal_distill/, normals_distill/, pascal-context/, ImageSets/
```

All paper hyper-parameters are defined in `cove/config.py` (model) and `cove/train.py` (optimization).

## 🚀 Usage

### 🏋️ Train

The paper recipe:

- AdamW, lr 5e-4, weight decay 0.01.
- Global batch 32 (8 GPUs × 4), 10% warmup, then cosine decay to 5e-6.
- EMA 0.9998, bf16.
- CCA: κ = λ_cf = 0.5. L_cf starts after 500 steps and runs every other step.

```bash
bash scripts/train.sh NYUD      # 5,000 steps
bash scripts/train.sh PASCAL    # 31,200 steps

GPUS=4 bash scripts/train.sh NYUD --batch-size 8          # same global batch on 4 GPUs
bash scripts/train.sh NYUD --resume runs/<run>/last.pt    # continue an interrupted run
```

Each run writes `config.json` and the following checkpoints to `runs/<run-name>_<timestamp>/`:

- `best.pt`: lowest validation loss
- `best_<task>.pt`: best metric for each task
- `final.pt`
- `last.pt`: full training state, used for resuming

`best*.pt` and `final.pt` hold EMA weights.

Ablations (Tables 3 and 5):

| Flag | Effect |
|---|---|
| `--no-composer` | Raw experts only |
| `--cf-weight 0` | Disables L_cf |
| `--noise-sigma0 0` | Disables routing noise |
| `--experts sam,dinov2,depth_anything` | Changes the expert pool |

`bash scripts/ablations.sh` runs the full NYUD-v2 set.

### 🧪 Test

```bash
bash scripts/evaluate.sh runs/<run>/best.pt                     # -> runs/<run>/best_metrics.json
bash scripts/evaluate.sh runs/<run>/best.pt --save-dir preds/   # also dump predictions (.npy)
```

Metrics: mIoU for segmentation and parsing, maxF for saliency, RMSE for depth, and mean angular error for normals.
For boundaries, the built-in score is a per-pixel maxF proxy. The reported odsF follows the BSDS protocol and is
computed offline from the boundary maps saved with `--save-dir`.

### 🧷 Tests

```bash
uv run pytest
```

## 📁 Code Structure

```
cove/
  config.py        experts, tasks, and paper hyper-parameters
  experts/         frozen SAM / DINOv2 / V-JEPA 2.1 / Depth Anything v2 wrappers
  model/           aligner, Synergy Composer, task query encoder, router, decoder, COVE
  cca.py           noise schedule, leave-one-out routing, counterfactual target and loss
  losses.py        task losses
  instructions.py  instruction embeddings (all-mpnet-base-v2)
  data/            NYUD-v2 / PASCAL-Context datasets and augmentation
  train.py         DDP training
  evaluate.py      evaluation
scripts/           setup / train / evaluate / ablations
tools/             checkpoint conversion from the internal pre-release code base
```

## 🙏 Acknowledgement

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP)
(RS-2022-II220124; IITP-2027-RS-2023-00258649; IITP-2026-RS-2022-00156287) and the National Research Foundation of
Korea (NRF) (RS-2026-25487428) grants funded by the Korean government (MSIT), and by the Electronics and
Telecommunications Research Institute (ETRI) grant funded by the Korean government (26CB1200).

This codebase builds on [SAM](https://github.com/facebookresearch/segment-anything),
[DINOv2](https://github.com/facebookresearch/dinov2), [V-JEPA 2](https://github.com/facebookresearch/vjepa2),
[Hugging Face Transformers](https://github.com/huggingface/transformers), and the multi-task data protocol of
[MTI-Net](https://github.com/SimonVandenhende/Multi-Task-Learning-PyTorch) and
[InvPT](https://github.com/prismformore/Multi-Task-Transformer).

## 📚 Citation

```bibtex
@inproceedings{han2027cove,
  title     = {Learning to Orchestrate Vision Foundation Models for Multi-Task Dense Prediction},
  author    = {Donghyun Han and Yuseok Bae and Jung Uk Kim and Hyung-Il Kim},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
