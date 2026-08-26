# Histopathologic Cancer Detection

Binary classification of metastatic tissue in 96x96 histopathology patches, from the
Kaggle [Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection)
competition. A patch is labelled positive when tumour tissue is present in its central
32x32 region. The selected system is ImageNet-pretrained ResNet18, fully fine-tuned at
native 96x96: canonical validation ROC-AUC **0.997116** on a fixed 44,005-patch split.
A frozen late Kaggle submit of that same checkpoint scored **0.9572** public and
**0.9311** private ROC-AUC. The validation number is a system-level result on a random
patch split that may be optimistic. It is not independent cross-slide evidence and not
clinical deployment. The Kaggle scores were not used for model selection or threshold
tuning. Protocol and per-epoch history: `docs/EXPERIMENT_LOG.md`. Module contracts:
`docs/ARCHITECTURE.md`.

## Contents

1. [Problem and dataset](#problem-and-dataset)
2. [Method](#method)
3. [Experiments and results](#experiments-and-results)
4. [Error analysis](#error-analysis)
5. [Grad-CAM attribution](#grad-cam-attribution)
6. [Standalone inference](#standalone-inference)
7. [Reproducibility and fresh-clone limitations](#reproducibility-and-fresh-clone-limitations)
8. [Installation and data layout](#installation-and-data-layout)
9. [Safe usage commands](#safe-usage-commands)
10. [Repository structure](#repository-structure)
11. [Limitations and future work](#limitations-and-future-work)

## Problem and dataset

Lymph-node metastasis detection is part of cancer staging. This project classifies
**96x96 RGB TIFF** patches. The positive label means metastatic tissue is present in the
**central 32x32** region; surrounding pixels are unlabelled context.

| | |
|---|---|
| Labelled training patches | 220,025 |
| Unlabelled Kaggle test patches | 57,458 |
| Negative / positive (labelled) | 130,908 / 89,117 (59.50% / 40.50%) |
| Format | 96x96 RGB uint8 TIFF |

File counts come from `data/dataset_manifest.json`. Class totals are the sum of the
train and validation counts in `data/split_metadata.json`. `notebooks/01_eda.ipynb`
reports that all 277,483 images decode without error and that no byte-identical or
pixel-identical duplicates exist within or across `train/` and `test/`.

The dataset ships only `id` and `label`. There is no patient, slide, WSI, or coordinate
metadata, so a grouped split is impossible and same-slide overlap cannot be checked. The
Kaggle test set has no labels here and is unused for scientific conclusions. See
[Limitations](#limitations-and-future-work).

## Method

### Split

Deterministic stratified 80/20 hold-out, seed **42**: **176,020 train / 44,005
validation**. Class ratio is preserved to within 0.002 percentage points. Provenance:
`data/split_metadata.json`. Regenerating with the same seed reproduces byte-identical
split CSVs, so the ID lists themselves are not committed.

Model selection, error analysis, and Grad-CAM all used this same validation split.

### Preprocessing

Patches stay at native **96x96** — not cropped to 32x32, not upscaled to 224x224 — because
EDA found class signal across the whole patch.

- **Train:** scale to [0,1], lossless D4 (horizontal flip p=0.5, vertical flip p=0.5,
  90-degree rotation), then normalise. No interpolation, padding, or cropping.
- **Validation / inference:** scale to [0,1], normalise. Deterministic.

**ImageNet** channel statistics are the incumbent. Dataset-specific mean/std were
measured on the **176,020 training images only** and tested under the converged
from-scratch protocol: ROC-AUC 0.987609 vs 0.987654, delta about −4.50e-5, inside a
preregistered ±0.001 band. No practically meaningful improvement. That is not statistical
equivalence and does not decide pretrained-ResNet preprocessing. ImageNet is retained
because it matches `IMAGENET1K_V1` and keeps normalisation out of the ResNet18 comparison.

### BaselineCNN

Three blocks of `Conv3x3(bias=False) -> BatchNorm -> ReLU -> MaxPool` at widths 32/64/128,
then `AdaptiveAvgPool2d(1) -> Dropout(0.2) -> Linear(128, 1)`. One raw logit; no sigmoid
in the model; loss is `BCEWithLogitsLoss`. **93,601** trainable parameters.

### Final ResNet18 system

torchvision ResNet18, unmodified 7x7 stride-2 stem, `fc -> Linear(512, 1)`, **11,177,025**
parameters, native 96x96, ImageNet normalisation, `ResNet18_Weights.IMAGENET1K_V1` at
train time only, full fine-tuning, AdamW peak LR 1e-4 cosine to 1e-6, batch 64, FP32, no
AMP, early-stopping patience 7 (did not fire), seed 42, threshold 0.5 untuned. Best epoch
**27 of 30**.

Architecture, ImageNet initialisation, and learning rate **moved together**. This is a
system-level comparison, not a pretraining-only or architecture-only effect.

## Experiments and results

All figures below except the Kaggle late-submit row are **validation** metrics on the
44,005 held-out patches, from re-evaluating a saved checkpoint under deterministic
cuDNN. Selection metric: ROC-AUC (threshold-free). The Kaggle test set was not used to
pick the epoch or the threshold.

| Experiment | ROC-AUC | Decision |
|---|---|---|
| Initial BaselineCNN (10 epochs, constant LR) | 0.979272 | under-trained reference |
| Converged BaselineCNN (30 epochs, cosine, patience 7) | 0.987654 | from-scratch reference |
| Dataset-specific normalisation (same protocol) | 0.987609 | no practical improvement; ImageNet retained |
| **Pretrained ResNet18 (epoch 27 of 30), validation** | **0.997116** | **selected project reference** |
| Same checkpoint, Kaggle late submit (public / private) | 0.9572 / 0.9311 | frozen external score; not used for selection |

The 10-epoch run was not an architecture ceiling: holding the network and data pipeline
fixed and changing the combined training protocol moved ROC-AUC from 0.979272 to 0.987654.
Epoch budget, cosine schedule, and early stopping moved together; the gain is not
attributed to cosine annealing alone. Early stopping never fired. The converged CNN's
best epoch was 30/30, so no hard from-scratch ceiling was shown.

ResNet18 versus the converged baseline: delta **+0.009462**, above the preregistered
+0.001 practical-improvement band. Cost: **73.62 min**, **1,688 MiB** peak reserved VRAM.

Canonical deterministic metrics of the selected system:

| Metric | Value |
|---|---|
| ROC-AUC | 0.997116 |
| Validation loss | 0.076872 |
| Accuracy | 0.979957 |
| Precision | 0.972974 |
| Recall | 0.977669 |
| F1 | 0.975316 |

Confusion at threshold 0.5 (n=44,005):

| | predicted 0 | predicted 1 |
|---|---|---|
| **actual 0** | 25,698 | 484 |
| **actual 1** | 398 | 17,425 |

Predicted-positive rate 40.70% against a true rate of 40.50%. Full records:
`docs/EXPERIMENT_LOG.md` Experiments 1–4;
`outputs/metrics/pretrained_resnet18_evaluation.json`.

### Kaggle late submission

After the checkpoint was frozen, `scripts/generate_submission.py` scored all **57,458**
unlabelled `test/` patches (batch 64, ImageNet val transform, deterministic cuDNN,
**39.9 s**). The CSV stores positive-class **probabilities**, not 0/1 at 0.5. Dummy
labels in `sample_submission.csv` were ignored. No local test metric exists.

Kaggle returned ROC-AUC **0.9572** (public) and **0.9311** (private), status Complete
(after deadline). The official final-score checkbox was disabled because the contest had
ended. The CSV is git-ignored (`outputs/submissions/pretrained_resnet18_submission.csv`).

The drop from validation 0.997116 is consistent with an optimistic random patch split
and a different test distribution. It does **not** prove slide-level leakage, and it
was **not** used to change the checkpoint or the threshold. Record:
`docs/EXPERIMENT_LOG.md` Experiment 8.

## Error analysis

Descriptive analysis of the **same validation split used to select epoch 27**. Not
independent confirmation, not cross-slide evidence, not a significance test, and not
threshold tuning. Threshold remains **0.5, untuned**.

- **398 FN / 484 FP** (TN 25,698, TP 17,425).
- Low-texture negatives (`pixel_std < 20`) were easier on this split (FP 3/1,292 vs
  481/24,890). That does **not** prove shortcut learning: it does not distinguish a
  blank-background heuristic from correct recognition of genuinely easy empty patches.
- Low-texture positives were rare but disproportionately difficult: **12 FN of 21**.
  **n=21 is small.** This is a descriptive follow-up, not a cause identification.
- Most errors were not immediately adjacent to 0.5 (margin <0.05: 114 samples, 57
  errors). Larger threshold movements remain untested.
- Coarse centre/border intensity and texture summaries overlap and are **not**
  localization attribution.
- Four error galleries are deterministic ranked prefixes (confident/boundary x FN/FP),
  not manual selection. There is no TP/TN “representative” gallery.

![Pixel-std distributions within label](outputs/figures/pretrained_resnet18_error_pixel_std_by_label.png)

Within-group pixel-std histograms on the 44,005 validation patches (FN vs TP; FP vs TN).
The dashed line is `pixel_std = 20`. **Limitation:** the low-texture positive count is 21;
this plot does not prove a texture shortcut and uses the model-selection split.

![Confident false-negative gallery](outputs/figures/pretrained_resnet18_error_gallery_fn_confident.png)

Deterministic ranked prefix of 16 confident false negatives (margin descending). The red
box is the labelled central 32x32. **Limitation:** a ranked error prefix is not a
representative sample; visual inspection does not identify a cause.

Canonical artifacts: `outputs/metrics/pretrained_resnet18_error_summary.json` and
`outputs/metrics/pretrained_resnet18_predictions.csv`. Do not regenerate these as a
quick start; they are overwrite-protected.

## Grad-CAM attribution

Positive-class **raw logit** Grad-CAM on 128 preregistered samples (64 locked
error-analysis IDs plus 64 TP/TN controls). Primary layer `layer3[-1].conv2` (6x6);
sensitivity `layer4[-1].conv2` (3x3). Layers are not combined. Same validation split as
model selection. This is post-hoc localization attribution: not attention, not
segmentation, and not causal proof.

On the preregistered layer3 target, Grad-CAM did not reveal a single consistent pattern of
positive-logit attribution concentration within the central 32x32 region. Group
distributions were broad and overlapping, and centre peaks were uncommon. The result is
layer-dependent and does not establish spatial reliance.

layer4 produced zero-CAMs for 13/16 confident FN and 16/16 confident TN. layer3 and
layer4 must not be treated as equivalent. Overlays are bilinear upsamples, not
pixel-precise maps. Attribution outside the centre is not automatically a defect: class
signal exists across the full patch.

![Rank-1 Grad-CAM of four error groups](outputs/figures/pretrained_resnet18_gradcam_presentation_rank1.png)

Rank-1 examples from the four locked **error** groups only (confident/boundary FN and FP).
Left: raw patch; right: layer3 overlay. The light-blue box is the labelled centre.
**Limitation:** this figure contains no TP/TN controls; it is not evidence of where the
model “looks,” and it is not a spatial-reliance test.

Record: `docs/EXPERIMENT_LOG.md` Experiment 6;
`outputs/metrics/pretrained_resnet18_gradcam_summary.json`. Canonical Grad-CAM
regeneration is overwrite-protected and is not a quick-start command.

## Standalone inference

One local 96x96 `.tif` / `.tiff`, using a saved checkpoint. The library rebuilds
architecture only (`weights_only=True`, `strict=True`), applies the checkpoint's ImageNet
validation transform, and forwards batch size 1 under `model.eval()`,
`torch.inference_mode()`, and deterministic cuDNN. The CLI writes nothing to disk. It
does **not** download ImageNet weights.

```powershell
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif --json
```

Arguments: positional image path; `--checkpoint`; `--device {auto,cpu,cuda}`; `--json`.
No threshold override, config flag, directory mode, batch mode, or output-file flag.

Default checkpoint: `outputs/checkpoints/pretrained_resnet18_best.pt` (git-ignored).
A fresh clone cannot run this command until that file exists locally.

Default stdout is three lines: `prediction` (`positive` / `negative`), `threshold`, and
`model_name`. `--json` still prints the full record: `logit` is the raw one-logit output;
`positive_probability` is the sigmoid score; `prediction` is
`positive_probability >=` the checkpoint threshold (0.5 here, not claimed optimal);
`predicted_class_score` is `p` if positive and `1-p` otherwise; there is no schema field
named confidence. Positive description: metastatic tissue predicted in central 32x32
region. Negative: metastatic tissue not predicted in central 32x32 region.

Scores are not calibrated clinical probabilities. Batch-size-1 scores need not be
byte-identical to validation batch-64/37 scores.

## Reproducibility and fresh-clone limitations

- **Not committed:** raw images, `train_labels.csv`, `sample_submission.csv`, split CSV
  caches, **all checkpoints** (`*.pt`), and Kaggle submission CSVs. This is deliberate.
- **Committed:** metrics JSON/CSV, figures, provenance (`data/*.json`), source, and this
  README. Those artifacts let a reader inspect recorded results without retraining.
- A fresh clone **cannot** run evaluation or inference without a local checkpoint. Obtain
  `outputs/checkpoints/pretrained_resnet18_best.pt` by retraining or by providing the
  file separately. This repository does not host a checkpoint download.
- Standalone inference does **not** download ImageNet weights. Training **may** download
  the pinned `IMAGENET1K_V1` recipe (`resnet18-f37072fd.pth`) into the torchvision hub
  cache.
- Training uses `cudnn.benchmark=True`. Exact bitwise reproduction of a training run is
  **not** promised.
- Evaluation of a **saved** checkpoint pins `cudnn.deterministic=True`. On the baseline
  checkpoint the autotuner gap was measured at 3e-6 ROC-AUC and 4 of 44,005 samples.
  Reported metrics are the deterministic evaluations; two processes produced
  byte-identical JSON for the selected ResNet18 checkpoint.
- Seed is 42. The split is fixed. `configs/config.yaml` currently describes the completed
  `pretrained_resnet18` experiment; historical configs live in each run's `*_summary.json`
  and in git.

## Installation and data layout

Windows, Python 3.12, CUDA 12.8 PyTorch wheels (see `requirements.txt`):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Expected raw data at the repository root (not committed, about 5.7 GiB of TIFF):

```text
train/
test/
train_labels.csv
sample_submission.csv
```

There is no Kaggle CLI in this stack. Place the files yourself.

## Safe usage commands

**Primary example — one local TIFF, after the checkpoint is present:**

```powershell
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif --json
```

**Verifiers** (do not train; do not overwrite canonical metrics or figures):

```powershell
.\.venv\Scripts\python.exe scripts\verify_data_pipeline.py
.\.venv\Scripts\python.exe scripts\verify_model.py
.\.venv\Scripts\python.exe scripts\verify_predict.py
```

**Training and evaluation require local data and a checkpoint policy.**
`scripts/train_baseline.py` trains the experiment in `configs/config.yaml` and **refuses**
if that tag's artifacts already exist, unless `--force` is given. `--force` deletes the
tag's checkpoint and committed metrics; do not use it on `pretrained_resnet18` or earlier
canonical tags. `scripts/evaluate_baseline.py --tag pretrained_resnet18` needs
`outputs/checkpoints/pretrained_resnet18_best.pt` and would overwrite that tag's
evaluation JSON if rerun.

Error-analysis and Grad-CAM **canonical** regenerations are overwrite-protected. Use the
committed artifacts; do not treat `analyze_errors.py` or
`generate_gradcam.py --mode canonical` as quick start.

Kaggle submission CSV (git-ignored; overwrites refused without `--force`):

```powershell
.\.venv\Scripts\python.exe scripts\generate_submission.py
```

Optional split generation (refuses overwrite without `--force`):

```powershell
.\.venv\Scripts\python.exe scripts\make_split.py
```

## Repository structure

```
configs/config.yaml      current experiment hyperparameters
src/                     importable library (no CLI)
scripts/                 entry points, including predict.py and generate_submission.py
notebooks/01_eda.ipynb   exploratory data analysis
data/                    committed provenance JSON; split CSVs are regenerable
outputs/metrics/         committed evaluation, error, and Grad-CAM tables
outputs/figures/         committed EDA, error, and Grad-CAM figures
outputs/checkpoints/     git-ignored *.pt
outputs/submissions/     git-ignored Kaggle CSVs
docs/                    ROADMAP, CURRENT_STATE, ARCHITECTURE, EXPERIMENT_LOG
```

`src/predict.py` is the inference library; `scripts/predict.py` is the CLI. There is one
training entry point, `scripts/train_baseline.py`.

## Limitations and future work

- No patient, slide, or WSI metadata. The random patch split **may be optimistic** and
  does not measure independent cross-slide generalisation. No such claim is made.
- Error analysis and Grad-CAM used the **model-selection** split, not a new test.
- The Kaggle test set was **not** used for selection, tuning, or any scientific decision.
  A frozen late submit of epoch 27 scored **0.9572** public and **0.9311** private
  ROC-AUC. That is an external score, not a new project reference.
- Threshold 0.5 is untuned and is **not** claimed optimal. Most errors were not
  immediately adjacent to it; larger movements remain untested pending an explicit
  clinical error-cost.
- One seed. Training-run variance has never been estimated.
- Model scores are uncalibrated; they are not clinical probabilities.
- Grad-CAM is layer- and resolution-dependent (6x6 or 3x3 upsampled to 96x96).
- This is not clinical deployment.
- ResNet18's gain is a **system** result. Do not attribute it to pretraining,
  architecture, or learning rate alone.

**Project state.** Phases 0–10 are complete. Kaggle submission generation for the frozen
ResNet18 is implemented; the CSV is git-ignored. Optional remaining MLOps (linters, a
test suite) is future work only if submission requires it. Threshold analysis is
unnumbered future work. ResNet34 remains deferred. EfficientNet-B0 remains optional.
