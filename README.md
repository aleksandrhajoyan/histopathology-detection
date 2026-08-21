# Histopathologic Cancer Detection

Binary classification of metastatic tissue in 96x96 histopathology patches, from the
Kaggle [Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection)
competition. A patch is labelled positive when tumour tissue is present in its central
32x32 region.

**Status: pretrained ResNet18 complete. Canonical error analysis complete. Grad-CAM
complete. Standalone inference complete.** Best validation ROC-AUC so far: **0.997116**
(`pretrained_resnet18`, epoch 27 of 30). That figure, not 0.987654, is the current
project reference. Error analysis and Grad-CAM are descriptive of the same validation
split used to select that epoch — not an independent test, not cross-slide evidence, and
not proof of spatial reliance. Standalone inference is a local one-image CLI over a
saved checkpoint; it is not clinical deployment.

## Dataset

The raw data is not committed (5.7 GiB of TIFF). It is expected at the repository root as
`train/`, `test/`, `train_labels.csv`, and `sample_submission.csv`.

| | |
|---|---|
| Training images | 220,025 |
| Test images | 57,458 |
| Format | 96x96 RGB uint8 TIFF |
| Negative / positive | 130,908 / 89,117 (59.50% / 40.50%) |

Counts come from `data/dataset_manifest.json` (file counts and SHA-256 of the label file)
and `data/split_metadata.json`. `notebooks/01_eda.ipynb` additionally reports that all
277,483 images decode without error and that no byte-identical or pixel-identical
duplicates exist, within or across the train/test directories.

**Known limitation.** The dataset ships only `id` and `label`: there is no patient, slide,
or coordinate metadata. A whole-slide-grouped split is therefore impossible, and whether
patches from one slide fall on both sides of the split cannot be checked either way.
Because that metadata is unavailable, the random patch split may produce an optimistic
validation estimate and does not measure independent cross-slide generalisation. This
project makes no cross-slide claim.

## Data split

A deterministic stratified 80/20 hold-out, seeded at 42: **176,020 train / 44,005
validation**, with the class ratio preserved to within 0.002 percentage points. The exact
procedure and its provenance (including a hash of the source label file) are recorded in
`data/split_metadata.json`. Regenerating with the same seed reproduces byte-identical
CSVs, which is why the ID lists themselves are not committed.

The Kaggle test set is never used for model selection or threshold tuning.

## Preprocessing

Patches are kept at their native 96x96 — not cropped to the 32x32 label region, and not
upscaled to 224x224 — because the EDA found class signal spread across the whole patch.

- **Train:** scale to [0,1], random horizontal flip (p=0.5), random vertical flip
  (p=0.5), random 90-degree rotation, normalise. These three augmentations generate the
  dihedral group of the square and are lossless: no interpolation, padding, or cropping,
  and no pixel value changes.
- **Validation:** scale to [0,1], normalise. Deterministic, so a metric is a property of
  the model alone.

### Normalisation

Every result in the comparison table below used **ImageNet** statistics, which remain the
incumbent. They were chosen when pretrained backbones were planned so that from-scratch
and pretrained runs would see identical preprocessing.

This dataset's own statistics have been measured, over the **176,020 training images
only** (1,622,200,320 pixels per channel, `/255` scale):

| Channel | Mean | Std (population, `ddof=0`) |
|---|---|---|
| R | 0.702446 | 0.238900 |
| G | 0.546142 | 0.282116 |
| B | 0.696436 | 0.216241 |

They are recorded to full precision in `data/train_normalization_stats.json`, which is
committed. Validation images and the Kaggle test set took no part in the estimate: the ID
list came from the training split alone, and the frozen result is then applied to both the
train and the validation transform — the estimator never saw a held-out pixel.

Whether these beat ImageNet statistics for a from-scratch model was tested as
`dataset_normalized_baseline_cnn` (Experiment 3). Canonical deterministic ROC-AUC
**0.9876085411262334**, delta **−4.50e-5** versus the ImageNet reference
**0.9876535381681399**. That is below the preregistered +0.0010 practical-improvement
threshold, so **ImageNet normalisation is retained**. This is not statistical equivalence
and does not decide preprocessing for ImageNet-pretrained ResNets. Protocol and decision
rule: `docs/ROADMAP.md` Phase 4; full record: `docs/EXPERIMENT_LOG.md` Experiment 3.

## Baseline model

Three blocks of `Conv3x3(bias=False) -> BatchNorm -> ReLU -> MaxPool` at widths 32/64/128,
then `AdaptiveAvgPool2d(1) -> Dropout(0.2) -> Linear(128, 1)`. One raw logit per image; no
sigmoid in the model, since `BCEWithLogitsLoss` fuses it in numerically stably.
**93,601 trainable parameters.**

This architecture has been trained three times. The first two runs held preprocessing
fixed (ImageNet normalisation) and changed only the training schedule. The third run held
the converged schedule fixed and changed only the normalisation preset.

| | `baseline_cnn` | `converged_baseline_cnn` |
|---|---|---|
| Epochs | 10 (fixed budget) | 30 (max) |
| Learning rate | constant 1e-3 | cosine annealing 1e-3 -> 1e-5, `T_max=30` |
| Early stopping | none | patience 7 on validation ROC-AUC |

Both use AdamW (lr 1e-3, weight decay 1e-4), batch size 64, seed 42, `BCEWithLogitsLoss`,
no class weighting and no pretrained weights. The first exists to be a reference with as
few moving parts as possible; the second exists to test whether that reference was limited
by its training protocol rather than by the network.

## Results

All figures below are **validation** performance on the 44,005 held-out patches, produced
by re-evaluating a saved checkpoint under deterministic cuDNN. **None of it is Kaggle test
performance** — the test set ships without labels and has never been used here. ROC-AUC is
the model-selection metric because it is threshold-free and therefore unaffected by where
the decision boundary happens to sit.

| Metric | Baseline (epoch 9 of 10) | Converged baseline (epoch 30 of 30) | **Pretrained ResNet18 (epoch 27 of 30)** |
|---|---|---|---|
| ROC-AUC | 0.979272 | 0.987654 | **0.997116** |
| Validation loss | 0.192590 | 0.136952 | 0.076872 |
| Accuracy | 0.923895 | 0.950983 | 0.979957 |
| Precision | 0.968839 | 0.955725 | 0.972974 |
| Recall | 0.839084 | 0.921674 | 0.977669 |
| F1 | 0.899305 | 0.938391 | 0.975316 |

**0.979271927 -> 0.987653538**, an absolute gain of +0.008382 (+0.86% relative), closing
about 40% of the remaining distance to a perfect score.

Confusion matrices at threshold 0.5:

| Baseline | predicted 0 | predicted 1 | | Converged | predicted 0 | predicted 1 |
|---|---|---|---|---|---|---|
| **actual 0** | 25,701 | 481 | | **actual 0** | 25,421 | 761 |
| **actual 1** | 2,868 | 14,955 | | **actual 1** | 1,396 | 16,427 |

False negatives fell from 2,868 to 1,396 while false positives rose from 481 to 761. The
threshold has not been tuned in either run, so that shift is a by-product of better
ranking rather than a chosen operating point. The baseline was markedly conservative at
0.5, predicting positive for 35.1% of patches against a true rate of 40.5%; the converged
model predicts 39.1%, much closer to the truth.

### What the converged run does and does not show

Two hypotheses were recorded before it ran, and both passed. **H1**, validation ROC-AUC
>= 0.983, was crossed at epoch 16 and finished at 0.987650. **H2**, that the standard
deviation of validation loss over the final five epochs would fall below 0.010, measured
0.001166 against the baseline's 0.022857 — a 19.6x reduction in the variability of that
one quantity under the combined protocol. H2 measures late-run validation-loss variability
and nothing more: it does not identify which of the three protocol changes reduced it, and
it is not a measurement of where the decision boundary sits.

The scientific conclusion is narrow and worth stating precisely. The architecture and every
data-related factor were held fixed while the combined training protocol changed, and the
score moved, so **0.979272 was not an architecture ceiling; it was the result of the
original 10-epoch constant-LR protocol.** Experiment 4 therefore compared against
0.987654, not 0.979272. Subsequent work uses **0.997116**.

Three caveats, all deliberate:

- **Three variables moved together** — epoch budget, learning-rate schedule, and early
  stopping. The result shows the combination helps. It is **not** evidence that cosine
  annealing specifically caused the gain, and no such claim is made here.
- **No hard ceiling was demonstrated.** The run reached 0.987654 and the best epoch was the
  *final* epoch, with ROC-AUC still inching upward, so no architecture ceiling was
  established. The learning rate had annealed to roughly 1.3% of its peak, so the schedule
  was nearly exhausted — which does not establish how much a longer schedule could add.
  That would be a new experiment.
- **Early stopping never fired** (worst streak 2 epochs against patience 7), so it remains
  an untested safety net.

Full protocol, per-epoch history, and limitations are in `docs/EXPERIMENT_LOG.md`.

### Dataset-specific normalisation (Experiment 3)

Same architecture, split, augmentation, optimiser, cosine schedule, and seed as the
converged baseline. The only scientific variable was `data.normalization`: ImageNet →
train-split `histopathology_train` statistics.

Canonical deterministic ROC-AUC **0.987608541**. Continuous delta versus the ImageNet
reference **0.987653538** is **−4.50e-5**. Under the preregistered rule (`abs(delta) <
0.0010`), that is **no practically meaningful difference**. ImageNet normalisation is
retained as the incumbent; **0.9876535381681399** was the project reference until
Experiment 4.

This is not statistical equivalence, not proof that normalisation never matters, and not
the preprocessing decision for ImageNet-pretrained ResNets. Training-run variance is
unknown. One seed cannot establish a population-level causal effect. Best epoch was again
the final epoch, so no hard architecture ceiling was established.

### ImageNet-pretrained ResNet18 (Experiment 4)

Complete-system comparison against the converged baseline. Native 96x96, unmodified
torchvision stem, `ResNet18_Weights.IMAGENET1K_V1`, full fine-tuning, AdamW peak LR 1e-4
cosine to 1e-6, batch 64, FP32. Architecture, pretraining, and learning rate moved
together; this is **not** a pretraining-only or architecture-only result.

Canonical deterministic ROC-AUC **0.9971155347841053** at epoch 27 of 30. Continuous delta
versus **0.9876535381681399** is **+0.009462**. Under the preregistered rule
(`delta >= +0.0010`), that is a **practical improvement**. This system is the new project
reference.

Confusion matrix at threshold 0.5: tn=25,698 fp=484 fn=398 tp=17,425. False negatives fell
from 1,396 to 398 relative to the converged baseline. Predicted-positive rate 40.70%
against a true rate of 40.50%. Two independent deterministic evaluations produced a
byte-identical JSON.

Cost: **73.62 min**, **1,688 MiB** peak reserved VRAM. Early stopping did not fire (worst
streak 3 against patience 7). Protocol and limitations: `docs/EXPERIMENT_LOG.md`
Experiment 4.

### Grad-CAM (Phase 7)

Attribution analysis of the frozen epoch-27 checkpoint, not a training experiment and not
a change to the 0.997116 reference. Positive-class raw logit; primary layer
`layer3[-1].conv2` (6x6); 128 preregistered samples (64 locked Phase 6 errors plus 64
TP/TN controls). 256 rows; batch-window replay size 64. The four gallery figures are
primary layer3 overlays only.

On the preregistered layer3 target, Grad-CAM did not reveal a single consistent pattern of
positive-logit attribution concentration within the central 32x32 region. Group
distributions were broad and overlapping, and center peaks were uncommon. This descriptive
result is layer-dependent and does not establish spatial reliance.

The presentation figure is rank-1 of the four error groups only (confident/boundary FN and
FP). It does not include TP/TN controls. Full record: `docs/EXPERIMENT_LOG.md` Experiment
6. Figures: `outputs/figures/pretrained_resnet18_gradcam_*.png`.

### Standalone inference (Phase 8)

One local 96x96 `.tif` / `.tiff` patch, using the frozen epoch-27 checkpoint. The library
rebuilds architecture only (`weights_only=True`, `strict=True`), applies the checkpoint's
ImageNet validation transform, and forwards batch size 1 under `model.eval()`,
`torch.inference_mode()`, and deterministic cuDNN. The CLI writes nothing to disk.

```powershell
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif --json
```

Arguments: positional image path; `--checkpoint`; `--device {auto,cpu,cuda}`; `--json`.
There is no threshold override, config flag, directory mode, batch mode, or output-file
flag.

`logit` is the raw one-logit output. `positive_probability` is the sigmoid score for the
positive class. `prediction` is `positive_probability >=` the checkpoint threshold (0.5
here, not claimed optimal). `predicted_class_score` is `p` when the prediction is
positive and `1-p` otherwise; it is not a schema field named confidence. `margin` is the
distance from the threshold. Positive description: metastatic tissue predicted in
central 32x32 region. Negative description: metastatic tissue not predicted in central
32x32 region.

Scores are not calibrated clinical probabilities. Batch-size-1 scores need not be
byte-identical to validation batch-64/37 scores. The model receives the full 96x96
patch. This is classification, not segmentation or a causal explanation, and it does
not claim patient/slide-independent generalisation or Kaggle test performance.

### Reproducibility of these figures

Training runs with `cudnn.benchmark=True`, letting cuDNN time several convolution
algorithms and keep the fastest. Evaluation does not:
`scripts/evaluate_baseline.py` pins cuDNN to deterministic algorithms for the duration of
inference, then restores the previous global state.

The reason is measured, not precautionary. Which algorithm the autotuner picks depends on
how loaded the machine was when it timed them, and two mathematically equivalent choices
disagree in the last few floating-point digits:

| | ROC-AUC | tn | fp | fn | tp |
|---|---|---|---|---|---|
| deterministic (what this pipeline now reports) | 0.979271927 | 25,701 | 481 | 2,868 | 14,955 |
| autotuned, alternative algorithm | 0.979268938 | 25,701 | 481 | 2,872 | 14,951 |

The gap is 3e-6 in ROC-AUC and 4 of 44,005 samples (0.009%), caused by 12 patches sitting
within 0.001 of the threshold. That is far below any difference this project intends to
measure, so model *selection* was never at risk — but a confusion matrix quoted in a
report should reproduce exactly, and now does. Two consecutive evaluation runs in separate
processes produce byte-identical output, and the numbers agree with the per-epoch training
history.

The converged run was re-evaluated twice in separate processes and produced a
byte-identical artifact, so its reported numbers are reproducible in the same sense. The
pretrained ResNet18 evaluation was also byte-identical across two processes
(SHA-256 `2bc97976…f9429579`).

Grad-CAM generation uses the same shared `deterministic_cudnn()` context as evaluation.
Verification ran two independent noncanonical smoke generations; their CSV, JSON, and PNG
bytes and per-CAM hashes were identical. Canonical Grad-CAM artifacts are pinned by
SHA-256 in `docs/EXPERIMENT_LOG.md` Experiment 6. That does **not** claim the canonical
128×2 run itself was executed twice.

### Cost

| | Baseline | Converged baseline | Pretrained ResNet18 |
|---|---|---|---|
| Wall-clock | 13.82 min (10 epochs) | 57.08 min (30 epochs) | 73.62 min (30 epochs) |
| Peak reserved VRAM | 756 MiB | 744 MiB | 1,688 MiB |

All three ran on an RTX 5060 Laptop GPU with 7.96 GiB. The converged run was budgeted at
~41 minutes and took 57.08; per-epoch training time drifted from about 58 s early to about
150 s late while VRAM stayed flat. ResNet18 showed a similar throughput drift (train time
~80-160 s). **The cause has not been measured**, so no explanation is offered here beyond
the observation itself.

Per-epoch metrics for each run are in `outputs/metrics/<tag>_history.csv`, and the
deterministic evaluation of each saved checkpoint is in
`outputs/metrics/<tag>_evaluation.json`.

## Repository layout

```
configs/config.yaml      hyperparameters; the source of truth for a run
src/
  utils.py               repo-root discovery, path resolution, seeding, config loading
  split.py               deterministic stratified split
  dataset.py             Dataset and DataLoader construction
  transforms.py          augmentation and normalisation
  normalization_stats.py exact per-channel mean/std over an explicit set of images
  model.py               BaselineCNN and ResNet18 registry (architecture-only build)
  metrics.py             ROC-AUC, accuracy, precision, recall, F1, confusion matrix
  trainer.py             train/validate loops and checkpoint I/O
  error_analysis.py      Phase 6 identified batches, gates, figures
  gradcam.py             Phase 7 Grad-CAM primitive and descriptors
  predict.py             Phase 8 standalone inference library (no CLI)
  eda_utils.py           helpers for the EDA notebook
scripts/
  make_split.py          generate the split artifacts
  verify_data_pipeline.py  21 checks on split, Dataset, transforms, DataLoader
  verify_model.py        model shape/gradient checks and a VRAM probe
  train_baseline.py      train the configured experiment
  evaluate_baseline.py   evaluate a saved checkpoint on the validation split
  compute_normalization_stats.py  measure train-only channel statistics
  verify_normalization_stats.py   92 checks on those statistics and the preset
  verify_resnet18.py     Phase 5 ResNet18 construction, init/rebuild, VRAM, subset smoke
  analyze_errors.py      Phase 6 frozen-checkpoint error analysis
  verify_error_analysis.py  Phase 6 units, evaluator SHA regression, remainder smoke
  generate_gradcam.py    Phase 7 frozen-checkpoint Grad-CAM
  verify_gradcam.py      Phase 7 units, locked IDs, two-run smoke
  predict.py             Phase 8 one-image CLI
  verify_predict.py      Phase 8 gates A-G
notebooks/01_eda.ipynb   exploratory data analysis
```

## Usage

Windows, Python 3.12, with a CUDA 12.8 PyTorch build:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe scripts\make_split.py
.\.venv\Scripts\python.exe scripts\verify_data_pipeline.py
.\.venv\Scripts\python.exe scripts\verify_model.py
.\.venv\Scripts\python.exe scripts\verify_normalization_stats.py
.\.venv\Scripts\python.exe scripts\verify_resnet18.py
.\.venv\Scripts\python.exe scripts\train_baseline.py
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py
```

`verify_normalization_stats.py` reads no image and needs no GPU; it checks the committed
statistics artifact and the transform pipeline against it. Re-measuring the statistics is a
separate, much slower step and refuses to overwrite the existing artifact:

```powershell
.\.venv\Scripts\python.exe scripts\compute_normalization_stats.py
```

`train_baseline.py` trains whichever experiment `configs/config.yaml` currently describes
and names its artifacts after `experiment.name`. The file currently describes the
completed `pretrained_resnet18` run. `evaluate_baseline.py` defaults to
`--tag baseline_cnn`, so evaluating another run needs the tag:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --tag pretrained_resnet18
```

Error analysis of the frozen checkpoint (does not train):

```powershell
.\.venv\Scripts\python.exe scripts\verify_error_analysis.py
.\.venv\Scripts\python.exe scripts\analyze_errors.py --tag pretrained_resnet18
```

Grad-CAM of the frozen checkpoint (does not train; canonical mode refuses a subset):

```powershell
.\.venv\Scripts\python.exe scripts\verify_gradcam.py
.\.venv\Scripts\python.exe scripts\generate_gradcam.py --mode canonical
```

Standalone inference of one local TIFF (does not train; writes no files):

```powershell
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif --json
```

Checkpoints are written to `outputs/checkpoints/` and are not committed.

## Status

Done: EDA, deterministic split, verified data pipeline, baseline CNN, converged baseline
CNN, dataset-specific normalisation (no practical improvement; ImageNet retained),
ImageNet-pretrained ResNet18 (practical improvement; new reference **0.997116**),
descriptive error analysis of that model on the model-selection split (398 FN / 484 FP;
rare low-texture positives were disproportionately difficult; coarse centre/border
statistics did not separate errors), Grad-CAM on 128 preregistered samples (no single
consistent centre-concentration pattern on layer3; not spatial reliance), and standalone
inference of one local TIFF from the frozen checkpoint (batch size 1; not clinical
deployment).

Not yet implemented: threshold analysis, Kaggle submission generation.
