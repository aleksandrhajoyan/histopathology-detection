# Histopathologic Cancer Detection

Binary classification of metastatic tissue in 96x96 histopathology patches, from the
Kaggle [Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection)
competition. A patch is labelled positive when tumour tissue is present in its central
32x32 region.

**Status: baseline complete.** A reference CNN has been trained and evaluated. Stronger
architectures, transfer learning, error analysis, and the standalone inference script are
not implemented yet — see [Status](#status) for the exact list.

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
or coordinate metadata. A whole-slide-grouped split is therefore impossible, and patches
from one slide may fall on both sides of the split. Validation scores should be read as an
upper bound on cross-slide generalisation, and this project makes no cross-slide claim.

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

Normalisation currently uses ImageNet statistics, chosen when pretrained backbones were
planned. The dataset's own channel means (~0.70 / 0.55 / 0.70) differ substantially, so
this choice is a pending experiment rather than a settled one.

## Baseline model

Three blocks of `Conv3x3(bias=False) -> BatchNorm -> ReLU -> MaxPool` at widths 32/64/128,
then `AdaptiveAvgPool2d(1) -> Dropout(0.2) -> Linear(128, 1)`. One raw logit per image; no
sigmoid in the model, since `BCEWithLogitsLoss` fuses it in numerically stably.
**93,601 trainable parameters.**

Trained with AdamW (lr 1e-3, weight decay 1e-4), batch size 64, 10 epochs, seed 42. No
scheduler, class weighting, early stopping, or pretrained weights: the point of a
reference experiment is to have as few moving parts as possible.

## Results

Best epoch by validation ROC-AUC: **epoch 9 of 10**. ROC-AUC is the model-selection
metric because it is threshold-free and therefore unaffected by where the decision
boundary happens to sit.

| Metric | Value |
|---|---|
| ROC-AUC | 0.979272 |
| Accuracy | 0.923895 |
| Precision | 0.968839 |
| Recall | 0.839084 |
| F1 | 0.899305 |

Confusion matrix on the 44,005 validation patches at threshold 0.5:

| | predicted 0 | predicted 1 |
|---|---|---|
| **actual 0** | 25,701 | 481 |
| **actual 1** | 2,868 | 14,955 |

The threshold has not been tuned. At 0.5 the model is markedly conservative: it predicts
positive for 35.1% of patches against a true positive rate of 40.5%, trading recall for
precision.

**Reproducibility of these figures.** Training runs with `cudnn.benchmark=True`, letting
cuDNN time several convolution algorithms and keep the fastest. Evaluation does not:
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

Training took 13.82 minutes on an RTX 5060 Laptop GPU, peaking at 756 MiB reserved VRAM.
Per-epoch metrics are in `outputs/metrics/baseline_cnn_history.csv`; the evaluation of the
saved checkpoint is in `outputs/metrics/baseline_cnn_evaluation.json`.

Training loss was still falling at epoch 10 (0.3691 -> 0.1981) and validation loss reached
its minimum there, so **this run was a fixed budget rather than a converged model.** Its
score should not be read as the architecture's ceiling.

## Repository layout

```
configs/config.yaml      hyperparameters; the source of truth for a run
src/
  utils.py               repo-root discovery, path resolution, seeding, config loading
  split.py               deterministic stratified split
  dataset.py             Dataset and DataLoader construction
  transforms.py          augmentation and normalisation
  model.py               BaselineCNN
  metrics.py             ROC-AUC, accuracy, precision, recall, F1, confusion matrix
  trainer.py             train/validate loops and checkpoint I/O
  eda_utils.py           helpers for the EDA notebook
scripts/
  make_split.py          generate the split artifacts
  verify_data_pipeline.py  21 checks on split, Dataset, transforms, DataLoader
  verify_model.py        model shape/gradient checks and a VRAM probe
  train_baseline.py      train the baseline
  evaluate_baseline.py   evaluate a saved checkpoint on the validation split
notebooks/01_eda.ipynb   exploratory data analysis
```

## Usage

Windows, Python 3.12, with a CUDA 12.8 PyTorch build:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe scripts\make_split.py
.\.venv\Scripts\python.exe scripts\verify_data_pipeline.py
.\.venv\Scripts\python.exe scripts\verify_model.py
.\.venv\Scripts\python.exe scripts\train_baseline.py
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py
```

Checkpoints are written to `outputs/checkpoints/` and are not committed.

## Status

Done: EDA, deterministic split, verified data pipeline, baseline CNN, baseline
evaluation.

Not yet implemented: converged/tuned baseline, ResNet and transfer-learning experiments,
normalisation comparison, threshold analysis, error analysis, standalone `predict.py`
inference path, Kaggle submission generation.
