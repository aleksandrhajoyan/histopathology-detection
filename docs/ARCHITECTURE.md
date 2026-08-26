# Architecture

Technical reference for the repository. Describes module responsibilities, the flow of
configuration and data, and the training, evaluation, checkpoint, and metrics pipelines.

## 1. Folder structure

```
histopathologic-cancer-detection/
├── .cursorrules                      Project constitution
├── .gitignore
├── pyproject.toml                    Packaging + ruff/black/isort config (tools not installed)
├── README.md                         Public-facing summary; results table
├── requirements.txt                  Pinned environment, cu128 extra index
│
├── configs/
│   └── config.yaml                   Single source of truth for the CURRENT experiment
│
├── data/                             Derived artifacts only; raw data never written here
│   ├── README.md                     [committed]
│   ├── dataset_manifest.json         [committed] hashes + file counts of raw data
│   ├── split_metadata.json           [committed] split provenance
│   ├── train_normalization_stats.json[committed] train-only channel mean/std, 2,679 bytes
│   │                                 sha256 dafd2c1a…3f061008
│   ├── train_split.csv               [ignored] regenerable from seed
│   ├── val_split.csv                 [ignored] regenerable from seed
│   ├── scan_train.csv                [ignored] 52 MB EDA scan cache
│   └── scan_test.csv                 [ignored] 13 MB EDA scan cache
│
├── notebooks/
│   └── 01_eda.ipynb                  Phase 1 exploratory data analysis
│
├── outputs/
│   ├── checkpoints/                  [all ignored] *.pt
│   │   ├── baseline_cnn_best.pt      sha256 8123effd…e44d64b
│   │   └── converged_baseline_cnn_best.pt
│   │                                 sha256 bd683b12…2cebfd6e
│   ├── figures/                      [committed] EDA 01..06 *.png; Phase 6 error_*.png;
│   │                                 Phase 7 gradcam_*.png
│   ├── logs/                         [.gitkeep only]
│   ├── metrics/                      [committed]
│   │   ├── baseline_cnn_history.csv
│   │   ├── baseline_cnn_summary.json
│   │   ├── baseline_cnn_evaluation.json
│   │   ├── converged_baseline_cnn_history.csv
│   │   ├── converged_baseline_cnn_summary.json
│   │   ├── converged_baseline_cnn_evaluation.json
│   │   ├── dataset_normalized_baseline_cnn_history.csv
│   │   ├── dataset_normalized_baseline_cnn_summary.json
│   │   ├── dataset_normalized_baseline_cnn_evaluation.json
│   │   ├── pretrained_resnet18_history.csv
│   │   ├── pretrained_resnet18_summary.json
│   │   ├── pretrained_resnet18_evaluation.json
│   │   ├── pretrained_resnet18_predictions.csv
│   │   ├── pretrained_resnet18_error_summary.json
│   │   ├── pretrained_resnet18_gradcam_metrics.csv
│   │   └── pretrained_resnet18_gradcam_summary.json
│   └── submissions/                  [.gitkeep only]
│
├── scripts/                          Entry points
│   ├── make_split.py
│   ├── verify_data_pipeline.py
│   ├── verify_model.py
│   ├── train_baseline.py
│   ├── evaluate_baseline.py
│   ├── verify_converged_training.py
│   ├── verify_resnet18.py            Phase 5 construction, init/rebuild, VRAM, subset smoke
│   ├── analyze_errors.py             Phase 6; frozen-checkpoint error analysis
│   ├── verify_error_analysis.py      Phase 6 gates, evaluator SHA regression, subset smoke
│   ├── generate_gradcam.py           Phase 7; frozen-checkpoint Grad-CAM
│   ├── verify_gradcam.py             Phase 7 units, locked IDs, two-run smoke
│   ├── predict.py                    Phase 8; one-image CLI, writes no files
│   ├── verify_predict.py             Phase 8 gates A–G
│   ├── generate_submission.py        Experiment 8; Kaggle test probabilities CSV
│   ├── compute_normalization_stats.py  Phase 4; measures the train-only statistics
│   └── verify_normalization_stats.py   Phase 4; verifies them and the preset
│
├── src/                              Importable library, no side effects
│   ├── __init__.py
│   ├── utils.py
│   ├── split.py
│   ├── dataset.py
│   ├── transforms.py
│   ├── normalization_stats.py        Exact per-channel statistics over a set of images
│   ├── model.py
│   ├── metrics.py
│   ├── trainer.py
│   ├── error_analysis.py             Phase 6; identified batches, gates, figures; COMPLETE
│   ├── gradcam.py                    Phase 7; Grad-CAM primitive and descriptors; COMPLETE
│   ├── eda_utils.py
│   ├── predict.py                    Phase 8; standalone inference library; COMPLETE
│   └── submission.py                 Experiment 8; Kaggle id/probability CSV helpers
│
├── train/                            [ignored] 220,025 raw TIFF
├── test/                             [ignored] 57,458 raw TIFF
├── train_labels.csv                  [ignored]
├── sample_submission.csv             [ignored]
└── .venv/                            [ignored]
```

`models/` existed in Phase 0 and was deleted: checkpoints live in `outputs/checkpoints/`,
and torchvision fetches pretrained weights into its own hub cache.

## 2. `src/` module responsibilities

### `src/utils.py`
Foundation layer. Module-level imports are kept light (stdlib only); torch, numpy, and
yaml are imported lazily inside the functions that need them, so a script can locate the
repository and fail cleanly before heavy imports.

- `find_project_root(start)` — walks upward for the `pyproject.toml` marker.
- `ProjectPaths` — frozen dataclass exposing every canonical location as a property:
  `train_images`, `test_images`, `train_labels`, `sample_submission`, `data_dir`,
  `train_split`, `val_split`, `split_metadata`, `figures_dir`, `logs_dir`,
  `checkpoints_dir`, `metrics_dir`, `submissions_dir`, `config_file`.
  Guards: `require_dataset()`, `require_split()`, `ensure_output_dirs()`.
- `get_paths(start)` — constructor helper.
- `set_seed(seed=42, *, deterministic=False)` — seeds `random`, `numpy`,
  `PYTHONHASHSEED`, torch CPU and all CUDA devices. With `deterministic=False` (the
  default, used by training) it sets `cudnn.benchmark = True`. With `deterministic=True`
  it pins cuDNN and calls `use_deterministic_algorithms(True, warn_only=True)`.
- `load_config(path)` — YAML to dict; raises if the top level is not a mapping.
- Constants: `DEFAULT_SEED=42`, `IMAGE_EXTENSION=".tif"`, `IMAGE_SIZE=96`,
  `IMAGE_CHANNELS=3`.

Paths are NOT configurable from YAML. Nothing reads a `paths:` section.

### `src/split.py`
Deterministic stratified split. pandas + numpy only.

- `make_stratified_split(labels, *, validation_fraction, seed, ...)`
- `build_split_metadata(...)` — counts, percentages, procedure text, library versions,
  source filename and its SHA-256.
- `write_split(...)`, `load_split(train_path, val_path)` — forces `id` to `str`.
- `verify_split(train, validation, original)` — returns a name→bool map of invariants.

Procedure (order-independent and auditable):
1. Sort rows by `id` ascending.
2. Handle each class separately, in ascending class order.
3. For class `c`, create `np.random.default_rng([seed, c])` — a per-class generator, so
   one class's assignment does not depend on the other's size or contents.
4. Permute that class's positional indices.
5. First `round(n_c * validation_fraction)` become validation (round-half-to-even).
6. Concatenate and re-sort each side by `id` for a canonical, diff-friendly order.

### `src/dataset.py`
- `HistopathologyDataset(dataframe, image_dir, transform, ...)` — maps `id`/`label` rows
  onto `<id>.tif` files. Materialises ids and labels into plain Python lists in
  `__init__`, so `__getitem__` performs no pandas indexing and workers do not carry a
  DataFrame. Returns `(image, label)` with label a float32 tensor of shape `(1,)`,
  collating to `[B, 1]` to match a single-logit head.
- `ImageLoadError` — dedicated exception. A failed read raises, naming the file; a
  placeholder image is never substituted.
- `build_dataloader(dataset, *, shuffle, batch_size, num_workers, pin_memory, drop_last,
  persistent_workers, seed)` — `shuffle` is required, not defaulted, so intent is stated
  at each call site. `pin_memory=None` resolves to `torch.cuda.is_available()`. A `seed`
  creates a dedicated `torch.Generator` for shuffling.

Images are streamed, never preloaded: 220,025 patches as float32 CHW would need roughly
22 GB against 16 GB of system RAM. Peak memory scales with `batch_size × num_workers`.

### `src/transforms.py`
Hand-written tensor transforms; torchvision is installed but not used here, to keep the
augmentation set explicit in one file and independent of torchvision API changes.

- Normalisation presets: `imagenet` = (0.485,0.456,0.406)/(0.229,0.224,0.225);
  `unit` = zeros/ones; `histopathology_train` = this dataset's measured train-only
  statistics, section 15. `resolve_normalization(name_or_pair)` is the single resolution
  point, and an unknown name raises rather than falling back to a default.
  `DEFAULT_NORMALIZATION` is still `imagenet`.
- `Compose`, `ToTensor` (fixed /255 divisor), `Normalize`, `RandomHorizontalFlip`,
  `RandomVerticalFlip`, `RandomRotation90`.
- `build_train_transform(normalization, *, horizontal_flip_p, vertical_flip_p, rotate90)`
  → `ToTensor → hflip → vflip → rot90 → Normalize`.
- `build_val_transform(normalization)` → `ToTensor → Normalize`. Deterministic.

All three augmentations are lossless index permutations generating the dihedral group of
the square (8 orientations). No interpolation, padding, or cropping; no pixel value
changes. Resolution stays at native 96x96.

### `src/normalization_stats.py`
Exact per-channel RGB statistics over an explicit set of images. numpy + PIL only; it does
not know about the split, the config, or torch.

- `load_rgb_array(path)` — decodes one image, rejecting anything that is not 96x96 RGB
  uint8. The PIL mode is checked *before* any conversion, because `convert("RGB")` would
  silently widen a grayscale image into three identical channels.
- `image_path_for(image_id, image_dir, extension)`.
- `ChannelStatsAccumulator` — streams uint8 arrays into per-channel `uint64` sums and
  squared sums. Widening precedes squaring; in uint8 anything above 15 wraps.
- `ChannelStats` — frozen dataclass carrying `image_count`, geometry, and the raw integers.
  `mean()`, `variance()`, and `std()` derive from those via `fractions.Fraction` and
  convert to float exactly once.
- `ImageFormatError`, `PIXEL_SCALE = 255`, `CHANNEL_ORDER = ("R", "G", "B")`.

Integer accumulation is the design decision. Addition of integers is associative and
exact, so the result does not depend on chunk size, worker count, or arrival order — which
is what makes the artifact byte-reproducible. The rational final step removes the
`E[x²] − E[x]²` cancellation trap.

### `src/model.py`
- `ConvBlock` — `Conv2d(3x3, padding=1, bias=False) → BatchNorm2d → ReLU(inplace) →
  MaxPool2d(2)`. Bias is omitted because BatchNorm immediately subtracts a learned
  per-channel mean, making it redundant.
- `BaselineCNN(in_channels=3, num_classes=1, dropout=0.2, widths=(32,64,128))` —
  three blocks (96→48→24→12), `AdaptiveAvgPool2d(1)`, `Dropout`, `Linear(128,1)`.
  Global average pooling keeps the head at 129 parameters instead of the ~2.4M a
  flattened 128×12×12 linear layer would need, and makes the head resolution-independent.
  **93,601 trainable parameters.** Returns raw logits.
- `build_resnet18(num_classes=1)` — unmodified torchvision ResNet18, `weights=None`,
  `fc` replaced by `Linear(512, 1)`. No extra dropout. Extra kwargs including `weights`
  raise, so evaluation cannot download ImageNet checkpoints through this constructor.
  **11,177,025 trainable parameters** with the 1-logit head.
- `architecture_kwargs(name, model_cfg)` — name-specific rebuild kwargs. Drops
  training-only keys such as `initialization`.
- `build_model(name, **kwargs)` — name→constructor registry (`baseline_cnn`,
  `resnet18`). Architecture only; never downloads weights.
- `apply_initialization(model, name, model_cfg)` — training-only. `resnet18` requires
  `scheme: imagenet_pretrained` and pinned `weights_enum: IMAGENET1K_V1`; the 1000-class
  `fc` tensors are skipped because the head was already replaced. Evaluation must never
  call this. Returns a JSON-safe provenance dict (enum, URL, cache SHA-256).
- `count_parameters(model)` → `(trainable, total)`.

### `src/metrics.py`
- `BinaryMetrics` — frozen dataclass: `roc_auc, accuracy, precision, recall, f1,
  tn, fp, fn, tp, n_samples, threshold`, plus `confusion_matrix`, `to_dict()`,
  `format_summary()`, `format_confusion()`.
- `compute_binary_metrics(y_true, y_prob, *, threshold=0.5)` — scikit-learn backed.
  Requires probabilities, not logits: ROC-AUC would survive logits (rank-based, sigmoid
  is monotonic) but every threshold-dependent metric would silently break. Returns
  `roc_auc = NaN` rather than raising when only one class is present.

### `src/error_analysis.py`
Library for Phase 6. No CLI, no training, no ImageNet download, no `apply_initialization`.
`IdentifiedAnalysisDataset` wraps `HistopathologyDataset` so `id` travels with the batch.
Gate 0 compares full-split metrics to the committed evaluation JSON. Gate S replays the
**same original inference batch shape** (configured 64; last remainder 37 on 44,005 rows)
under `deterministic_cudnn()` and compares by id; batch=1 is diagnostic only. Figures and
CSV writers live here. Canonical artifacts:
`outputs/metrics/pretrained_resnet18_predictions.csv` (SHA-256 `5d3a2f1c…2394f4`),
`outputs/metrics/pretrained_resnet18_error_summary.json` (SHA-256 `158ab4f7…142440`),
and 11 `outputs/figures/pretrained_resnet18_error_*.png`. Scientific conclusions are in
`docs/EXPERIMENT_LOG.md` Experiment 5, not here.

### `src/gradcam.py`
Library for Phase 7. No CLI, no training, no optimizer, no ImageNet download, no
`apply_initialization`. Manual Grad-CAM: eval mode, forward-hook activations, tensor
gradient hook (not a module full-backward hook), channel weights as spatial means of
gradients, ReLU of the weighted sum, explicit all-zero handling, max-normalize the
nonzero low-resolution map, bilinear upsample to 96x96 with `align_corners=False`, clamp
to [0, 1]. Target is the **positive-class raw logit** for every sample, never sigmoid
probability and never predicted-class score. Primary layer `layer3[-1].conv2` (expected
6x6); sensitivity `layer4[-1].conv2` (expected 3x3); layers are not averaged.
Descriptors: zero flag; for nonzero maps, center/border mass, baseline 1/9, enrichment,
row-major peak, peak-in-center; SHA-256 of contiguous little-endian float32 96x96 bytes.
Zero-CAM mass and peak fields are undefined (`None`), not zero. Hooks are removed in
`finally`. Scientific conclusions are in `docs/EXPERIMENT_LOG.md` Experiment 6, not here.

### `src/trainer.py`
Policy-free loop primitives and checkpoint I/O. Orchestration lives in the scripts.

- `resolve_device(preferred)` — falls back to CPU when CUDA is absent; raises if CUDA
  was explicitly requested but is unavailable.
- `train_one_epoch(...)` → `{loss, n_samples, seconds}`. Loss is weighted by batch size
  so a smaller trailing batch does not skew the mean.
- `validate_one_epoch(...)` → `{loss, n_samples, seconds, y_true, y_prob}` under
  `@torch.no_grad()`. Applies `torch.sigmoid` once, here, so the caller can compute any
  metric without a second pass.
- `EarlyStopping(patience)` — `update(value, epoch) -> bool`, `should_stop` property,
  `state()` returning plain data. Higher is better; improvement is strictly `value > best`.
  The constructor takes `patience` and nothing else: **no `min_delta` parameter exists**.
  That matches the checkpoint criterion exactly. A NaN metric compares False and counts as
  a bad epoch. See section 12 for the full contract and for the proposed, unimplemented
  `min_delta`.
- `save_checkpoint(path, *, model, optimizer, epoch, val_roc_auc, config, seed,
  scheduler=None, extra=None)` — writes `state_dict`s only. `scheduler_state_dict` is
  always present, `None` when there is no scheduler. `torch_version` is stored as
  `str()`, because a raw `TorchVersion` would force `weights_only=False` on load.
- `load_checkpoint(path, map_location="cpu")` — `torch.load(..., weights_only=True)`.

The learning-rate schedule is deliberately NOT built here: which schedule an experiment
uses is part of that experiment's definition.

### `src/eda_utils.py`
Helpers for `notebooks/01_eda.ipynb`, including `save_figure(fig, name, figures_dir, dpi)`.

### `src/predict.py`
Library for Phase 8 standalone inference. No CLI, no `__main__`, no printing on import, no
repository path assumptions, and no config YAML loading. Callers supply an explicit
checkpoint path and image path. `scripts/predict.py` is the CLI; `src/` has no CLI.

Checkpoint rebuild: `load_checkpoint(..., weights_only=True)`, architecture-only
`build_model`, `load_state_dict(..., strict=True)`. Never calls `apply_initialization`,
never downloads weights, and never falls back to YAML. Validation preprocessing comes
from `checkpoint["config"]["data"]["normalization"]` via `build_val_transform`. Unknown
or malformed normalisation raises `PredictionError`; there is no ImageNet or YAML
fallback. Threshold is read from the checkpoint and is not claimed optimal.

Image contract: one local `.tif` or `.tiff` (suffix compared case-insensitively), opened
with PIL and converted to RGB. Decoded size must be exactly 96×96. No resizing, cropping,
padding, or TTA. Transformed tensor must be float32 `[3, 96, 96]`.

Forward: `model.eval()`, `torch.inference_mode()`, shared `deterministic_cudnn()`.
Canonical standalone batch size is **1** (`[1, 3, 96, 96]` → logits `[1, 1]`). Dummy
batch padding is not used. `run_inference` rejects non-float32, non-finite, and
wrong-shape inputs. Batch-size-1 scores are deterministic for that shape and need not be
byte-identical to validation batch-64/37 scores.

Scoring: `positive_probability = sigmoid(logit)`; `prediction` is
`positive_probability >= threshold`; `predicted_class_score` is `p` when the prediction
is positive and `1-p` otherwise. There is no `confidence` schema field. `margin` is
`abs(p - threshold)`. Positive description: “metastatic tissue predicted in central
32x32 region”. Negative description: “metastatic tissue not predicted in central 32x32
region”. Disclaimers are generated from the result threshold (`.17g`) and are shared by
human and JSON output.

Public types: `PredictionError`, `LoadedInference`, `PredictionResult`. Public functions:
`load_inference`, `load_image_tensor`, `run_inference`, `predict_image`,
`classify_logit`, `classify_probability`, `result_disclaimers`, `result_to_dict`,
`result_to_json`. Failures are named `PredictionError` (malformed checkpoint scalars,
non-mapping `model_state_dict`, strict-load mismatch, unknown normalisation, bad image
geometry or extension, non-finite scores). Scientific conclusions are in
`docs/EXPERIMENT_LOG.md` Experiment 7, not here.

CLI (`scripts/predict.py`; `src/` has no CLI):

```powershell
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif --json
```

Arguments: positional image path; `--checkpoint`; `--device {auto,cpu,cuda}`; `--json`.
There is no threshold override, config flag, directory mode, batch mode, or output-file
flag. The CLI writes no files. Errors go to stderr. Default stdout is three lines:
`prediction` (`positive` / `negative`), `threshold`, `model_name`. `--json` still prints
the full schema, including logit, probability, and disclaimers.

### `src/submission.py`
Helpers for Experiment 8. No CLI. Loads ids from `sample_submission.csv` in platform
order, checks that each `test/<id>.tif` exists, collects sigmoid probabilities from a
batched loader while **ignoring dummy sample labels**, and writes `id,label` with
`label` = probability. Failures are `SubmissionError`. Scientific scores live in
`docs/EXPERIMENT_LOG.md` Experiment 8.

## 3. Scripts

| Script | Purpose | Exit codes |
|---|---|---|
| `make_split.py` | Generates `train_split.csv`, `val_split.csv`, `split_metadata.json`. Refuses to overwrite without `--force`. Verifies invariants before writing. | 0 / 1 |
| `verify_data_pipeline.py` | 21 checks: split invariants, Dataset contract, transform contract, DataLoader batching, worker spawning, raw-data integrity against the manifest. Torch-dependent checks SKIP rather than crash if torch is absent; a skip is never a pass. | 0 / 1 / 2 (skips) |
| `verify_model.py` | Model shape/gradient/finiteness checks on CPU and CUDA, plus a VRAM probe at batch 32/64/128. Asserts no sigmoid module exists. | 0 / 1 |
| `train_baseline.py` | The single training entry point, driven by config. Despite the name it is generic. | 0 / 1 |
| `evaluate_baseline.py` | Evaluates a saved checkpoint on the validation split under deterministic cuDNN. Trains nothing. | 0 |
| `verify_converged_training.py` | Smoke test for the scheduler, early stopping, and extended checkpoint. Cleans up its own artifacts unless `--keep`. | 0 / 1 |
| `verify_resnet18.py` | Phase 5 gates: registry, 1-logit head, no-download rebuild, IMAGENET1K_V1 provenance, checkpoint round-trip, CPU/CUDA, batch-64 VRAM probe, subset smoke. Does not launch the 30-epoch run. | 0 / 1 |
| `analyze_errors.py` | Phase 6 error analysis of a frozen checkpoint. Ids travel with the batch. Canonical Gate 0 is mandatory on the full split; `--limit-val` is smoke-only and cannot use the canonical tag. Canonical `pretrained_resnet18` run is COMPLETE (Gate 0 and Gate S PASS). | 0 / 1 |
| `verify_error_analysis.py` | Phase 6 gates: synthetic units, CSV round-trip, CLI refusals, evaluator SHA regression, 257-row remainder smoke. Does not launch the canonical run. | 0 / 1 |
| `generate_gradcam.py` | Phase 7 Grad-CAM of a frozen checkpoint. Replays each selected ID in its original validation batch window (64; last remainder 37). Canonical mode writes 256 sample×layer rows, four primary-layer3 error galleries, and one rank-1 presentation figure. No layer4 galleries. Smoke cannot use the canonical tag or canonical output directories. Refuses overwrite unless `--force`. Never writes Phase 6 artifacts. Canonical `pretrained_resnet18` run is COMPLETE. | 0 / 1 |
| `verify_gradcam.py` | Phase 7 gates: synthetic CAM, hook cleanup, offline rebuild, 64 error IDs vs Phase 6 `rank_gallery`, 64 TP/TN controls vs the locked margin/full-ID mergesort, two independent temporary smokes. Does not launch the canonical 128×2 run. | 0 / 1 |
| `predict.py` | Phase 8 one-image CLI. Loads a local checkpoint, applies the checkpoint validation transform, forwards batch size 1. Default stdout: prediction, threshold, model_name. `--json` prints the full schema. Writes no files. No threshold override, config flag, directory mode, or batch mode. `--device` is `auto`, `cpu`, or `cuda`. | 0 / 1 |
| `verify_predict.py` | Phase 8 gates A–G: units, image contract, offline rebuild, batch-1 sanity vs locked Phase 6 CSV, same-shape replay, CLI/failures, protected hashes. Trains nothing. Does not read Kaggle test images. | 0 / 1 |
| `generate_submission.py` | Experiment 8: scores unlabelled `test/` ids from `sample_submission.csv` with a frozen checkpoint; writes a git-ignored probability CSV. Dummy sample labels are ignored. No test metric. `--limit` is smoke-only. Refuses overwrite without `--force`. | 0 / 1 |
| `compute_normalization_stats.py` | Measures per-channel mean/std over the fixed training split only and writes `data/train_normalization_stats.json`. Refuses to overwrite without `--force`; `--limit` is debug-only and may not write the canonical path. | 0 / 1 |
| `verify_normalization_stats.py` | 92 checks: accumulator arithmetic on synthetic pixels, the committed artifact re-derived from its raw integers, preset-to-artifact equality, the incumbent presets, transform ordering, and the D4 policy. Reads no image, builds no model, touches no GPU. | 0 / 1 |

## 4. Configuration flow

```
configs/config.yaml
   └─> src.utils.load_config()  ->  dict
          └─> scripts/train_baseline.py
                 ├─ config["experiment"]["name"]   -> artifact tag
                 ├─ config["data"]                 -> normalization; copied to checkpoint
                 ├─ config["loader"]               -> num_workers, persistent_workers
                 ├─ config["model"]                -> model kwargs
                 └─ config["training"]             -> epochs, batch_size, lr, wd, seed,
                                                      device, threshold, scheduler,
                                                      early_stopping
```

Rules:
- `batch_size` has exactly one authoritative location: `training.batch_size`.
- `loader.pin_memory` and `loader.drop_last` are documented but NOT read; they record
  the `build_dataloader` defaults, which resolve to the same values on this machine.
- `data.image_size`, `data.channels`, `data.image_extension` are provenance, not
  settings; the pipeline takes them from constants in `src/utils.py`. The whole `data`
  block is copied into the checkpoint so a saved run records the data it saw.
- `augmentation` documents the D4 policy; `build_train_transform` currently uses its own
  defaults, which match.
- CLI flags override individual values for smoke tests. Whatever was actually used is
  recorded inside the checkpoint and the summary JSON.
- The file describes ONE experiment at a time. History lives in git and in each run's
  committed artifacts.

## 5. Data flow: raw TIFF → metrics

```
train/<id>.tif  (96x96 RGB uint8)
   │  PIL.Image.open + .convert("RGB")          [dataset.HistopathologyDataset.__getitem__]
   ▼
PIL.Image
   │  ToTensor: np.array -> permute(2,0,1) -> float32 / 255.0
   ▼
Tensor [3,96,96] in [0,1]
   │  train only: RandomHorizontalFlip(0.5) -> RandomVerticalFlip(0.5) -> RandomRotation90
   ▼
Tensor [3,96,96]  (lossless permutation; shape and pixel-sum preserved)
   │  Normalize(mean, std) from the preset named by data.normalization
   │  Experiments 1 and 2 used "imagenet". Experiment 3 used
   │  "histopathology_train" and did not meet the practical improvement
   │  threshold; ImageNet remains the incumbent. Section 15.
   ▼
Tensor [3,96,96] normalised     +    label Tensor [1] float32
   │  DataLoader collate (batch_size 64, num_workers 4)
   ▼
images [64,3,96,96]  targets [64,1]
   │  .to(device, non_blocking=True)
   ▼
BaselineCNN.forward
   │  features (3 ConvBlocks) -> [64,128,12,12]
   │  AdaptiveAvgPool2d(1)    -> [64,128,1,1]
   │  flatten -> Dropout(0.2) -> Linear(128,1)
   ▼
logits [64,1]  (raw)
   ├─ training:   BCEWithLogitsLoss(logits, targets) -> backward -> AdamW.step()
   └─ validation: torch.sigmoid(logits) -> y_prob [N]
                     │
                     ▼
              compute_binary_metrics(y_true, y_prob, threshold=0.5)
                     ▼
              BinaryMetrics -> history CSV row, summary JSON, checkpoint["metrics"]
```

## 6. Training pipeline (`scripts/train_baseline.py`)

1. Resolve paths; load config; resolve `tag` from `--tag` or `experiment.name`.
2. **Artifact guard** — `enforce_artifact_guard(paths, tag, force=args.force)`. Runs
   first, deliberately ahead of `require_dataset()`, because a fresh clone has the
   committed metrics but not the raw images and the guard would otherwise be unreachable
   in exactly the case it exists for. Section 11 has the full semantics.
3. `require_dataset()`, `require_split()`; resolve epochs, batch size, workers, seed,
   threshold.
4. Construct `EarlyStopping` if `training.early_stopping.enabled`.
5. `set_seed(seed)` → `cudnn.benchmark = True`.
6. `resolve_device(training.device)`.
7. Load split CSVs; optional `stratified_subsample` for `--limit-*` (smoke only).
8. Build train/val Datasets and DataLoaders (train shuffled with a seeded generator).
9. Build model from `config["model"]` via `architecture_kwargs` + `build_model`; apply
    training-only `apply_initialization` (ImageNet weights for ResNet18); build `AdamW`;
    build scheduler via `build_scheduler(optimizer, scheduler_cfg, epochs)`.
10. Assemble `run_config` — tag, experiment, hyperparameters, scheduler and early-stopping
    blocks, model kwargs, data block, sample counts, parameter count, device, and a
    `determinism` block recording the live cuDNN flags.
11. Epoch loop, for `epoch` in `1..epochs`:
    a. Sample `epoch_lr` from `optimizer.param_groups[0]["lr"]` BEFORE any step — this is
       the rate the epoch is actually trained at.
    b. `train_one_epoch` → `validate_one_epoch` → `compute_binary_metrics`.
    c. `improved = early_stopping.update(roc_auc, epoch)` (or a direct comparison when
       early stopping is disabled).
    d. Append the history row; rewrite the CSV every epoch so a crash still leaves data.
    e. If improved: `save_checkpoint(...)` including the scheduler.
    f. Report peak reserved VRAM.
    g. `scheduler.step()` — AFTER validation, so the recorded rate is the one just used.
    h. Break if `early_stopping.should_stop`.
12. Write `<tag>_summary.json` with best metric, epochs run vs allowed, `stopped_early`,
    early-stopping state, full config, and the complete history.

Scheduler stepping convention: once per epoch, after that epoch's validation pass.
`optimizer.step()` always precedes `scheduler.step()`; torch warns otherwise, and the
smoke test asserts the training subprocess emits no such warning.

With `t_max` set in the config, `--epochs` bounds the loop but does NOT retarget it, so a
short run traverses the opening steps of the real schedule rather than a compressed
imitation. With `t_max` omitted it defaults to the effective epoch count instead. Section
11 has both cases.

### History CSV schema
`epoch, train_loss, val_loss, val_roc_auc, val_accuracy, val_precision, val_recall,
val_f1, learning_rate, train_seconds, val_seconds, val_tn, val_fp, val_fn, val_tp,
epochs_without_improvement`

`epochs_without_improvement` was added for the converged-baseline experiment; the
committed `baseline_cnn_history.csv` predates it and has 15 columns.

## 7. Evaluation pipeline (`scripts/evaluate_baseline.py`)

1. Load the checkpoint (`weights_only=True`); read `config` from inside it, not from YAML.
2. `set_seed(checkpoint["seed"])`; resolve device; read threshold, batch size, and
   worker count from the checkpoint's recorded config.
3. Rebuild from `checkpoint["model_kwargs"]` via `build_model` (architecture only; no
   pretrained download); `load_state_dict(strict=True)`. The Experiment 1 checkpoint
   predates that key; evaluation then derives kwargs from `config["model"]` through
   `architecture_kwargs`. Never calls `apply_initialization`.
4. Build the validation Dataset with `build_val_transform` and an unshuffled DataLoader.
5. Run inference inside `deterministic_cudnn()` from `src/utils.py` — a context manager
   that saves both cuDNN flags, sets `deterministic=True` / `benchmark=False`, and
   restores them in a `finally`. Error analysis, Grad-CAM, and standalone inference import
   the same function. These flags are process-wide, so restoring matters.
6. Compute metrics; print the confusion matrix, predicted vs actual positive rate, and
   the probability range.
7. Write `<tag>_evaluation.json` including `"cudnn_deterministic": true`.

Helper `display_path(path, root)` renders a path relative to the repo root, falling back
to absolute when it lies outside — `Path.relative_to` raises on relative or external
paths, which was a real defect fixed during the hygiene phase.

The Kaggle test set is never touched: it ships without labels.

## 8. Checkpoint pipeline

Written only when validation ROC-AUC sets a new record. Payload:

| Key | Content |
|---|---|
| `model_state_dict` | Weights |
| `optimizer_state_dict` | AdamW state |
| `scheduler_state_dict` | Scheduler state, or `None` |
| `epoch` | Epoch that produced it |
| `val_roc_auc` | Selection metric at that epoch |
| `config` | Full `run_config`, incl. `determinism` and `model_kwargs` |
| `seed` | 42 |
| `model_class` | `type(model).__name__` |
| `torch_version` | `str(torch.__version__)` |
| `experiment` | Tag (via `extra`) |
| `model_kwargs` | Explicit rebuild kwargs (via `extra`). Architecture only; no weights enum. |
| `initialization` | Training-time provenance (via `extra`): `random` or `imagenet_pretrained` + enum/URL/hash. Evaluation must not treat this as a constructor argument. |
| `metrics` | Full `BinaryMetrics.to_dict()` (via `extra`) |
| `learning_rate` | Rate used that epoch (via `extra`) |
| `early_stopping_state` | Patience, best, best_epoch, bad epochs (via `extra`) |

A pickled `nn.Module` is never stored: it embeds the defining module path, so it breaks
when a class moves, and it executes arbitrary code on load.

## 9. Metrics and outputs structure

Per experiment `<tag>`:
- `outputs/checkpoints/<tag>_best.pt` — ignored by git
- `outputs/metrics/<tag>_history.csv` — per-epoch, rewritten each epoch
- `outputs/metrics/<tag>_summary.json` — best metric, config, full history
- `outputs/metrics/<tag>_evaluation.json` — deterministic re-evaluation of the checkpoint
- `outputs/metrics/<tag>_predictions.csv` — Phase 6 per-sample rows (canonical:
  `pretrained_resnet18`, SHA-256 `5d3a2f1c…2394f4`)
- `outputs/metrics/<tag>_error_summary.json` — Phase 6 rates, gates, provenance
  (canonical SHA-256 `158ab4f7…142440`)
- `outputs/figures/<tag>_error_*.png` — Phase 6 figures (11 locked stems)
- `outputs/metrics/<tag>_gradcam_metrics.csv` — Phase 7 one row per sample×layer
  (canonical: `pretrained_resnet18`, SHA-256
  `8b05f5a42a3980e436c476d4297fc9c19408036aaf5caf544f2a02a1fc30bbaa`)
- `outputs/metrics/<tag>_gradcam_summary.json` — Phase 7 provenance, ordered IDs,
  per-group summaries (canonical SHA-256
  `4a2cca439000a3a9c71810eb3d32e972f6b057bf0a65720601f07280554ecd45`)
- `outputs/figures/<tag>_gradcam_*.png` — four primary-layer3 error galleries plus rank-1
  presentation; no layer4 galleries
- `outputs/figures/*.png` — committed, including EDA `01..06`

`.gitignore` excludes `outputs/**`, then re-includes `outputs/figures/`,
`outputs/figures/**`, `outputs/metrics/`, `outputs/metrics/**`, `outputs/logs/`,
`outputs/submissions/`, and `outputs/**/.gitkeep`. Both a directory and its contents must
be re-included, because git cannot un-ignore a file whose parent is still excluded.
`outputs/checkpoints/` is deliberately absent from that list. Submission **CSV files**
remain ignored: `!outputs/submissions/` un-ignores only the directory, not
`pretrained_resnet18_submission.csv`.

## 10. Module dependency graph

```
utils.py        (no internal deps)
   ├── dataset.py   -> utils (IMAGE_EXTENSION)
   ├── split.py     (numpy/pandas only)
   ├── transforms.py(numpy/torch/PIL only)
   ├── normalization_stats.py -> utils (IMAGE_SIZE, IMAGE_CHANNELS, IMAGE_EXTENSION)
   ├── model.py     (torch; torchvision imported lazily for ResNet18)
   ├── metrics.py   (sklearn only)
   ├── trainer.py   (torch/numpy only)
   ├── error_analysis.py -> dataset, metrics, utils (matplotlib lazy in figure writers)
   ├── gradcam.py   (torch/numpy only)
   ├── predict.py   -> model, trainer, transforms, utils
   └── submission.py -> utils (IMAGE_EXTENSION)

scripts/train_baseline.py            -> dataset, metrics, model, split, trainer,
                                        transforms, utils
scripts/evaluate_baseline.py         -> dataset, metrics, model, split, trainer,
                                        transforms, utils
scripts/analyze_errors.py            -> error_analysis, metrics, model, split, trainer,
                                        transforms, utils
scripts/verify_error_analysis.py     -> error_analysis, metrics, utils (+ subprocess to
                                        evaluate_baseline.py / analyze_errors.py)
scripts/generate_gradcam.py          -> error_analysis, gradcam, model, split, trainer,
                                        transforms, utils
scripts/verify_gradcam.py            -> error_analysis, gradcam, model, split, trainer,
                                        transforms, utils (+ subprocess to
                                        generate_gradcam.py)
scripts/predict.py                   -> predict, trainer, utils
scripts/generate_submission.py       -> dataset, predict, submission, trainer,
                                        transforms, utils
scripts/verify_predict.py            -> error_analysis, model, predict, split, trainer,
                                        transforms, utils (+ subprocess to predict.py)
scripts/verify_data_pipeline.py      -> split, utils (+ dataset, transforms lazily)
scripts/verify_model.py              -> model, utils
scripts/verify_resnet18.py           -> model, trainer, utils (+ subprocess to
                                        train_baseline.py / evaluate_baseline.py)
scripts/verify_converged_training.py -> model, trainer, utils (+ subprocess to
                                        train_baseline.py)
scripts/make_split.py                -> split, utils
scripts/compute_normalization_stats.py -> normalization_stats, split, utils
scripts/verify_normalization_stats.py  -> normalization_stats, transforms, utils
```

No module in `src/` imports from `scripts/`. No circular dependencies.
`src/trainer.py` does not import `src/model.py`, so the loop primitives work with any
`nn.Module`.

## 11. Training infrastructure

Sections 6 and 8 describe the pipeline in order of execution. This section describes the
division of responsibility behind it, which is what keeps the single training entry point
usable across experiments.

### Trainer responsibilities

`src/trainer.py` provides loop primitives and checkpoint I/O, and holds **no experiment
policy**. It contains:

| Responsibility | Owned by | Notes |
|---|---|---|
| One training pass | `train_one_epoch` | Sample-weighted mean loss, so a smaller trailing batch does not skew it. Returns `{loss, n_samples, seconds}`. |
| One validation pass | `validate_one_epoch` | `@torch.no_grad()`. Applies `torch.sigmoid` once and returns `y_true`/`y_prob`, so the caller computes any metric without a second pass. |
| Device resolution | `resolve_device` | Falls back to CPU when CUDA is absent; raises when CUDA was explicitly requested and is unavailable. |
| Stop-condition bookkeeping | `EarlyStopping` | Counts epochs since the last record and answers when asked. Never touches the loop. |
| Checkpoint write / read | `save_checkpoint`, `load_checkpoint` | `state_dict`s and plain data only. |

Deliberately **not** in `trainer.py`: the learning-rate schedule, class weighting, and
mixed precision. The schedule belongs to an experiment's definition, and the other two
would change what a metric means, so neither arrives without an experiment behind it.
`trainer.py` does not import `src/model.py`, so the primitives work with any `nn.Module`.

Orchestration — config loading, seeding, dataset construction, the epoch loop, artifact
naming — lives in `scripts/train_baseline.py`.

### Scheduler integration

`build_scheduler(optimizer, scheduler_cfg, epochs)` lives in `scripts/train_baseline.py`,
not in `src/`:

- Returns `None` when the config block is absent or its `name` is `none`, `constant`, or
  empty. That is the constant-rate path the baseline ran.
- Builds `torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max,
  eta_min=eta_min)` for `name: cosine_annealing`.
- **Any other name raises `ValueError`.** Silently falling back to a constant rate would
  quietly turn a scheduled experiment into a rerun of the baseline.
- **`step_per` is validated, not merely recorded.** Any value other than `epoch` raises
  `ValueError`. The loop hard-codes one `scheduler.step()` per epoch, so a config saying
  anything else would describe a run that did not happen.
- `t_max` behaviour depends on whether the config states it, and the two cases differ:
  - **`t_max` present** (the current config, `t_max: 30`): the config wins. `--epochs`
    then only bounds the loop and does **not** retarget the schedule, so a 3-epoch smoke
    run walks the first three steps of the real 30-step cosine.
  - **`t_max` omitted**: it defaults to the effective epoch count, which is `--epochs`
    when that flag is given. In that case `--epochs` does set the schedule length.
- A mismatch between `t_max` and `epochs` prints a `NOTE` and continues: a smoke run
  legitimately stops early while keeping the real schedule, but a full run with a
  mismatched `t_max` is almost always a mistake.

Stepping convention, enforced by the loop in `train_baseline.py`:

1. `epoch_lr = optimizer.param_groups[0]["lr"]` is sampled **before** the first optimizer
   step of the epoch. This is the rate the epoch is actually trained at, and it is what
   lands in the history CSV and the checkpoint.
2. Train, validate, compute metrics, write history, maybe checkpoint.
3. `scheduler.step()` — once per epoch, **after** that epoch's validation pass.
4. Break if early stopping says so.

`optimizer.step()` therefore always precedes `scheduler.step()`; torch warns otherwise, and
`scripts/verify_converged_training.py` asserts the training subprocess emits no such
warning on stderr.

### Artifact guard

A finished experiment's artifacts are evidence; overwriting them by rerunning with a stale
tag would destroy the comparison this project exists to make. The guard therefore protects
the **complete set** a tag owns, not just its checkpoint:

| Path | Written by | Committed? |
|---|---|---|
| `outputs/checkpoints/<tag>_best.pt` | `train_baseline.py` | no, git-ignored |
| `outputs/metrics/<tag>_history.csv` | `train_baseline.py` | **yes** |
| `outputs/metrics/<tag>_summary.json` | `train_baseline.py` | **yes** |
| `outputs/metrics/<tag>_evaluation.json` | `evaluate_baseline.py` | **yes** |

Guarding the checkpoint alone was not sufficient, and the gap was the inverse of what it
looks like: the *unprotected* files were the committed ones. On a fresh clone the
checkpoint is absent by policy while all three metrics files are present, so a
checkpoint-only guard sees nothing to protect and a rerun silently overwrites the
committed evidence.

- **Without `--force`:** if *any* protected artifact exists, the script prints every
  conflicting path, returns exit code 1, and modifies nothing. The check runs before the
  split is loaded, before any Dataset, DataLoader, or model is constructed, and before
  CUDA is touched, so a refused run costs milliseconds and leaves the tree byte-identical.
- **With `--force`:** every existing protected artifact is listed and deleted before the
  run starts, including `<tag>_evaluation.json`. That one matters most: training never
  rewrites it, so a surviving evaluation JSON would pair the previous checkpoint's metrics
  with new weights. The script prints a reminder that the deterministic evaluation must be
  rerun afterwards.
- **Nothing is ever deleted without an explicit `--force`.**

Paths come from `ProjectPaths` via `protected_artifacts(paths, tag)`, which is the single
definition of the set; `verify_converged_training.py` asserts against that same function
rather than restating the list.

### Checkpoint lifecycle

1. **Guard.** See above; it covers the checkpoint along with the three metrics files.
2. **Write condition.** A checkpoint is written **only** on an epoch that sets a new best
   validation ROC-AUC — the same test early stopping uses.
3. **Overwrite semantics.** Each new best overwrites `<tag>_best.pt` in place. Only one
   file per experiment survives, and it always holds the best epoch. Different experiments
   never collide, because `<tag>` comes from `experiment.name`.
4. **Contents.** Section 14.
5. **Read path.** `load_checkpoint` with `weights_only=True`; `evaluate_baseline.py`
   rebuilds the architecture from the recorded kwargs and loads `strict=True`.

Checkpoints are never committed. `.gitignore` excludes `outputs/checkpoints/` deliberately,
and the policy must scale to large ResNet checkpoints.

### History CSV lifecycle

`outputs/metrics/<tag>_history.csv`, 16 columns, schema in section 6. Protected by the
artifact guard above, which is what lets the rewrite-every-epoch behaviour below be safe:
within a run the file is the run's own, and across runs the guard refuses.

- One row is appended in memory per epoch, and the **entire file is rewritten from
  scratch after every epoch**. A crashed or interrupted run therefore still leaves a
  complete, valid CSV for every epoch that finished.
- Float metrics are rounded to 6 decimal places for readability; `learning_rate` is
  written unrounded, and `train_seconds`/`val_seconds` to 2 places. The unrounded
  authoritative values live in the summary JSON and the checkpoint.
- `epochs_without_improvement` records the patience counter each epoch, so the stopping
  decision is auditable after the fact rather than only visible in the console log. It is
  `0` for every epoch when early stopping is disabled.
- The committed `baseline_cnn_history.csv` predates this column and has 15 columns.
- At the end of the run, `<tag>_summary.json` is written once with `best_val_roc_auc`,
  `best_epoch`, `epochs_run`, `epochs_allowed`, `stopped_early`, `early_stopping_state`,
  `total_seconds`, the full `run_config`, and the complete history.

## 12. Early stopping

Implemented by `EarlyStopping` in `src/trainer.py`. Contract, as built:

| Property | Value |
|---|---|
| Monitored quantity | **validation ROC-AUC**, passed in by the caller as `metrics.roc_auc` |
| Direction | **max** — higher is better, hard-coded |
| `patience` | **7** for the current experiment, from `training.early_stopping.patience` |
| Improvement test | **`value > self.best`** — strict, no tolerance |
| `min_delta` | **not implemented; the constructor accepts `patience` only** |
| NaN handling | NaN compares False against everything, so it counts as a bad epoch |
| Stop condition | `num_bad_epochs >= patience` |
| Reset | `num_bad_epochs` returns to 0 on any new best |
| Validation | `patience < 1` raises `ValueError` |
| State | `state()` returns `{patience, best, best_epoch, num_bad_epochs}` — plain data, safe inside a `weights_only` checkpoint |

`train_baseline.py` constructs it as `EarlyStopping(int(early_cfg["patience"]))` when
`training.early_stopping.enabled` is true, and passes `None` otherwise. The config's
`monitor` and `mode` keys are **declarative provenance, not switches**: the class
hard-codes higher-is-better and the script decides what to feed it. They record intent so
a reader of a saved run knows what was monitored.

### Checkpoint policy

The stopping test and the checkpoint test are **the same expression**:

```python
improved = (
    early_stopping.update(metrics.roc_auc, epoch)
    if early_stopping is not None
    else metrics.roc_auc > best_auc
)
if improved:
    save_checkpoint(...)
```

`EarlyStopping.update` returns True exactly when it records a new best, and that same
boolean gates the checkpoint write. Consequences, all of them intentional:

- Stopping and model selection can never disagree about what counts as progress.
- The run always ends holding the weights that produced `best`, so an early exit never
  discards a better model.
- Early stopping cannot change **which** weights are kept — only how many epochs are
  spent. That is what makes it safe to add mid-project without confounding model
  selection.
- With early stopping disabled the loop falls back to a direct `>` comparison against
  `best_auc`, which is the identical criterion. The baseline and the converged run
  therefore select checkpoints the same way.

### Proposed (Not Implemented): `min_delta = 1e-5`

**Status: discussed, NOT implemented, NOT part of Experiment 2.** No `min_delta` exists in
`src/trainer.py` or `configs/config.yaml`. This subsection records the proposal so it is
not lost; it does not describe current behaviour.

Why it was raised: with `cudnn.benchmark=True` the cuDNN autotuner picks a convolution
algorithm by timing, and mathematically equivalent algorithms disagree in the last few
floating-point digits. On the baseline checkpoint over the 44,005-patch validation split
that disagreement was **measured at about 3e-6 ROC-AUC**. An "improvement" of that size is
numerical jitter, not learning, yet under a strict `>` test it resets the patience counter
and can buy the run seven more epochs on a model that has actually stopped improving. A
`min_delta` of **1e-5** sits roughly three times above the measured noise floor while
staying far below any epoch-to-epoch gain worth keeping.

Why it was deferred rather than built:

1. It would **decouple the stopping test from the checkpoint test**. A gain larger than 0
   but smaller than `min_delta` would still be the best model seen, so either the
   checkpoint criterion moves with it — changing model selection, which is a much larger
   decision — or the two criteria diverge and the guarantee documented above is lost.
2. Introducing it would have changed the protocol in the middle of a controlled comparison
   against Experiment 1, which ran with no early stopping at all.
3. The right threshold should be chosen against measured epoch-to-epoch ROC-AUC deltas
   from a converged 30-epoch run.

### What Experiment 2 added to the question

Reason 3 has been answered. `converged_baseline_cnn_history.csv` supplies the deltas that
were missing: over the run's closing epochs the epoch-to-epoch ROC-AUC change was
approximately **2.9e-5 to 9.0e-5**, an order of magnitude above the proposed 1e-5 and an
order of magnitude above the ~3e-6 autotuner noise floor. **A `min_delta` of 1e-5 would
therefore not have stopped this run any earlier**, because every late improvement cleared
it comfortably.

Reasons 1 and 2 are untouched by that. Reason 2 no longer applies once Experiment 2 is
closed, but reason 1 is the substantive one: adopting `min_delta` still means deciding
whether the checkpoint criterion moves with it, and that is a model-selection change, not
a bookkeeping tweak.

**Status is unchanged: `min_delta` is NOT IMPLEMENTED**, and adoption stays deferred
pending that checkpoint-selection decision. Tracked in `docs/ROADMAP.md`.

## 13. Determinism policy

Training and evaluation run under deliberately **different** cuDNN settings. The split is
the single most important reproducibility decision in the repository.

| Phase | Flags | Set by |
|---|---|---|
| **Training** | `cudnn.benchmark = True`, `cudnn.deterministic` left False | `src.utils.set_seed(seed)` — the default `deterministic=False` path |
| **Evaluation** | `cudnn.deterministic = True`, `cudnn.benchmark = False` | `deterministic_cudnn()` in `src/utils.py` (shared with error analysis, Grad-CAM, and standalone inference) |

Common to both: seed **42** for `random`, `numpy`, `PYTHONHASHSEED`, torch CPU, and all
CUDA devices. `set_seed(..., deterministic=True)` additionally calls
`torch.use_deterministic_algorithms(True, warn_only=True)`; training does not use that
path.

### Why the separation exists

`cudnn.benchmark=True` lets the autotuner time several convolution algorithms for each
layer shape and keep the fastest. That is worth real wall-clock time across a full
training run: the baseline's 10 epochs took a measured **13.82 minutes** and the converged
run's 30 epochs a measured **57.08 minutes**. The converged run had been budgeted at
roughly 41 minutes, and that prediction failed; the cause was not measured, so none is
offered here. The price of the autotuner is that the winning algorithm depends on how
loaded the machine happened to be when the timing ran.

The cost of that price was **measured**, not assumed, on the committed baseline checkpoint
over the 44,005-patch validation split:

| Regime | ROC-AUC | tn | fp | fn | tp |
|---|---|---|---|---|---|
| `cudnn.deterministic=True` | 0.979271927 | 25,701 | 481 | 2,868 | 14,955 |
| `cudnn.benchmark=True`, alternative algorithm | 0.979268938 | 25,701 | 481 | 2,872 | 14,951 |

A gap of 3e-6 in ROC-AUC and 4 of 44,005 samples (0.009%), caused by 12 patches sitting
within 0.001 of the 0.5 threshold and **zero** within 0.0001. Within a single process,
repeated passes are bitwise identical (max |Δp| = 0.000e+00 over three passes in each
regime); across processes the result can land in either regime.

The resolution follows from what each phase is for:

- **Training** consumes the metric only to rank epochs. A 3e-6 wobble cannot change which
  epoch wins, so training keeps the speed.
- **Evaluation** produces the numbers that go into the README, the experiment log, and the
  presentation. A confusion matrix that shifts by 4 samples between runs of the same
  command is not reportable. Evaluation is cheap and runs once, so it gives up the
  autotuner. Verified byte-identical across three separate processes.

`deterministic_cudnn()` is a context manager that **saves both flags, sets them, and
restores them in a `finally`**, because these flags are process-wide and leaving them
mutated would silently change whatever runs next in the same interpreter.

Every run records the live flags: `run_config["determinism"]` stores `cudnn_benchmark` and
`cudnn_deterministic` as read from `torch.backends.cudnn` at assembly time, and
`<tag>_evaluation.json` records `"cudnn_deterministic": true`. A reader can therefore tell
from the artifact alone whether a number is the bitwise-reproducible one.

Honest limitation: because training keeps `benchmark=True`, **a re-run of the same
training command will not be bitwise identical.** Model selection is unaffected; the
claim being made is reproducibility of *reported* metrics from a *fixed* checkpoint, not
bitwise reproducibility of training.

## 14. Checkpoint contents

Written by `save_checkpoint` in `src/trainer.py`. Section 8 lists the payload; this section
records why each group of keys is there and what guarantees they support.

### Weights and optimiser state

`model_state_dict`, `optimizer_state_dict` (AdamW). A pickled `nn.Module` is never stored:
it embeds the defining module path, so it breaks the moment a class moves or is renamed,
and it executes arbitrary code on load.

### Scheduler state

`scheduler_state_dict` — `scheduler.state_dict()`, or **`None` when the run had no
scheduler**. Every checkpoint written by the current implementation carries the key, so
for those a reader never has to guess whether it is missing or the run genuinely had none.
Verified to round-trip under `weights_only=True`.

One legacy exception: `baseline_cnn_best.pt` was written before `save_checkpoint` grew its
`scheduler` argument, so that file **lacks the key entirely**. Read it with
`checkpoint.get("scheduler_state_dict")` rather than indexing. It is not being rewritten:
the checkpoint is committed evidence for Experiment 1, and regenerating it to add a `None`
would change its hash for no scientific gain.

### Configuration snapshot

`config` holds the entire `run_config` assembled at step 10 of the training pipeline: tag,
experiment name, epochs, batch size, num_workers, seed, threshold, learning rate, weight
decay, optimizer and loss names, the `scheduler` block (or `None`), the `early_stopping`
block (or `None`), the `model` block, `model_kwargs`, the whole `data` block, train and
validation sample counts, `trainable_parameters`, and `device`.

This is what makes a checkpoint self-describing. `evaluate_baseline.py` reads threshold,
batch size, worker count, normalisation, and architecture **from inside the checkpoint,
never from `configs/config.yaml`**, so re-evaluating an old run is not affected by the
config having moved on to the next experiment. `configs/config.yaml` describes one
experiment at a time; the checkpoint is the archive.

### Experiment metadata

`epoch` (the epoch that produced these weights), `val_roc_auc` (the selection metric at
that epoch), `seed`, `model_class` (`type(model).__name__`), `experiment` (the tag),
`model_kwargs` (explicit rebuild arguments), `initialization` (training-time weight
provenance, not rebuild kwargs), `metrics` (the full
`BinaryMetrics.to_dict()`), `learning_rate` (the rate that epoch was trained at), and
`early_stopping_state` (patience, best, best_epoch, num_bad_epochs — or `None`).

`model_kwargs` exists so a reader can reconstruct the architecture without parsing the
config block and without downloading pretrained weights. `initialization` records how
training started; `evaluate_baseline.py` ignores it when rebuilding.

### Determinism metadata

`torch_version`, stored as **`str(torch.__version__)`**. This matters: `torch.__version__`
is a `TorchVersion` instance, and storing it raw would force every future load to use
`weights_only=False`. The cuDNN flags live inside `config["determinism"]`.

### `weights_only=True` compatibility

Every value in the payload is a tensor or a plain Python type — no custom classes, no
`TorchVersion`, no numpy scalars, no `Path` objects. `load_checkpoint` therefore uses
`torch.load(..., weights_only=True)`, which restricts unpickling to safe types, and
`load_state_dict(..., strict=True)` refuses silently mismatched architectures.

Both constraints are project rules, not conveniences, and they are actively tested: the
smoke test asserts a full round trip, and the baseline checkpoint reloads with 0 missing
and 0 unexpected keys at 93,601 parameters.

## 15. Normalisation statistics

The input to Phase 4 / Experiment 3. Measured, versioned, and verified. A from-scratch
`BaselineCNN` was then trained on them (tag `dataset_normalized_baseline_cnn`). Canonical
deterministic ROC-AUC **0.9876085411262334**, delta **−4.499704190652487e-05** versus
Experiment 2. **No practically meaningful difference** under the preregistered ±0.0010
band. ImageNet normalisation remains the incumbent for that from-scratch protocol. After
Experiment 3 the project reference remained **0.9876535381681399**. Experiment 4 later
superseded it. This does not determine normalisation for ImageNet-pretrained ResNets.

### Measured values

Per-channel statistics on the `/255` scale, directly usable as `Normalize` arguments:

| Channel | Mean | Std (population, `ddof=0`) |
|---|---|---|
| R | 0.7024460239166962 | 0.2388996638676132 |
| G | 0.5461419992598114 | 0.28211615740727636 |
| B | 0.696436132758011 | 0.216240679534569 |

Scope: the **fixed training split only** — 176,020 images, 1,622,200,320 pixels per
channel. Recorded in `data/train_normalization_stats.json` (2,679 bytes, SHA-256
`dafd2c1a…3f061008`) and transcribed into `src/transforms.py` as
`HISTOPATHOLOGY_TRAIN_MEAN` / `HISTOPATHOLOGY_TRAIN_STD`, exposed as the preset
`histopathology_train`.

These are not the EDA figures. Phase 1 reported approximately R 0.7025, G 0.5463, B 0.6965
over all 220,025 images in `train/` and computed no per-channel standard deviation at all.
The numbers above are a different, narrower measurement and are the authoritative ones.

### Leakage control

Normalisation statistics are fitted parameters, so estimating them over the full dataset
would let validation pixels influence the transform applied during training. That is a
small, quiet leak that makes a validation score optimistic for reasons unrelated to the
model. The scan therefore:

- takes its ID list from `data/train_split.csv` and nothing else;
- never opens `data/val_split.csv`, not even to count rows;
- never touches the Kaggle `test/` directory;
- uses no labels.

Applying the frozen result to the **validation** transform as well is correct and is not
leakage: the estimator saw only training pixels, and applying an already-fixed transform to
held-out data is what deployment does.

### Why the artifact is committed

`.gitignore` re-includes `data/train_normalization_stats.json` beside
`split_metadata.json` and `dataset_manifest.json`. It is 2,679 bytes, it is an *input* to a
controlled experiment rather than a cache, and unlike the split CSVs it is not cheaply
regenerable — reproducing it costs a full scan of 176,020 images. Committing it also makes
the leakage claim auditable: the artifact records the scanned image count and the SHA-256
of the ID list it came from.

### Reproducibility of the measurement

Integer accumulation makes the result independent of chunk size, worker count, and arrival
order, and the artifact carries no timestamp, so an unchanged rescan produces a
byte-identical file. **Measured:** two full scans with different worker and chunk settings
produced byte-identical JSON. `scripts/verify_normalization_stats.py` additionally
re-derives the stored mean and std from `raw_channel_sums` and `raw_channel_squared_sums`
by two independent routes and requires bit-for-bit float equality, which detects a
hand-edited or truncated artifact without rescanning a single image.