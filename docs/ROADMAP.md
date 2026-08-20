# Roadmap

Phases are ordered. Every phase carries exactly one status marker:

- **COMPLETED** — verified deliverables exist in the repository.
- **READY** — implemented and verified, not yet executed. No results exist.
- **FUTURE** — objectives only. No results are recorded until measured.

Phase numbers were resequenced in this revision to insert the normalisation experiment and
to place threshold tuning before error analysis. This file is the authority on current
numbering.

---

## Phase 0 — Project scaffolding — COMPLETED

- **Objective:** Establish a professional repository skeleton.
- **Commit:** `daa0377`.
- **Deliverables:** git initialised; `.gitignore`; `pyproject.toml`; directory structure;
  placeholder modules. All Phase 0 placeholders were later deleted or implemented.

## Phase 1 — Exploratory data analysis — COMPLETED

- **Objective:** Establish verified facts about the dataset before any modelling.
- **Deliverables:**
  - `notebooks/01_eda.ipynb`
  - `outputs/figures/01..06*.png`
  - `data/dataset_manifest.json` (file counts + SHA-256 of the label files)
  - `src/eda_utils.py`
- **Verified findings:**
  - 220,025 train / 57,458 test images; all 277,483 decode without error.
  - Every image 96x96 RGB uint8 TIFF.
  - Class balance 130,908 negative / 89,117 positive (59.50% / 40.50%), ratio ~1.469:1.
  - No byte-identical, pixel-identical, or cross-split duplicates.
  - IDs are 40-character lowercase hex. No patient/slide/WSI metadata exists.
  - Positives are globally darker than negatives (mean intensity 160.07 vs 167.48).
  - Negatives contain a low-texture population (pixel std 0-20) that positives lack.
  - Centre and border statistics are similar within each class, so signal is not confined
    to the labelled central 32x32 region.
  - Dataset channel means ~ R 0.7025, G 0.5463, B 0.6965 — far from ImageNet statistics.

## Phase 2 — Data pipeline, baseline CNN, and infrastructure — COMPLETED

- **Objective:** A verified, reproducible pipeline and a reference model.
- **Commit:** `1b6d482`.
- **Deliverables:**
  - Deterministic stratified split: 176,020 / 44,005, seed 42 (`data/split_metadata.json`).
  - `src/`: `utils, split, dataset, transforms, model, metrics, trainer, eda_utils`.
  - `scripts/`: `make_split, verify_data_pipeline, verify_model, train_baseline,
    evaluate_baseline`.
  - Baseline CNN, 93,601 parameters, trained 10 epochs.
  - `outputs/metrics/baseline_cnn_{history.csv, summary.json, evaluation.json}`.
  - `outputs/checkpoints/baseline_cnn_best.pt` (not committed, by policy).
- **Verification:** data pipeline 21/21; model checks all pass; full training run
  completed; checkpoint round-trip confirmed.
- **Headline result:** validation ROC-AUC 0.97927192701084 at epoch 9 of 10.

## Hygiene / reproducibility checkpoint — COMPLETED

- **Objective:** Make the repository internally consistent and its reported numbers exactly
  reproducible before building on them.
- **Status:** folded into commit `1b6d482`.
- **Deliverables and fixes:**
  - Fixed `.gitignore` so metrics tables and figures became committable; git cannot
    un-ignore a file whose parent directory is still excluded.
  - Fixed a crash in `evaluate_baseline.py` on relative `--checkpoint` paths.
  - Corrected two docstrings that falsely claimed torchvision and scikit-learn were not
    dependencies.
  - Removed the dead `paths:` block and duplicate `batch_size` from `config.yaml`.
  - Deleted six Phase 0 placeholders and the unused `models/` directory.
  - Wrote a factual `README.md` (was an empty heading skeleton).
  - **Diagnosed a real reproducibility defect:** with `cudnn.benchmark=True`, cuDNN's
    autotuner selects a convolution algorithm by timing, and different selections disagree
    in the last few floating-point digits. Measured: ROC-AUC 0.979271927 (deterministic)
    vs 0.979268938 (an autotuned alternative), moving 4 of 44,005 samples across the 0.5
    threshold, because 12 patches sit within 0.001 of it and none within 0.0001. Results
    are bitwise stable within a process but can differ across processes.
  - **Fix:** evaluation now pins `cudnn.deterministic=True, benchmark=False` through a
    save/restore context manager. Training is unchanged and keeps `benchmark=True`.
    Verified byte-identical evaluation output across three separate processes.

## Git checkpoint `1b6d482` — COMPLETED

- **Commit:** `1b6d4825ddf8b091448a4a0943da0e1312cbaac0` (`1b6d482`), branch `master`.
- **Message:** `Phase 2: Data pipeline and baseline CNN`
- **Scope:** 36 files, 5,207 insertions, 126 deletions. Working tree clean afterwards.
- **Note:** git appended a `Co-authored-by: Cursor` trailer that was not part of the
  requested message. Unpushed; amendable if undesired.

## Converged Baseline implementation — COMPLETED

- **Objective:** Build and verify the machinery Experiment 2 needs, without running it.
- **Status:** implemented and verified; **uncommitted**.
- **Deliverables:**
  - `build_scheduler` in `scripts/train_baseline.py` — cosine annealing or none; an
    unrecognised name raises rather than silently training at a constant rate.
  - `EarlyStopping` in `src/trainer.py` — patience-based, strict `value > best`, NaN
    counts as a bad epoch.
  - `scheduler_state_dict` in the checkpoint payload, always present, `None` when absent.
  - Per-epoch `learning_rate` and `epochs_without_improvement` in the history CSV.
  - `--force` guard against overwriting an existing experiment's checkpoint.
  - `scripts/verify_converged_training.py` — smoke test, exit 0.
- **Verification:** cosine matches the closed form over all 30 steps (max deviation
  1.084e-19); early stopping fires exactly at patience and not before; 3-epoch end-to-end
  run on `cuda:0` at 764 MiB peak; checkpoint round-trips under `weights_only=True`;
  training subprocess stderr empty, confirming `optimizer.step()` precedes
  `scheduler.step()`; committed baseline verified unchanged by hash and by exact metric
  match.

---

## Phase 3 — Converged Baseline training — READY

- **Objective:** Determine whether the baseline's 0.979271927 was set by the capacity of
  the 93,601-parameter network or merely by a 10-epoch budget at a constant learning rate.
  Its training loss was still falling when the budget ran out, so the number has never
  been shown to be a ceiling. Until this is settled, any later claim that a new
  architecture "beats the baseline" is confounded with training length.
- **Status:** **READY TO RUN. NOT EXECUTED. No results exist.** Launch requires explicit
  user approval.
- **Tag:** `converged_baseline_cnn`.
- **What moves vs Experiment 1:** epochs 10 -> 30; constant 1e-3 -> cosine annealing
  1e-3 -> 1e-5 with `T_max=30`; no early stopping -> patience 7 on validation ROC-AUC.
  Everything else is held fixed.
- **Deliverables:** `converged_baseline_cnn_{best.pt, history.csv, summary.json,
  evaluation.json}`; a decision on whether capacity is the binding constraint; a fixed
  convergence protocol reused by every later experiment.
- **Estimated cost:** ~41 minutes (30 x 82.9 s measured per-epoch), possibly less if early
  stopping fires. ~760 MiB peak VRAM.
- **Hypotheses recorded in advance:** H1 — validation ROC-AUC >= 0.983. H2 — std of
  `val_loss` over the final five epochs < 0.010, versus a measured 0.023 in Experiment 1.

### TODO after Phase 3

- **Evaluate whether EarlyStopping should use `min_delta = 1e-5` after Experiment 2.**
  Currently improvement is a strict `value > best` with no tolerance, so a jitter-sized
  gain — measured cuDNN autotuner noise is about 3e-6 ROC-AUC — resets the patience
  counter. Decide against Experiment 2's measured epoch-to-epoch ROC-AUC deltas, and
  decide at the same time whether the checkpoint criterion moves with it, since the two
  tests are currently the same expression by design. See `docs/ARCHITECTURE.md` section 12.
- Record measured per-epoch cost at 30 epochs, replacing the extrapolated ~41 minute
  estimate.
- Confirm whether early stopping fired, and report `epochs_run` vs `epochs_allowed`.

---

## Phase 4 — Dataset-specific normalisation experiment — FUTURE

- **Objective:** Test whether normalising with the dataset's own channel statistics beats
  ImageNet statistics for a from-scratch model. EDA measured dataset channel means at
  approximately R 0.7025, G 0.5463, B 0.6965, far from ImageNet's 0.485/0.456/0.406. Every
  result so far used ImageNet statistics, which is an untested confound.
- **Design:** one variable moves — `data.normalization` — against the Phase 3 protocol.
  `src/transforms.py` already resolves presets through `resolve_normalization`, so this
  needs a preset, not a pipeline change.
- **Open question:** whether to run it before transfer learning (it would clarify the
  from-scratch story) or after (ImageNet statistics are the natural choice for pretrained
  backbones, so the two phases may want different answers).
- **Deliverables:** one checkpoint, metrics, and a comparison against the converged
  baseline under an otherwise identical protocol.

## Phase 5 — Transfer learning: ResNet18 — FUTURE

- **Objective:** Test whether ImageNet-pretrained features beat from-scratch training on
  96x96 histopathology patches.
- **Open questions to resolve first:** input resolution (native 96x96 vs upscaling, which
  costs roughly 5.4x compute per image at 224x224); normalisation (ImageNet vs measured
  dataset statistics); freeze-then-finetune vs full finetuning.
- **Constraint:** 7.96 GiB VRAM and 16 GB RAM. Batch size may need reducing.
- **Deliverables:** checkpoint, metrics, and a comparison table against the converged
  baseline under the same convergence protocol.

## Phase 6 — ResNet34 comparison — FUTURE

- **Objective:** Establish whether additional depth helps once ResNet18 is measured.
  Escalate only if ResNet18 shows a real gain and does not appear capacity-limited.
- **Deliverables:** checkpoint, metrics, and a three-way table: baseline CNN vs ResNet18 vs
  ResNet34.

## Phase 7 — EfficientNet-B0 (OPTIONAL) — FUTURE

- **Objective:** A final architecture attempt if the ResNet results justify it.
- **Status:** explicitly optional. Skip if ResNet18/34 already answer the question, to keep
  the experiment count small and meaningful.

## Phase 8 — Threshold tuning experiment — FUTURE

- **Objective:** Move from the arbitrary 0.5 operating point to a justified one. The
  baseline at 0.5 predicts positive for 35.08% of patches against a true rate of 40.50%,
  trading recall for precision.
- **Deliverables:** ROC and precision-recall curves; F1-optimal and Youden thresholds; a
  stated operating point with its clinical rationale.
- **Constraint:** thresholds are selected on validation only, **never** on test.

## Phase 9 — Error analysis — FUTURE

- **Objective:** Characterise what the best model gets wrong, not just how often.
- **Planned analyses:** false positives vs false negatives by pixel statistics; whether
  errors concentrate in the low-texture negative population identified in EDA; whether the
  model exploits "low texture -> negative" as a shortcut (HYPOTHESIS, untested);
  confidence distribution of errors; hardest examples by margin.
- **Deliverables:** figures, a written analysis, and a presentation section.

## Phase 10 — Grad-CAM — FUTURE

- **Objective:** Visual evidence of where the network attends, and specifically whether
  attention falls inside the labelled central 32x32 region.
- **Note:** EDA found signal spread across the whole patch, so attention outside the centre
  would not by itself indicate a defect.
- **Deliverables:** Grad-CAM overlays for true positives, false positives, and false
  negatives; presentation figures.

## Phase 11 — Standalone inference (`src/predict.py`) — FUTURE

- **Objective:** The required standalone inference path.
- **Status:** file exists as a placeholder and is deliberately retained.
- **Requirements:** load saved weights without retraining; accept a raw image; apply
  exactly the same preprocessing as validation; output a human-readable prediction and
  confidence; run under deterministic cuDNN.

## Phase 12 — README finalisation — FUTURE

- **Objective:** Bring the public README to submission quality.
- **Status:** PARTIAL — a factual README exists and is committed; it must be updated as
  each experiment produces results.
- **Known staleness:** the Status section still lists the converged baseline as not
  implemented; the code now exists but has produced no result.

## Phase 13 — Presentation — FUTURE

- **Objective:** 10 minutes plus 2 minutes Q&A, scheduled for **2 September**.
- **Required pillars:** Problem & Data; Data Preprocessing; Baseline Model; Final
  Architecture; Results & Error Analysis.
- **Narrative arc:** baseline CNN -> identify limitations -> stronger architecture or
  transfer learning -> validate improvement -> analyse errors -> final model.
- **Working notes:** `docs/PRESENTATION_NOTES.md`, organised slide by slide.

## Phase 14 — MLOps cleanup (OPTIONAL) — FUTURE

- **Objective:** Only what submission requires.
- **Status:** deliberately deprioritised.
- **Candidates if needed:** Kaggle submission generation into `outputs/submissions/`;
  installing the already-configured ruff/black/isort; a minimal test suite.
