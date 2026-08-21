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
    Scope: all 220,025 images in `train/`, one mean per image, **no per-channel std**. The
    authoritative statistics used by Phase 4 are a different, train-split-only
    measurement; see Phase 4 for the exact values.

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
    unrecognised name, or a `step_per` other than `epoch`, raises rather than silently
    training at a cadence nobody asked for.
  - `EarlyStopping` in `src/trainer.py` — patience-based, strict `value > best`, NaN
    counts as a bad epoch.
  - `scheduler_state_dict` in the checkpoint payload, always present, `None` when absent.
  - Per-epoch `learning_rate` and `epochs_without_improvement` in the history CSV.
  - An artifact guard covering the tag's whole set — checkpoint, history CSV, summary
    JSON, and evaluation JSON. It refuses before any data or model is touched, and only
    `--force` deletes. Guarding the checkpoint alone left the *committed* metrics
    unprotected on a fresh clone, where the checkpoint is absent by policy.
  - `scripts/verify_converged_training.py` — smoke test, exit 0.
- **Verification:** cosine matches the closed form over all 30 steps (max deviation
  1.084e-19); early stopping fires exactly at patience and not before; 3-epoch end-to-end
  run on `cuda:0` at 764 MiB peak; checkpoint round-trips under `weights_only=True`;
  training subprocess stderr empty, confirming `optimizer.step()` precedes
  `scheduler.step()`; committed baseline verified unchanged by hash and by exact metric
  match.
- **Amended after Experiment 2.** A review pass added the whole-artifact-set guard and the
  `step_per` validation, and extended the smoke test to cover scheduler dispatch and guard
  refusal. Those additions were checked on CPU without training; **the smoke test has not
  been rerun end to end since**, so the edited training path currently has no end-to-end
  evidence. Rerunning it is the next gate.

---

## Phase 3 — Converged Baseline training — COMPLETED

- **Objective:** Determine whether the baseline's 0.979271927 was set by the capacity of
  the 93,601-parameter network or merely by a 10-epoch budget at a constant learning rate.
  Its training loss was still falling when the budget ran out, so the number had never
  been shown to be a ceiling. Until this was settled, any later claim that a new
  architecture "beats the baseline" would have been confounded with training length.
- **Status:** **COMPLETE.** Executed 20-21 August 2026, 30 of 30 epochs, exit 0.
- **Tag:** `converged_baseline_cnn`.
- **What moved vs Experiment 1:** epochs 10 -> 30; constant 1e-3 -> cosine annealing
  1e-3 -> 1e-5 with `T_max=30`; no early stopping -> patience 7 on validation ROC-AUC.
  Everything else was held fixed.
- **Measured result: validation ROC-AUC 0.9876535381681399** at epoch 30, canonical from
  the deterministic re-evaluation. Against the committed baseline's 0.97927192701084 that
  is **+0.0083816111572999 absolute, +0.86% relative**, closing roughly 40.4% of the
  remaining gap to 1.0. Validation loss 0.136952, accuracy 0.950983, precision 0.955725,
  recall 0.921674, F1 0.938391. Confusion matrix 25,421 / 761 / 1,396 / 16,427 at
  threshold 0.5.
- **Hypotheses, both recorded before the run:**
  - **H1 — validation ROC-AUC >= 0.983: PASS.** Crossed at epoch 16 (0.983954), finished
    at 0.987650.
  - **H2 — population std of `val_loss` over the final five epochs < 0.010: PASS.**
    Measured 0.001166, against 0.022857 for Experiment 1 — a 19.6x reduction.
- **Actual cost:** 57.08 min (3,424.87 s), not the predicted ~41 min. Peak VRAM 744 MiB,
  flat across all epochs, which did match the prediction. The runtime overrun is recorded
  with its measurements in `docs/EXPERIMENT_LOG.md`; **its cause is UNVERIFIED** and must
  not be reported as thermal or host-side without instrumentation.
- **Delivered:** `converged_baseline_cnn_{best.pt, history.csv, summary.json,
  evaluation.json}`, and a fixed convergence protocol that later experiments reuse.
- **Conclusion:** 0.97927192701084 was **not** an established architecture-capacity ceiling
  for `BaselineCNN`. Architecture and data-related factors were held fixed while the
  combined training protocol changed, so the earlier figure depended on the original
  10-epoch constant-LR protocol. The effects of the additional epochs and of the cosine
  schedule cannot be separated, and early stopping was configured but did not fire. **The
  reference for every later comparison is now 0.9876535381681399.**

### Limitations of Phase 3 (must be carried forward)

- **Attribution between the three changed variables is impossible.** Epoch budget, cosine
  annealing, and early stopping moved together. The result shows the *combination* helps.
  It is **not** evidence that cosine annealing specifically caused the gain, and that
  claim must never be made from this experiment.
- **No hard ceiling was demonstrated.** The run reached 0.9876535381681399 and the best
  epoch was epoch 30 — the *final* epoch — with ROC-AUC still rising (0.987450, 0.987479,
  0.987560, 0.987650), so no architecture ceiling was established. The learning rate had
  annealed to about 1.27% of peak, near `eta_min`, so the LR schedule was nearly exhausted;
  that does not establish how much additional performance a longer schedule could produce.
- **Early stopping never fired** (`stopped_early: false`, worst streak 2 against patience
  7), so patience 7 remains an untested safety mechanism.
- `min_delta` is still **NOT implemented**; improvement is a strict `value > best`.
- Because patient/slide/WSI metadata is unavailable, the random patch split may produce an
  optimistic validation estimate and does not measure independent cross-slide
  generalisation. ImageNet normalisation remains an untested confound, and the 0.5
  threshold remains untuned.

### Follow-on candidates arising from Phase 3 — FUTURE, and separate from it

Neither is part of Phase 3, and neither may be described using Phase 3's numbers.

- **Longer schedule (`T_max` > 30) — a NEW experiment, not a continuation.** Motivated by
  the measured fact that the best epoch was the final epoch. It needs its own hypothesis,
  its own tag, and its own log entry, and its results must never be merged into
  Experiment 2's. Measured context for weighing its cost: Experiment 2's final four epochs
  gained a combined 2.0e-4 ROC-AUC. That is a measurement of this run, not a prediction of
  what a longer schedule would return.
- **`min_delta = 1e-5` decision.** Now answerable from evidence: Experiment 2's history
  supplies the epoch-to-epoch ROC-AUC deltas that were missing. Late-run deltas were
  approximately 2.9e-5 to 9.0e-5, above the proposed 1e-5, so this run would not have
  stopped early under it. Deciding also means deciding whether the checkpoint criterion
  moves with it, since the two tests are currently the same expression by design. See
  `docs/ARCHITECTURE.md` section 12.

---

## Phase 4 — Dataset-specific normalisation experiment — READY

**Implemented and verified. NOT RUN. No Phase 4 performance result exists anywhere in this
repository, and none may be quoted, estimated, or predicted until the run happens.**

- **Tag:** `dataset_normalized_baseline_cnn`.
- **Objective:** Test whether normalising with the dataset's own channel statistics beats
  ImageNet statistics for a model trained from scratch. Every result so far used ImageNet
  values, chosen to match the pretraining distribution of a backbone that has not been
  trained yet, so on a from-scratch network they are an untested confound.

### Measured input (COMPLETE)

Per-channel statistics over the **fixed training split only** — 176,020 images,
1,622,200,320 pixels per channel, on the `/255` scale:

| Channel | Mean | Std (population, `ddof=0`) |
|---|---|---|
| R | 0.7024460239166962 | 0.2388996638676132 |
| G | 0.5461419992598114 | 0.28211615740727636 |
| B | 0.696436132758011 | 0.216240679534569 |

- **Artifact:** `data/train_normalization_stats.json`, 2,679 bytes, SHA-256
  `dafd2c1a…3f061008`, now committed rather than ignored.
- **Leakage control:** the ID list came from `data/train_split.csv` alone;
  `data/val_split.csv` was never opened; the Kaggle `test/` directory was never touched;
  labels took no part. The frozen statistics are then applied to both the train and the
  validation transform, which is correct — the estimator saw no held-out pixel.
- **Reproducibility:** exact `uint64` accumulation plus rational arithmetic, so the result
  is independent of chunk size and worker count. Two full scans with different worker and
  chunk settings produced **byte-identical** JSON.
- These are **not** the Phase 1 EDA figures (~0.7025 / 0.5463 / 0.6965 over all 220,025
  images in `train/`, with no per-channel std). The table above is the authoritative
  measurement; the EDA numbers described a different image set.

### Locked protocol — one variable

`data.normalization`: `imagenet` → `histopathology_train`. `experiment.name` also changes,
because it names the artifacts; it is metadata, not a scientific variable. **Everything
else is byte-for-byte the Phase 3 protocol**, confirmed by a key-by-key diff of
`configs/config.yaml` against `d66e2f5`: 2 values changed, 35 identical, 0 keys added or
removed.

- `BaselineCNN`, 93,601 trainable parameters; native 96x96 RGB
- Split 176,020 / 44,005, stratified, seed 42
- D4 train augmentation (hflip 0.5, vflip 0.5, rot90); deterministic validation transform
- AdamW, peak LR 1e-3, weight decay 1e-4, batch size 64, seed 42
- `BCEWithLogitsLoss`; no class weighting; no pretrained weights
- `CosineAnnealingLR`, `T_max=30`, `eta_min=1e-5`, stepped once per epoch after validation
- Early stopping patience 7 on validation ROC-AUC; maximum 30 epochs
- Threshold 0.5, untuned, for reporting only; selection metric validation ROC-AUC

### Preregistered decision rule

**Reference:** `converged_baseline_cnn`, canonical deterministic validation ROC-AUC
**0.9876535381681399**. `delta` is the Phase 4 deterministic validation ROC-AUC minus that
number.

| Outcome | Condition | Decision |
|---|---|---|
| Practical improvement | `delta >= +0.0010`, i.e. ROC-AUC >= 0.9886535381681399 | Adopt `histopathology_train` for future from-scratch runs |
| No practically meaningful difference | `abs(delta) < 0.0010` | Retain ImageNet normalisation as the incumbent, for project continuity |
| Practical degradation | `delta <= -0.0010` | Reject; ImageNet normalisation stands |

**The continuous delta is reported in every case**, whichever band it falls in. The bands
decide what is *done*; they never replace the measurement.

What this rule is and is not:

- It is a **practical decision threshold, not a significance test.** No p-value, no
  confidence interval, and no equivalence bound is produced or implied.
- Deterministic evaluation jitter is about **3e-6** ROC-AUC (measured in Experiment 1 and
  reproduced at 3.9e-6 in Experiment 2), roughly 300x smaller than the 0.0010 band. So the
  band is not at risk from evaluation noise.
- **Training-run variance has not been estimated.** No seed replication has ever been run
  in this project, so how much of any observed delta is run-to-run variation is unknown.
- **One seed cannot establish statistical equivalence**, and cannot establish a
  population-level causal effect. A middle-band result means "no practically meaningful
  difference was detected under this protocol at this seed", never "the two are the same".
- The experiment tests **normalisation only, under this fixed protocol**, at this
  architecture, resolution, schedule, and split.
- The result **will not automatically determine preprocessing for ImageNet-pretrained
  ResNet models.** A pretrained encoder has its own reason to want the distribution it was
  trained on, so Phase 5 must decide separately. The two phases may legitimately want
  different answers.

No prediction of the outcome is recorded. Dataset-specific normalisation is **not** assumed
to help.

### Implementation status

| Item | Status |
|---|---|
| `src/normalization_stats.py`, exact accumulator | implemented |
| `scripts/compute_normalization_stats.py`, train-only scan | implemented; canonical scan **done** |
| `data/train_normalization_stats.json` | measured, independently reproduced, now versioned |
| `histopathology_train` preset in `src/transforms.py` | implemented |
| `configs/config.yaml` | configured: name + normalisation only |
| `scripts/verify_normalization_stats.py` | **92 checks, 92 passed, exit 0** |
| `scripts/verify_data_pipeline.py` | **21 passed, 0 failed, 0 skipped**, exit 0 |
| Subset smoke test | **COMPLETE** — exit 0, 3 epochs, 868 MiB, clean stderr, artifacts deleted |
| Training run | **NOT RUN** — needs explicit approval |
| Deterministic evaluation | **NOT RUN** |

- **Deliverables when it runs:** one checkpoint, `dataset_normalized_baseline_cnn_*`
  history / summary / evaluation artifacts, and a comparison against **0.9876535381681399**
  under an otherwise identical protocol, categorised by the bands above.

## Phase 5 — Transfer learning: ResNet18 — FUTURE

- **Objective:** Test whether ImageNet-pretrained features beat from-scratch training on
  96x96 histopathology patches.
- **Open questions to resolve first:** input resolution (native 96x96 vs upscaling, which
  costs roughly 5.4x compute per image at 224x224); normalisation (ImageNet vs measured
  dataset statistics); freeze-then-finetune vs full finetuning.
- **Normalisation is a separate decision here.** Phase 4's result applies to from-scratch
  training and does **not** transfer automatically: a pretrained encoder has its own reason
  to want the distribution it was trained on. Whatever Phase 4 measures, this phase decides
  again, and the choice must be declared rather than inherited.
- **Constraint:** 7.96 GiB VRAM and 16 GB RAM. Batch size may need reducing.
- **Deliverables:** checkpoint, metrics, and a comparison table against the converged
  baseline (**ROC-AUC 0.9876535381681399**) under the same convergence protocol. That
  figure, not 0.97927192701084, is the number to beat.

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
- **Status:** PARTIAL — a factual README exists; it must be updated as each experiment
  produces results.
- **Current state:** the README already carries Experiment 2 — the converged baseline
  result, the comparison table, the cost figures, and the caveats. Those edits are
  uncommitted. What remains is whatever later experiments add.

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
