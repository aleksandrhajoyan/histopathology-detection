# Roadmap

Phases are ordered. Every phase carries exactly one status marker:

- **COMPLETED** — verified deliverables exist in the repository.
- **READY** — implemented and verified, not yet executed. No results exist.
- **NEXT** — the next piece of scientific work. Not started.
- **DEFERRED** — eligible on paper, explicitly not launched.
- **FUTURE** — objectives only. No results are recorded until measured.

This file is the authority on current numbering. The numbered headers below are the
canonical phase list. Threshold analysis is unnumbered FUTURE work pending an explicit
clinical error-cost objective. ResNet34 and EfficientNet-B0 are unnumbered
deferred/optional model work, not numbered phases.

---

## Phase 0 — Foundation — COMPLETED

- **Objective:** Establish a professional repository skeleton.
- **Commit:** `daa0377`.
- **Deliverables:** git initialised; `.gitignore`; `pyproject.toml`; directory structure;
  placeholder modules. All Phase 0 placeholders were later deleted or implemented.

## Phase 1 — EDA — COMPLETED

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

## Phase 2 — Data Pipeline + Baseline CNN — COMPLETED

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

## Phase 3 — Converged Baseline — COMPLETED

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
  generalisation. The 0.5 threshold remains untuned. ImageNet vs dataset-specific
  normalisation for this from-scratch protocol was later tested in Phase 4 / Experiment 3.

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

## Phase 4 — Dataset-Specific Normalization — COMPLETED

- **Tag:** `dataset_normalized_baseline_cnn` (Experiment 3 in `docs/EXPERIMENT_LOG.md`).
- **Objective:** Test whether normalising with the dataset's own channel statistics beats
  ImageNet statistics for a from-scratch `BaselineCNN` under the locked Phase 3 protocol.
- **Status: COMPLETE.** An interrupted one-epoch attempt after an external shutdown is
  non-canonical and excluded; the canonical result is the clean 30-epoch restart.

### Measured input (COMPLETE)

Per-channel statistics over the **fixed training split only** — 176,020 images,
1,622,200,320 pixels per channel, on the `/255` scale:

| Channel | Mean | Std (population, `ddof=0`) |
|---|---|---|
| R | 0.7024460239166962 | 0.2388996638676132 |
| G | 0.5461419992598114 | 0.28211615740727636 |
| B | 0.696436132758011 | 0.216240679534569 |

- **Artifact:** `data/train_normalization_stats.json`, SHA-256 `dafd2c1a…3f061008`.
- Validation images and the Kaggle test set took no part in the estimate.

### Locked protocol — one variable

`data.normalization`: `imagenet` → `histopathology_train`. Everything else was the Phase 3
protocol.

### Preregistered decision rule (preserved)

**Reference:** `converged_baseline_cnn` **0.9876535381681399**. `delta` = Phase 4
deterministic validation ROC-AUC minus that number.

| Outcome | Condition | Decision |
|---|---|---|
| Practical improvement | `delta >= +0.0010` | Adopt `histopathology_train` for future from-scratch runs |
| No practically meaningful difference | `abs(delta) < 0.0010` | Retain ImageNet as the incumbent |
| Practical degradation | `delta <= -0.0010` | Reject |

Practical threshold, not a significance test. Training-run variance unknown. One seed
cannot establish statistical equivalence or a population-level causal effect. Does not
determine preprocessing for ImageNet-pretrained ResNets.

### Measured result

Canonical deterministic validation ROC-AUC **0.9876085411262334** at epoch 30 of 30.
**delta = −4.499704190652487e-05**. **Decision: no practically meaningful difference.**
Dataset-specific normalisation did not meet the +0.0010 improvement threshold. **ImageNet
normalisation is retained as the incumbent.** After this experiment the project reference
remained **0.9876535381681399**. Experiment 4 later superseded it.

30 of 30 epochs; early stopping did not fire; best epoch was the **final** epoch, so no
hard architecture ceiling was established. Runtime **66.36 min**, peak reserved VRAM
**616 MiB** — measured facts; their difference from Phase 3 is **not** attributed to
normalisation.

Two deterministic evaluations produced byte-identical JSON (SHA-256 `446e106a…dafe296`).

This is not equivalence, not proof that normalisation never matters, and not proof that
ImageNet statistics are intrinsically better. Scope: this from-scratch baseline protocol
only.

## Phase 5 — Pretrained ResNet18 — COMPLETED

- **Objective:** Test whether one complete ImageNet-pretrained ResNet18 modelling system
  beats the converged from-scratch BaselineCNN on the fixed validation split.
- **Status: COMPLETED.** 30 of 30 epochs, exit 0, best epoch 27. Canonical deterministic
  validation ROC-AUC **0.9971155347841053**.
- **Tag:** `pretrained_resnet18`.
- **Scientific question:** system comparison, not component isolation. Architecture,
  ImageNet initialisation, peak LR, and `eta_min` moved together. The run cannot prove that
  pretraining alone, ResNet architecture alone, or the LR change alone caused any delta.
- **Locked protocol versus Experiment 2:**
  - Unchanged: split 176,020/44,005 seed 42; native 96x96; ImageNet normalisation; D4
    train augmentation; `BCEWithLogitsLoss`; AdamW; weight decay 1e-4; batch 64; seed 42;
    cosine `T_max=30` stepped per epoch; early stopping patience 7; FP32; no class
    weights; no AMP; unmodified torchvision stem.
  - Changed: torchvision ResNet18, `fc` -> `Linear(512, 1)` raw logit, no extra dropout;
    init `ResNet18_Weights.IMAGENET1K_V1` at train time only; peak LR 1e-4; `eta_min` 1e-6.
- **Measured result.** Reference: **0.9876535381681399**.
  `delta` = **+0.009461996615965362**.
  - Practical improvement: `delta >= +0.0010` -> **adopted as the new project reference**.
  Practical threshold, not a significance test. One seed. Training-run variance unknown.
- **Cost:** 73.62 min, 1,688 MiB peak reserved VRAM. Early stopping did not fire (worst
  streak 3).
- **Deliverables:** checkpoint (git-ignored), history, summary, evaluation JSON. Full
  record in `docs/EXPERIMENT_LOG.md` Experiment 4. Never compared against 0.97927192701084.

## Phase 6 — Error Analysis — COMPLETED

- **Objective:** Characterise what the current best model (`pretrained_resnet18`) gets
  wrong, not just how often.
- **Status: COMPLETED.** Canonical 44,005-patch analysis of epoch 27. Gate 0 PASS. Gate S
  same-shape replay PASS. Predictions CSV and error-summary JSON were byte-identical across
  two `--force` reruns. Evaluation, training, and checkpoint hashes were unchanged.
- **Target checkpoint:** `outputs/checkpoints/pretrained_resnet18_best.pt`, epoch 27.
  ROC-AUC **0.9971155347841053**. Confusion at untuned threshold 0.5:
  TN/FP/FN/TP **25698 / 484 / 398 / 17425**.
- **Scope (every conclusion):** descriptive analysis of the **same validation split used
  to select epoch 27**. It is not independent confirmation, not cross-slide evidence, not a
  significance test, not threshold tuning, not proof of shortcut learning, and not proof of
  spatial reliance.
- **Low-texture negatives:** 1,292 LT negatives (FP=3) vs 24,890 non-LT (FP=481). FP rates
  0.0023219814 vs 0.0193250301; risk ratio 0.1201541. Allowed wording: “Low-texture
  negatives were easier for this selected system on this split.” Immediate qualifier:
  this does not distinguish shortcut learning from correct recognition of genuinely easy
  empty-background negatives.
- **Low-texture positives:** 21 of 17,823 (FN=12, TP=9); FN rate 12/21 = 0.5714. Non-LT
  positives 17,802 (FN=386, TP=17,416); FN rate ≈ 0.02168. Descriptive FN risk ratio
  ≈ 26.35. “Low-texture positives were extremely rare but disproportionately difficult.”
  n=21 is very small; this was a descriptive follow-up to preregistered counts; it does
  not identify shortcut learning, unusual morphology, annotation effects, or context as
  the cause.
- **Near-threshold:** margin <0.0001: 0/0; <0.001: 4/1; <0.01: 21/10; <0.05: 114/57.
  “Most errors were not immediately adjacent to threshold 0.5.”
- **Centre/border:** FN vs TP and FP vs TN centre-minus-border distributions overlap and
  both cross zero. Coarse intensity/texture summaries provide no clear separable
  centre/border signature. Those summaries are not localization attribution.
- **Galleries:** four deterministic ranked prefixes only (confident FN, confident FP,
  boundary FN, boundary FP). No manual selection. No TP/TN “representative” gallery.
- **Artifacts:** `outputs/metrics/pretrained_resnet18_predictions.csv` SHA-256
  `5d3a2f1c…2394f4`; `outputs/metrics/pretrained_resnet18_error_summary.json` SHA-256
  `158ab4f7…142440`; 11 figures `outputs/figures/pretrained_resnet18_error_*.png`. No
  checkpoint modification.
- **Follow-on:** Phase 7 Grad-CAM Analysis, using these deterministic gallery IDs, is
  COMPLETE.

## Phase 7 — Grad-CAM Analysis — COMPLETED

- **Objective:** Descriptive positive-logit localization attribution on preregistered
  errors and controls of `pretrained_resnet18`. Not attention, segmentation, or causal
  proof.
- **Status: COMPLETED.** Canonical 128 samples × 2 layers. Implementation, canonical
  artifacts, and documentation are included in this Phase 7 record revision. No
  training. The checkpoint remains git-ignored by policy.
- **Target:** positive-class raw logit for every sample.
- **Primary layer:** `layer3[-1].conv2`, 6×6. **Sensitivity:** `layer4[-1].conv2`, 3×3.
  Layers are not combined.
- **Samples:** 16 each of confident/boundary FN, FP, TP, TN. 64 error IDs exactly
  matched the four Phase 6 `rank_gallery` prefixes; 64 TP/TN controls matched the
  preregistered margin/full-ID stable mergesort. Zero-CAMs were retained.
- **Replay:** original validation batch window, size 64 for every selected ID. Max logit
  delta 7.105e-15; max probability delta 5.960e-08.
- **Primary result (center-mass median [Q1, Q3] among nonzero maps; baseline 1/9 ≈ 0.1111):**
  confident FN 0.174 [0.119, 0.190]; boundary FN 0.095 [0.024, 0.148]; confident FP 0.045
  [0.010, 0.153] (1 zero); boundary FP 0.150 [0.084, 0.202]; confident TP 0.037 [0.020,
  0.104] (1 zero); boundary TP 0.115 [0.034, 0.198] (1 zero); confident TN 0.153 [0.101,
  0.172]; boundary TN 0.154 [0.083, 0.231]. Center peaks were uncommon.
- **Conclusion:** On the preregistered layer3 target, Grad-CAM did not reveal a single
  consistent pattern of positive-logit attribution concentration within the central 32×32
  region. Group distributions were broad and overlapping, and center peaks were uncommon.
  This descriptive result is layer-dependent and does not establish spatial reliance.
- **Sensitivity:** layer4 produced zero-CAMs for 13/16 confident FN and 16/16 confident TN.
  layer3 and layer4 must not be combined or treated as equivalent.
- **Presentation figure:** rank-1 of the four error groups only. It does not contain TP/TN
  controls. The four error-group gallery PNGs are primary `layer3[-1].conv2` overlays
  only; no layer4 galleries were generated.
- **Scope:** same validation split used for model selection. No patient/slide metadata.
  Not independent cross-slide evidence. Kaggle test unused.
- **Deliverables:** `src/gradcam.py`, `scripts/generate_gradcam.py`,
  `scripts/verify_gradcam.py`; metrics CSV and summary JSON; four primary-layer3 error
  galleries (no layer4 galleries);
  `outputs/figures/pretrained_resnet18_gradcam_presentation_rank1.png`. Full record:
  `docs/EXPERIMENT_LOG.md` Experiment 6.

## Phase 8 — Standalone Inference — COMPLETED

- **Objective:** The required standalone inference path: load a local saved checkpoint
  without retraining, accept one raw image, apply the checkpoint's validation
  preprocessing, and print a human-readable prediction and score under deterministic
  cuDNN.
- **Status: COMPLETED.** Implementation and documentation are included in this Phase 8
  record revision. No training. No new dependency. No config change. No metrics or
  figure artifact. The checkpoint remains git-ignored by policy. Production CLI writes
  no files. Kaggle test images were not read.
- **Deliverables:**
  - `src/predict.py` — side-effect-free library
  - `scripts/predict.py` — CLI
  - `scripts/verify_predict.py` — verification entry point
- **Canonical checkpoint:** `outputs/checkpoints/pretrained_resnet18_best.pt`, SHA-256
  `f388fdec7cfea69c05fd30b24b2164edb1a9d16cce1302776c3285a50f052dcf`. Model `resnet18`,
  epoch 27, 11,177,025 parameters, ImageNet normalisation, threshold 0.5 from the
  checkpoint (not claimed optimal).
- **Contract:** `weights_only=True`, architecture-only `build_model`, `strict=True`. No
  `apply_initialization`, no download, no YAML fallback. One `.tif` / `.tiff`, converted
  to RGB, decoded size exactly 96×96. No resize, crop, pad, or TTA. `model.eval()`,
  `torch.inference_mode()`, shared `deterministic_cudnn()`. Canonical batch size 1.
- **Verification: PASS.** Python compilation PASS. Gates A–G PASS. Canonical library
  device `cuda:0`. Batch-size-1 max |logit| delta vs locked Phase 6 CSV
  `0.0016756058`; max |probability| delta `4.2915344e-06` (sanity, not exact parity).
  Same-shape replay max logit delta `1.7763568e-15`; max probability delta
  `1.110223e-16`. Two independent CLI `--json` outputs byte-identical. CPU and CUDA CLI
  paths PASS. Malformed input/checkpoint failures PASS. Protected hashes unchanged.
- **Follow-on:** Phase 9 README Finalization is COMPLETE.

## Phase 9 — README Finalization — COMPLETED

- **Objective:** Bring the public README to submission quality.
- **Status: COMPLETED.** Implementation and documentation are included in this Phase 9
  record revision. No training. No new metric or figure artifact. The checkpoint remains
  git-ignored by policy.
- **Deliverable:** `README.md` rewritten as a self-contained portfolio page: problem and
  dataset, method, experiment progression, dedicated error analysis, Grad-CAM, standalone
  inference, fresh-clone reproducibility, installation, safe usage, and one Limitations
  section. Three committed figures are embedded. Length did not exceed the previous
  README. `docs/ROADMAP.md` and `docs/CURRENT_STATE.md` were updated with this record.
- **Follow-on:** Phase 10 Presentation Finalization is COMPLETE.

## Phase 10 — Presentation Finalization — COMPLETED

- **Objective:** 10 minutes plus 2 minutes Q&A, scheduled for **2 September**.
- **Status: COMPLETED.** Speaker-notes lock only. No slide deck file. No training. No new
  metric or figure artifact. The checkpoint remains git-ignored by policy.
- **Required pillars:** Problem & Data; Data Preprocessing; Baseline Model; Final
  Architecture; Results & Error Analysis.
- **Narrative arc:** baseline CNN -> identify limitations -> stronger architecture or
  transfer learning -> validate improvement -> analyse errors -> final model.
- **Deliverable:** `docs/PRESENTATION_NOTES.md` locked as the speaker script: 10 slides,
  Experiment 2 as confound-removal centre with time across slides 6–8, Grad-CAM ~45–60 s,
  no `_pending_` ResNet34/EfficientNet measurements, shortcut hypothesis not proven,
  out-of-scope items framed as not holes in the talk. `docs/ROADMAP.md`,
  `docs/CURRENT_STATE.md`, and the README project-state line were updated with this record.
- **Follow-on:** Kaggle submission generation for the frozen ResNet18 is COMPLETE
  (Experiment 8). Phase 11 Optional MLOps / Cleanup remains FUTURE (linters, tests).

## Phase 11 — Optional MLOps / Cleanup — FUTURE

- **Objective:** Only what submission requires beyond the frozen Kaggle CSV path.
- **Status:** deliberately deprioritised. Kaggle submission generation is **done**
  (`src/submission.py`, `scripts/generate_submission.py`, Experiment 8). Remaining
  candidates if needed: installing the already-configured ruff/black/isort; a minimal
  test suite.

## Deferred / optional model work

These are not numbered phases. They remain eligible only after an explicit new decision.

### ResNet34 comparison — DEFERRED

- **Objective:** Establish whether additional depth helps once ResNet18 is measured.
  Escalate only if ResNet18 shows a real gain and does not appear capacity-limited.
- **Status: DEFERRED.** Experiment 4 met the "real gain" criterion (delta +0.00946 vs
  0.9876535381681399). Capacity-limited is **not** established: best epoch was 27 of 30
  and late ROC-AUC was flat within ~2e-5 of 0.997115. Extra depth is currently less
  informative than the completed error analysis and Grad-CAM of the ResNet18 system. Do
  not launch without a new explicit decision.
- **If run, the comparison target is 0.9971155347841053**, not 0.9876535381681399.
- **Deliverables:** checkpoint, metrics, and a three-way table: baseline CNN vs ResNet18 vs
  ResNet34.

### EfficientNet-B0 — OPTIONAL / FUTURE

- **Objective:** A final architecture attempt if the ResNet results justify it.
- **Status:** explicitly optional. Skip if ResNet18/34 already answer the question, to keep
  the experiment count small and meaningful.

## Future threshold analysis

Unnumbered FUTURE work. Not approved. Not the next project phase.

- **Objective:** Move from the arbitrary 0.5 operating point to a justified one.
- **Status: FUTURE.** Threshold analysis remains unnumbered FUTURE work pending an
  explicit clinical error-cost objective. It is not started.
- **Constraint:** starts only after that objective is chosen. Thresholds are selected on
  validation only, **never** on test.
- **Near-threshold fact from Phase 6 (not a threshold-analysis result):** most errors
  were not immediately adjacent to threshold 0.5. That does **not** claim that threshold
  movement cannot help; larger threshold movements remain untested.
- **Deliverables:** ROC and precision-recall curves; F1-optimal and Youden thresholds; a
  stated operating point with its clinical rationale.
