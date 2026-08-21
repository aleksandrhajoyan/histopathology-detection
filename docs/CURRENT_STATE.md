# Current State

Operational memory. Written so another engineer — or the next chat — can continue without
re-deriving context. Every number here is measured or read directly from code and artifacts.

## 1. Git

- **Branch:** `master`
- **Remote:** none configured; nothing has ever been pushed.
- **Phase 3 implementation commit:** `934afcd2819faaa37a33ba9a564fe010755b7520`
  (`934afcd`) `Phase 3: Add converged baseline training controls`
- **Phase 3 results and documentation:** `d66e2f50bbdf13fdfd9dba7d945a589cc359e16f`
  (`d66e2f5`) `Phase 3: Record converged baseline results`
- **Phase 4 preparation:** committed by the revision that contains this file, subject
  `Phase 4: Prepare dataset-specific normalization experiment`. A file cannot record the
  hash of the commit that introduces it; run `git log -1 --oneline` for its SHA.

### What the Phase 4 preparation commit contains

Twelve files: `.gitignore`, `README.md`, `configs/config.yaml`,
`data/train_normalization_stats.json`, `docs/ARCHITECTURE.md`, `docs/CURRENT_STATE.md`
(this file), `docs/PRESENTATION_NOTES.md`, `docs/ROADMAP.md`,
`scripts/compute_normalization_stats.py`, `scripts/verify_normalization_stats.py`,
`src/normalization_stats.py`, `src/transforms.py`.

Phase 4 remains **NOT RUN**. No training, evaluation, or result artifact is in this commit.
`docs/EXPERIMENT_LOG.md` is unchanged. The full 30-epoch run still requires separate
approval.

**No experiment value other than `data.normalization` changed.** A key-by-key comparison of
`configs/config.yaml` against `d66e2f5` reports 2 values changed
(`experiment.name`, `data.normalization`), 35 identical, 0 keys added or removed.
- **Parents:** `731b05e` `docs: add project external memory`, itself on top of `1b6d482`
  `Phase 2: Data pipeline and baseline CNN`.
- Every commit from `1b6d482` onward carries an unrequested
  `Co-authored-by: Cursor <cursoragent@cursor.com>` trailer. It is injected by Cursor's
  git integration and **cannot be avoided by committing from the terminal**: a bare
  `git commit --cleanup=verbatim -m "<subject>"` still receives it, and the repository has
  no commit template, no `core.hooksPath`, no `trailer.*` or `commit.*` config, no `GIT_*`
  environment variables, and no active hooks. **Accepted as a tooling limitation** rather
  than amended, because rewriting history to strip it would buy nothing.

### What the two Phase 3 commits contain

`934afcd` — implementation, four files:

| File | Nature of change |
|---|---|
| `configs/config.yaml` | experiment block, scheduler block, early_stopping block, epochs 10 -> 30 |
| `scripts/train_baseline.py` | `build_scheduler`, early stopping wiring, per-epoch LR recording, `--force`, whole-artifact-set guard |
| `src/trainer.py` | `EarlyStopping` class, `scheduler` argument in `save_checkpoint` |
| `scripts/verify_converged_training.py` | new file; the smoke test |

The results commit — documentation, prose, and evidence, twelve files:

- `.cursorrules`, `README.md`, `docs/ARCHITECTURE.md`, `docs/CURRENT_STATE.md` (this
  file), `docs/EXPERIMENT_LOG.md`, `docs/PRESENTATION_NOTES.md`, `docs/ROADMAP.md`.
- The module docstring of `src/split.py` and one markdown cell of
  `notebooks/01_eda.ipynb`. Both carry the same cross-slide correction as the documents
  and are prose-only: `src/split.py` has no behaviour change, and the notebook diff
  touches nothing but the text of a single markdown cell — no code cells, no outputs, no
  metadata.
- The three Experiment 2 metrics artifacts:
  `outputs/metrics/converged_baseline_cnn_history.csv`,
  `outputs/metrics/converged_baseline_cnn_summary.json`,
  `outputs/metrics/converged_baseline_cnn_evaluation.json`.

`outputs/checkpoints/converged_baseline_cnn_best.pt` exists but is git-ignored by policy,
so it appears in neither commit and never in `git status`.

**No source or config change was made during the experiment**, and none of the changes made
after it altered an experiment value. `configs/config.yaml` and `scripts/train_baseline.py`
were edited again in a post-run review-correction pass — the artifact guard, `step_per`
validation, and comment corrections — but every hyperparameter, the model block, the data
block, the seed, and the scheduler and early-stopping values are byte-for-byte what
produced the run. Those corrections are unverified against a rerun; see section 9.

The committed baseline is intact: `baseline_cnn_best.pt` still hashes to
`8123effd…e44d64b` and no `baseline_cnn_*` metrics file was touched. All three
`converged_baseline_cnn_*` metrics files are also unmodified since the run produced them.

## 2. Current phase

**Phase 3 — Converged Baseline. Status: COMPLETE and committed.**

| Stage | Status |
|---|---|
| Implementation (scheduler, early stopping, checkpoint/history extensions) | **COMPLETE** |
| Pre-flight verification | **COMPLETE** — data pipeline 21/21, model checks all pass, raw data matches manifest |
| Full 30-epoch training run | **COMPLETE** — exit 0, 30 of 30 epochs |
| Deterministic evaluation | **COMPLETE** — byte-identical across two independent processes |
| Documentation | **COMPLETE** for Experiment 2 |
| Post-run review corrections | **APPLIED**, and the smoke test was rerun afterwards — see section 9 |
| Commit | **DONE** — `934afcd` (implementation) and `d66e2f5` (results) |

**Phase 4 — Dataset-specific normalisation. Status: IMPLEMENTED AND VERIFIED, NOT RUN.**

| Stage | Status |
|---|---|
| Train-only statistics measured | **COMPLETE** — 176,020 images, independently reproduced, byte-identical across two scans |
| Artifact versioned | **COMPLETE** — `.gitignore` re-includes `data/train_normalization_stats.json` |
| `histopathology_train` preset | **COMPLETE** — exact transcription, verified against the artifact |
| `configs/config.yaml` configured | **COMPLETE** — name + normalisation only |
| `scripts/verify_normalization_stats.py` | **COMPLETE** — 92 checks, 92 passed, exit 0 |
| `scripts/verify_data_pipeline.py` re-run | **COMPLETE** — 21 passed, 0 failed, 0 skipped, exit 0 |
| Subset smoke test | **COMPLETE** — approved, exit 0, artifacts inspected then deleted |
| Full training run | **NOT RUN** — requires explicit approval |
| Deterministic evaluation | **NOT RUN** |
| Commit | **DONE** — this revision, subject `Phase 4: Prepare dataset-specific normalization experiment` |

**There is no Phase 4 performance result.** No ROC-AUC, no loss, no confusion matrix, and
no prediction of one exists in this repository. `docs/EXPERIMENT_LOG.md` deliberately
contains no Experiment 3 section, because no section is written before the run that
produces it.

## 3. Current best result

**`converged_baseline_cnn`, epoch 30 — validation ROC-AUC 0.9876535381681399.**

This is now the reference every later experiment must beat. The previous reference,
`baseline_cnn` at 0.97927192701084, is superseded as a comparison target but remains a
valid record of what a 10-epoch constant-rate budget produces.

| Metric | `baseline_cnn` (ep 9/10) | `converged_baseline_cnn` (ep 30/30) |
|---|---|---|
| ROC-AUC | 0.97927192701084 | **0.9876535381681399** |
| val_loss | 0.192590 | 0.136952 |
| Accuracy | 0.923895 | 0.950983 |
| Precision | 0.968839 | 0.955725 |
| Recall | 0.839084 | 0.921674 |
| F1 | 0.899305 | 0.938391 |
| Confusion (tn/fp/fn/tp) | 25,701 / 481 / 2,868 / 14,955 | 25,421 / 761 / 1,396 / 16,427 |

Absolute improvement +0.0083816111572999 (+0.86% relative); about 40.4% of the remaining
gap to 1.0 closed. Both are deterministic re-evaluations at threshold 0.5 on the same
44,005 validation patches.

Run facts: 30 of 30 epochs, early stopping did **not** fire, best epoch was the **final**
epoch, 57.08 min, 744 MiB peak VRAM. H1 and H2 both **PASS**. Full record in
`docs/EXPERIMENT_LOG.md`.

## 4. Experiment 2 artifacts

| Path | Content | Git |
|---|---|---|
| `outputs/checkpoints/converged_baseline_cnn_best.pt` | best-ROC-AUC weights, 1,145,504 bytes, SHA-256 `bd683b125f43e17108e1460e859a7fa6845486267f6fede19f2a4b732cebfd6e` | ignored by policy |
| `outputs/metrics/converged_baseline_cnn_history.csv` | 30 rows x 16 columns | committed in `d66e2f5` |
| `outputs/metrics/converged_baseline_cnn_summary.json` | best metric, epochs run vs allowed, `stopped_early`, early-stopping state, full config, full history | committed in `d66e2f5` |
| `outputs/metrics/converged_baseline_cnn_evaluation.json` | canonical deterministic metrics, SHA-256 `33B93790F33465E8E534411B4F7A8E3B1FD5728F2054281A1EEB521115548D15` | committed in `d66e2f5` |

Checkpoint verification (measured): loads with `weights_only=True` and `strict=True`,
0 missing and 0 unexpected keys, 93,601 trainable parameters, all weights finite,
`torch_version` stored as the plain string `'2.11.0+cu128'`, scheduler state present
(`T_max=30`, `eta_min=1e-05`, `last_epoch=29`).

## 5. Protocol that produced the current best result

Unchanged from the locked Phase 3 protocol, confirmed by reading the config block recorded
inside the checkpoint:

- `BaselineCNN`, **93,601** trainable parameters, single raw logit, no sigmoid module
- Input **native 96x96** RGB; no crop to the central 32x32, no upscale to 224x224
- `ToTensor` with a fixed /255 divisor; **ImageNet** normalisation
- **D4** augmentation on train only (hflip 0.5, vflip 0.5, rot90); validation deterministic
- **AdamW**, peak LR **1e-3**, weight decay **1e-4**, batch size **64**, seed **42**
- **`BCEWithLogitsLoss`**, no class weights, no pretrained weights
- **`CosineAnnealingLR`**, `T_max=30`, `eta_min=1e-5`, stepped once per epoch after
  validation; max 30 epochs
- **`EarlyStopping(patience=7)`** on validation ROC-AUC, mode max
- Split **176,020 / 44,005**, stratified, seed 42
- Selection metric validation ROC-AUC; threshold **0.5**, untuned, reporting only
- Training `cudnn.benchmark=True`; evaluation inside `deterministic_cudnn()`
- Kaggle test set never touched

## 6. EarlyStopping configuration (as implemented — unchanged by the experiment)

Read directly from `src/trainer.py` and `configs/config.yaml`:

| Setting | Value | Source |
|---|---|---|
| `enabled` | `true` | `training.early_stopping.enabled` |
| `patience` | **7** | `training.early_stopping.patience` |
| `monitor` | **validation ROC-AUC** (`val_roc_auc`) | `training.early_stopping.monitor` |
| `mode` | **max** (higher is better) | `training.early_stopping.mode` |
| Improvement test | **strict: `value > best`** | `EarlyStopping.update` |
| `min_delta` | **NOT IMPLEMENTED — no such parameter exists** | `EarlyStopping.__init__(self, patience)` takes patience only |
| NaN handling | counts as a bad epoch (NaN compares False) | `EarlyStopping.update` |

`EarlyStopping` is constructed as `EarlyStopping(int(early_cfg["patience"]))`. The `monitor`
and `mode` keys are declarative provenance: the class hard-codes higher-is-better and the
script passes it `metrics.roc_auc`. They document intent and are not read as switches.

Why strict improvement: it is exactly the test the baseline already used to decide when to
write a checkpoint, so stopping and model selection can never disagree about what counts as
progress. The run always ends holding the weights that produced `best`.

**Measured in Experiment 2: early stopping never fired.** `stopped_early` is false, the
worst bad-epoch streak was 2 against patience 7, and the run used its full budget. Patience
7 therefore remains an **untested safety mechanism** in this project.

### Pending architectural improvement (PROPOSED, NOT IMPLEMENTED)

**`min_delta = 1e-5` on the early-stopping monitor.** Still not implemented, and it formed
no part of Experiment 2.

Rationale for the proposal: measured cross-process cuDNN autotuner jitter moves ROC-AUC by
about **3e-6** (Experiment 2 reproduced this at 3.9e-6 between its training-time and
deterministic ROC-AUC), so an "improvement" smaller than that is not a real gain. A
`min_delta` of 1e-5 sits above the measured noise floor.

Cost of the change, which is why it stays deferred: `min_delta` would decouple the stopping
test from the checkpoint test, so a run could stop while holding weights better than `best`
by less than `min_delta`. That coupling is currently a deliberate guarantee. Any
implementation must decide whether the checkpoint criterion moves with it.

**It can now be decided on evidence.** Experiment 2's history CSV supplies the
epoch-to-epoch ROC-AUC deltas that were missing before. The late-run deltas are
approximately 2.9e-5 to 9.0e-5, which is above 1e-5 — so a 1e-5 threshold would not have
stopped this run early. That observation is a starting point for the decision, not the
decision itself.

## 7. Phase 4 — configured, verified, awaiting approval

Phase 4 was chosen from the three options Phase 3 left open, and is now implemented. It is
`dataset_normalized_baseline_cnn`.

### Measured input

Train-split-only per-channel statistics — 176,020 images, 1,622,200,320 pixels per channel,
on the `/255` scale, from `data/train_normalization_stats.json` (SHA-256
`dafd2c1a…3f061008`):

| Channel | Mean | Std (population, `ddof=0`) |
|---|---|---|
| R | 0.7024460239166962 | 0.2388996638676132 |
| G | 0.5461419992598114 | 0.28211615740727636 |
| B | 0.696436132758011 | 0.216240679534569 |

Leakage controls, as recorded in the artifact: ids came from `data/train_split.csv` only;
`data/val_split.csv` was never opened; the Kaggle `test/` directory was never touched;
labels took no part. The frozen statistics are then applied to the train **and** the
validation transform, which is correct — the estimator saw no held-out pixel.

These are **not** the EDA figures (~0.7025 / 0.5463 / 0.6965 over all 220,025 images in
`train/`, no per-channel std). The table above is the authoritative measurement.

### The one variable

`data.normalization`: `imagenet` → `histopathology_train`. `experiment.name` also moves,
because it names the artifacts; it is metadata, not a scientific variable. Everything in
section 5 is otherwise unchanged and verified byte-for-byte against `d66e2f5`.

### Preregistered decision rule

Reference: **0.9876535381681399** (`converged_baseline_cnn`, deterministic re-evaluation).
`delta` = Phase 4 deterministic validation ROC-AUC − that number.

| Condition | Decision |
|---|---|
| `delta >= +0.0010` (ROC-AUC >= 0.9886535381681399) | practical improvement; adopt for future from-scratch runs |
| `abs(delta) < 0.0010` | no practically meaningful difference; retain ImageNet normalisation as the incumbent |
| `delta <= -0.0010` | practical degradation; reject |

The continuous delta is reported regardless of band. This is a **practical decision
threshold, not a significance test**: deterministic evaluation jitter (~3e-6) is far below
the band, but training-run variance has never been estimated in this project, and one seed
cannot establish statistical equivalence or a population-level causal effect. The result
speaks only about normalisation under this fixed protocol, and will **not** automatically
determine preprocessing for ImageNet-pretrained ResNets. Full statement in
`docs/ROADMAP.md`, Phase 4.

**No outcome is predicted.** Dataset-specific normalisation is not assumed to help.

### NEXT ACTION — approval required

Phase 4 preparation is committed. The subset smoke test was approved, run, inspected, and
cleaned up (section 9). Phase 4 itself remains **NOT RUN**.

The full 30-epoch run, followed by
`scripts/evaluate_baseline.py --tag dataset_normalized_baseline_cnn`, still requires
separate explicit approval.

No training may start without explicit approval.

## 8. Runtime surprise (MEASURED FACT + UNVERIFIED HYPOTHESIS)

**MEASURED:** the run took **57.08 min** (3,424.87 s) against a predicted ~41 min. Train
phase mean 86.3 s/epoch (min 57.09, max 151.60); validation phase mean 27.9 s/epoch. Peak
VRAM was flat at 744 MiB for all 30 epochs. The slowdown was **not** a smooth ramp: epochs
1-5 ran at 58-65 s, epoch 18 spiked to 145.87 s, epoch 19 recovered to 60.22 s, and from
epoch 23 onward it stayed at 136-152 s.

**UNVERIFIED HYPOTHESIS — must not be reported as fact:** something outside the training
graph reduced achievable throughput mid-run. Flat VRAM and an unchanged model make a
GPU-memory explanation unlikely, and the epoch-18-then-19 recovery is inconsistent with a
monotonic cause. Host-side data-loading contention and thermal behaviour are both
candidates; **neither was measured.** Diagnosing it needs per-phase timing plus GPU clock,
temperature, and host load instrumentation that this run did not collect.

**Practical consequence:** the old ~82.9 s/epoch figure is no longer a safe basis for
budgeting. Any future runtime estimate should be given as a range and re-measured, which
matters most for the transfer-learning phase.

## 9. What has been verified

Pre-flight, immediately before the run and against the exact working tree that produced it:

| Check | Result |
|---|---|
| Working tree matched the expected Phase 3 changes | 61/6, 177/24, 56/3 + 1 untracked script |
| No pre-existing `converged_baseline_cnn_*` artifacts | confirmed absent |
| `scripts/verify_data_pipeline.py` | **21 passed, 0 failed, 0 skipped**, exit 0 |
| `scripts/verify_model.py` | all checks passed, exit 0 |
| Split row counts | 176,020 / 44,005 confirmed |
| Raw dataset integrity vs `data/dataset_manifest.json` | matches |

Post-run:

| Check | Result |
|---|---|
| Training exit code | 0 |
| Checkpoint `weights_only=True` + `strict=True` | 0 missing, 0 unexpected, 93,601 params, all finite |
| Deterministic evaluation reproducibility | byte-identical JSON across 2 processes |
| Committed baseline checkpoint SHA-256 | `8123effd…e44d64b`, unchanged |
| `baseline_cnn_*` metrics files | unmodified in git |

Earlier smoke-test evidence, from the code as it stood when the run was launched: cosine
matches the closed form over all 30 steps to 1.084e-19; early stopping fires exactly at
patience and not before; the training subprocess emits no scheduler-ordering warning,
confirming `optimizer.step()` precedes `scheduler.step()`.

**Post-run review corrections — verified.** A review pass after the run edited
`configs/config.yaml`, `scripts/train_baseline.py`, `scripts/verify_converged_training.py`,
`src/split.py`, and the documents. No experiment value moved. What was checked afterwards,
without a GPU and without training:

| Check | Result |
|---|---|
| All edited Python compiles; no line exceeds 100 characters | pass |
| `configs/config.yaml` parses; every hyperparameter byte-identical to the run's | pass |
| `build_scheduler` dispatch: absent, empty, `none`, `constant` all yield `None` | pass |
| `build_scheduler` raises `ValueError` on an unknown name and on `step_per != epoch` | pass |
| Cosine keeps the config's explicit `t_max` when `--epochs` is shorter | pass |
| Artifact guard refuses on a history-only and on a summary-only conflict, with no checkpoint present | pass |
| Refused runs leave sentinel files byte-identical | pass |
| `--force` deletes the stale set and permits the run | pass |
| Guard refuses on the real `converged_baseline_cnn` and `baseline_cnn` tags, listing all four artifacts each, changing nothing | pass |
| Canonical metrics and both checkpoints unchanged by the pass | pass, SHA-256 compared before and after |

`scripts/verify_converged_training.py` was then rerun end to end against the edited code,
with approval, and **exit 0 on 62 of 62 checks**. Its 3-epoch subset run (4,000 train /
2,000 val) reached the GPU with the scheduler active and early stopping armed; the first
three recorded rates were 0.00100000, 0.00099729, 0.00098918 — the opening steps of the
real 30-step cosine rather than a compressed 3-step one; stderr was empty, so
`optimizer.step()` still precedes `scheduler.step()`; the checkpoint round-tripped under
`weights_only=True` and loaded `strict=True` with 93,601 finite parameters; peak VRAM was
828 MiB across 1.14 min. Both throwaway tags were removed and all canonical hashes were
re-compared unchanged afterwards. Those subset figures are plumbing evidence, not results.

### Phase 4 verification (this change set)

No image was scanned for statistics, no model was built, no checkpoint was loaded, and no
training ran. The only GPU touched is what the pre-existing data-pipeline check already
does.

| Check | Result |
|---|---|
| `scripts/verify_normalization_stats.py` | **92 passed, 0 failed**, exit 0 |
| — artifact is canonical (`partial: false`), 176,020 images, 1,622,200,320 pixels/channel | pass |
| — stored mean/std re-derived from the raw integer sums by two independent routes, bit-for-bit | pass |
| — artifact SHA-256 `dafd2c1a…3f061008` | pass |
| — `histopathology_train` matches the artifact exactly | pass |
| — `imagenet` and `unit` presets unchanged; default still `imagenet`; exactly 3 presets | pass |
| — train and validation builders resolve the same frozen preset | pass |
| — transform ordering and D4 policy unchanged; 8 orientations, lossless over 256 draws | pass |
| `scripts/verify_data_pipeline.py` | **21 passed, 0 failed, 0 skipped**, exit 0 |
| `git diff --check` | clean, exit 0 |
| All edited Python compiles; no line over 100 chars; no trailing whitespace | pass |
| Editor lint diagnostics on the edited Python files | none reported |
| `configs/config.yaml` key-by-key diff vs `d66e2f5` | 2 changed, 35 identical, 0 added/removed |

Deliberately **not** run at that stage: the full normalisation scan, subset or full
training, deterministic evaluation, and checkpoint loading.

### Phase 4 subset smoke test (approved, executed, cleaned up)

Tag `smoke_dataset_normalized`, 3 epochs on 4,000 train / 2,000 validation images,
`cuda:0`, **exit 0**, 1.77 min, **868 MiB peak reserved VRAM**. Plumbing evidence only.

| Check | Result |
|---|---|
| Exit code / epochs | 0, 3 of 3 |
| Recorded learning rates | 0.00100000, 0.00099729, 0.00098918 — the first three steps of the real 30-step cosine, not a compressed 3-step one |
| `T_max` / `eta_min` in the checkpoint | 30 / 1e-5, unchanged |
| Training subprocess stderr | **empty** — `optimizer.step()` still precedes `scheduler.step()` |
| Checkpoint under `weights_only=True`, strict rebuild | 0 missing, 0 unexpected, 93,601 trainable parameters |
| Weights and metrics finite | pass |
| `config.data.normalization` in the checkpoint | `histopathology_train` |
| Recorded preset resolved against the artifact | mean and std match bit for bit |
| History CSV | 3 rows, the expected 16 columns |
| Canonical artifacts (2 checkpoints, 6 metrics files, 3 data JSONs) | SHA-256 identical before and after |
| Cleanup | all three `smoke_dataset_normalized_*` files deleted; no evaluation JSON was produced; nothing matching that tag remains |

Its ROC-AUC (0.907073 on 2,000 images over 3 epochs) is **plumbing evidence, not a
result**, and must never be quoted as a Phase 4 measurement.

## 10. Risks and open questions

- **Attribution is impossible within Experiment 2.** Three variables moved together, so the
  result shows the combination helps. No claim is made that cosine annealing specifically
  caused the gain.
- **No hard ceiling was demonstrated.** The run reached 0.9876535381681399, the best epoch
  was the final epoch, and ROC-AUC was still rising, so no architecture ceiling was
  established. The learning rate had annealed to ~1.27% of peak, near `eta_min`, so the LR
  schedule was nearly exhausted; that does not establish how much additional performance a
  longer schedule could produce.
- **Extending `T_max` would be a NEW experiment**, not a continuation, and needs its own
  hypothesis and log entry.
- **Early stopping is still untested** in a run where it matters.
- **No slide/patient metadata exists.** Because that metadata is unavailable, the random
  patch split may produce an optimistic validation estimate and does not measure
  independent cross-slide generalisation, and the presentation must say so.
- **ImageNet normalisation on a from-scratch model remains an untested confound.** The
  train-only statistics have now been measured (0.7024 / 0.5461 / 0.6964 mean), and Phase 4
  is configured and verified to test them — but it **has not run**, so the confound is not
  yet retired and no claim about its size may be made.
- **Training-run variance has never been estimated.** No experiment in this project has
  been repeated at a second seed, so the run-to-run spread of validation ROC-AUC is
  unknown. This is the main limitation of the single-seed Phase 4 comparison and the reason
  its decision rule is explicitly practical rather than statistical.
- **The threshold is untuned.** The recall gain (0.839 -> 0.922) is a by-product of better
  ranking, not of a chosen operating point. Threshold selection is its own phase and must
  use validation only.
- **Shortcut-learning risk (HYPOTHESIS, untested):** the low-texture negative population
  found in EDA may permit a "blank background -> negative" shortcut. Deferred to error
  analysis.
- **Validation performance is not Kaggle test performance.** The test set has never been
  touched.

## 11. Known open items (non-blocking)

- `scripts/train_baseline.py` is generic but keeps its original name; renaming would churn
  the README.
- `scripts/evaluate_baseline.py` still defaults to `--tag baseline_cnn`, deliberately, so
  the reference stays one command away. Every other run needs an explicit `--tag`.
- `configs/config.yaml` now describes `dataset_normalized_baseline_cnn`, the unrun Phase 4
  experiment. The completed Phase 3 run remains fully described by its own committed
  artifacts and by git history, which is what makes the one-experiment-at-a-time rule safe.
- `configs/config.yaml`: `loader.pin_memory` and `loader.drop_last` are documented but not
  read; `data.image_size`, `data.channels`, `data.image_extension` are provenance only.
- `training.early_stopping.monitor` and `.mode` are declarative provenance, not switches.
- ruff/black/isort are configured in `pyproject.toml` but not installed.
- The history CSV's epoch-30 confusion matrix (25,424 / 758 / 1,400 / 16,423) differs by
  3-4 samples from the canonical deterministic evaluation (25,421 / 761 / 1,396 / 16,427).
  This is the documented autotuner effect, not a defect; quote the deterministic values.
- `docs/ROADMAP.md` is the authority on phase numbering.
