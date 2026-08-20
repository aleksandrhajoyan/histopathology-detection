# Current State

Operational memory. Written so another engineer — or the next chat — can continue without
re-deriving context. Every number here is measured or read directly from code.

## 1. Git

- **Branch:** `master`
- **HEAD:** `1b6d4825ddf8b091448a4a0943da0e1312cbaac0` (`1b6d482`)
- **Message:** `Phase 2: Data pipeline and baseline CNN`
- **Parent:** `daa0377 Phase 0: Initialize project structure`
- **Remote:** none configured
- **Nothing is staged.**
- The `1b6d482` commit carries an unrequested `Co-authored-by: Cursor` trailer. Unpushed,
  therefore still amendable if that is wanted.

### Working tree status (`git status --porcelain`)

```
 M configs/config.yaml
 M scripts/train_baseline.py
 M src/trainer.py
?? .cursorrules
?? docs/
?? scripts/verify_converged_training.py
```

Tracked modifications, from `git diff --numstat`:

| File | Insertions | Deletions | Nature of change |
|---|---|---|---|
| `configs/config.yaml` | 61 | 6 | experiment block, scheduler block, early_stopping block, epochs 10 -> 30 |
| `scripts/train_baseline.py` | 177 | 24 | `build_scheduler`, early stopping wiring, per-epoch LR recording, `--force` |
| `src/trainer.py` | 56 | 3 | `EarlyStopping` class, `scheduler` argument in `save_checkpoint` |
| **Total** | **294** | **33** | |

Untracked and not yet committed: `.cursorrules`, the entire `docs/` directory, and
`scripts/verify_converged_training.py`.

No committed baseline artifact was touched. `git diff` on the three
`outputs/metrics/baseline_cnn_*` files is empty and the baseline checkpoint SHA-256 is
unchanged.

## 2. Current phase

**Phase 3 — Converged Baseline. Status: READY TO RUN.**

Phase 2 is complete and committed. The converged-baseline experiment is implemented and
verified but **has not been executed**. No result for it exists anywhere in the repository.

## 3. Current experiment

**Name / artifact tag:** `converged_baseline_cnn`, defined in `configs/config.yaml`.

Tests whether the baseline's validation ROC-AUC of 0.97927192701084 was limited by the
10-epoch constant-learning-rate budget rather than by the capacity of the
93,601-parameter network. Its training loss was still falling when the budget ran out, so
the number has never been shown to be a ceiling. Until this is settled, any later claim
that a new architecture "beats the baseline" is confounded with training length.

Exactly three variables change from `baseline_cnn`:

| Variable | baseline_cnn | converged_baseline_cnn |
|---|---|---|
| Max epochs | 10 | 30 |
| LR schedule | constant 1e-3 | cosine annealing 1e-3 -> 1e-5, `T_max=30` |
| Early stopping | none | patience 7 on validation ROC-AUC |

## 4. Implementation status

| Component | Status | Evidence |
|---|---|---|
| Cosine annealing scheduler | **IMPLEMENTED** | `build_scheduler` in `scripts/train_baseline.py`; `CosineAnnealingLR(T_max=30, eta_min=1e-5)` |
| Early stopping | **IMPLEMENTED** | `EarlyStopping` in `src/trainer.py`; wired in `train_baseline.py` |
| Scheduler state in checkpoints | **IMPLEMENTED** | `scheduler_state_dict` key, always present, `None` when no scheduler |
| Per-epoch LR recording | **IMPLEMENTED** | `learning_rate` column, sampled before the first optimizer step |
| Smoke test | **PASSED** | `scripts/verify_converged_training.py`, exit 0 |
| Full 30-epoch training run | **NOT STARTED** | no `converged_baseline_cnn_*` artifact exists |

## 5. Locked experiment protocol

Locked for the duration of Phase 3. Changing any of these invalidates the comparison with
Experiment 1.

- `src/model.py` — `BaselineCNN`, **93,601** trainable parameters, single raw logit, no
  sigmoid module
- `src/dataset.py`, `src/transforms.py` — the verified data pipeline (21/21 checks)
- Normalisation: **ImageNet** (0.485,0.456,0.406) / (0.229,0.224,0.225). Do NOT switch to
  the measured dataset statistics in this phase; that is its own experiment.
- Augmentation: **D4 only** — hflip p=0.5, vflip p=0.5, rot90. Validation deterministic,
  normalisation only.
- Input resolution: **native 96x96**. No crop to the central 32x32, no upscale to 224x224.
- Optimizer **AdamW**, weight decay **1e-4**, peak LR **1e-3**, batch size **64**,
  seed **42**
- Loss **`BCEWithLogitsLoss`**, no class weights, no pretrained weights
- Split 176,020 train / 44,005 validation, stratified, seed 42, and
  `data/split_metadata.json` — never regenerated
- Selection metric: **validation ROC-AUC**. Threshold **0.5**, untuned in this phase.
- `src.utils.set_seed` training behaviour (`cudnn.benchmark=True`)
- `outputs/checkpoints/baseline_cnn_best.pt` and every `baseline_cnn_*` metrics file
- The Kaggle test set is not touched

## 6. EarlyStopping configuration (as implemented)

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

`EarlyStopping` is constructed as `EarlyStopping(int(early_cfg["patience"]))`. The
`monitor` and `mode` keys in the config are declarative provenance: the class hard-codes
higher-is-better, and the script passes it `metrics.roc_auc`. They document intent and are
not read as switches.

Why strict improvement: it is exactly the same test the baseline already used to decide
when to write a checkpoint, so stopping and model selection can never disagree about what
counts as progress. The run always ends holding the weights that produced `best`.

### Pending architectural improvement (PROPOSED, NOT IMPLEMENTED)

**`min_delta = 1e-5` on the early-stopping monitor.** Discussed, deliberately not built,
and **not part of Experiment 2**.

Rationale for the proposal: measured cross-process cuDNN autotuner jitter moves ROC-AUC by
about **3e-6**, so an "improvement" smaller than that is not a real gain. A `min_delta`
of 1e-5 sits comfortably above the measured noise floor and would stop the patience
counter from being reset by numerical jitter.

Cost of the change, which is why it is deferred: `min_delta` would decouple the stopping
test from the checkpoint test, so the run could stop while holding weights whose metric is
better than `best` by less than `min_delta`. That coupling is currently a deliberate
guarantee. Any implementation must decide whether the checkpoint criterion moves with it.

Decision point: re-evaluate **after** Experiment 2, using its measured epoch-to-epoch
ROC-AUC deltas. Doing it before would change the protocol mid-comparison.

## 7. NEXT ACTION — exactly this

**Launch Experiment 2: the 30-epoch converged baseline training run.**
Requires explicit user approval before launch.

```powershell
.\.venv\Scripts\python.exe scripts\train_baseline.py
```

No flags needed: the tag defaults to `experiment.name` in the config, and the script
refuses to overwrite an existing checkpoint without `--force`.

- Estimated runtime: **~41 minutes** (30 x 82.9 s measured per-epoch; less if early
  stopping fires). Extrapolated, not measured at 30 epochs.
- Estimated peak VRAM: **~760 MiB** of 7.96 GiB. Nothing about the graph changes; the
  baseline measured 756 MiB and the 3-epoch smoke run measured 764 MiB.

Then, deterministic re-evaluation:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --tag converged_baseline_cnn
```

The `--tag` is required here: `evaluate_baseline.py` still defaults to `baseline_cnn`
deliberately, so the reference model stays one command away.

Then: fill the Results section of `docs/EXPERIMENT_LOG.md` with measured values, record
the verdict on H1 and H2, update `docs/CURRENT_STATE.md` and `docs/ROADMAP.md`, update
`README.md`, and propose a commit. Do not commit without approval.

## 8. What has already been verified

All of the following were run and passed **after** the current uncommitted changes:

| Check | Result |
|---|---|
| `compileall src scripts` | exit 0 |
| Import of all 9 `src` modules | OK |
| `scripts/verify_data_pipeline.py` | **21 passed, 0 failed, 0 skipped**, exit 0 |
| `scripts/verify_model.py` | all checks passed, exit 0 (script prints no total) |
| `scripts/verify_converged_training.py` | all checks passed, exit 0 (script prints no total) |
| Baseline checkpoint `weights_only=True` + `strict=True` load | 0 missing, 0 unexpected, 93,601 params |
| Baseline re-evaluation | exact match on all 9 metrics |
| Baseline checkpoint SHA-256 | `8123EFFD...E44D64B`, unchanged |
| Linter on modified files | clean |

Smoke-test evidence specifically:

- Cosine schedule matches the closed form across all 30 steps, max deviation
  **1.084e-19**; starts at exactly 1e-3, reaches exactly 1e-5, monotonically decreasing.
- Early stopping does not fire at patience-1, fires exactly at patience, resets on a new
  best, and treats NaN as no improvement.
- 3-epoch end-to-end run on `cuda:0`, 4,000 train / 2,000 val: recorded learning rates
  0.00100000 -> 0.00099729 -> 0.00098918; 764 MiB peak; all metrics finite.
- Checkpoint carries every required key; scheduler state round-trips under
  `weights_only=True`; rebuild from `model_kwargs` loads `strict=True` cleanly.
- Training subprocess produced **empty stderr** — no scheduler-ordering warning, which
  confirms `optimizer.step()` precedes `scheduler.step()`.
- Smoke artifacts are auto-deleted; `outputs/` holds nothing mistakable for a result.
- The smoke run's ROC-AUC (~0.895 on 4,000 images over 3 epochs) is plumbing evidence
  only and is **not** a scientific result.

## 9. Expected outputs of the next experiment

| Path | Content |
|---|---|
| `outputs/checkpoints/converged_baseline_cnn_best.pt` | Best-ROC-AUC weights (git-ignored) |
| `outputs/metrics/converged_baseline_cnn_history.csv` | Per-epoch, 16 columns |
| `outputs/metrics/converged_baseline_cnn_summary.json` | Best metric, epochs run vs allowed, `stopped_early`, early-stopping state, full config, full history |
| `outputs/metrics/converged_baseline_cnn_evaluation.json` | Deterministic re-evaluation |

Console will report per-epoch learning rate, losses, all metrics, peak VRAM, and either
"new best" or the patience counter.

## 10. Falsifiable predictions (HYPOTHESES — not results)

Stated in advance so the experiment can fail honestly:

- **H1:** Validation ROC-AUC reaches >= 0.983.
- **H2:** The standard deviation of `val_loss` over the final five epochs drops below
  0.010, versus a measured 0.023 across the baseline's last five epochs.

If H1 fails but H2 holds, that is positive evidence of a genuine capacity limit — which is
the "identify limitations" beat the presentation needs. Both outcomes are informative.

## 11. Risks and assumptions

- **Three variables move together.** A positive result shows the combination helps, not
  which part earned the credit. It will not be claimed afterwards that "cosine annealing
  specifically caused the gain." Accepted deliberately: the question is whether the
  ceiling was real.
- **Training remains non-deterministic across processes** (`cudnn.benchmark=True`).
  Measured impact on the baseline was 3e-6 ROC-AUC and 4 of 44,005 samples. Model
  selection is unaffected; a re-run will not be bitwise identical.
- **Early stopping may never fire.** With a cosine decaying to 1e-5, late epochs change
  little, so the run may use the full 30-epoch budget. Patience 7 is a safety net, not an
  expected exit.
- **No slide/patient metadata exists.** Validation is an upper bound on cross-slide
  generalisation. This limitation must be stated in the presentation.
- **Shortcut-learning risk (HYPOTHESIS, untested):** the low-texture negative population
  found in EDA may let the model learn "blank background -> negative" instead of tumour
  morphology. Deferred to the error-analysis phase.
- **Assumption:** per-epoch cost stays near the baseline's 82.9 s. Nothing in this change
  affects throughput, but the estimate is extrapolated, not measured at 30 epochs.
- **Unverified observation:** the run appears input-bound rather than GPU-bound
  (~3,000 img/s at 756 MiB of 7.96 GiB). Relevant to sizing the transfer-learning phase,
  but not tested.
- **ImageNet normalisation on a from-scratch model is an untested confound.** The
  dataset's own channel means are approximately 0.70 / 0.55 / 0.70, far from ImageNet's.
  It is held fixed here on purpose and gets its own experiment later.

## 12. Known open items (non-blocking)

- `scripts/train_baseline.py` is now generic but keeps its original name; renaming would
  churn the README.
- `scripts/evaluate_baseline.py` still defaults to `--tag baseline_cnn`, deliberately, so
  the reference stays one command away. The converged model needs an explicit `--tag`.
- `README.md` still lists the converged baseline as not implemented; correct in spirit
  (no result yet), stale in letter (the code exists).
- `configs/config.yaml`: `loader.pin_memory` and `loader.drop_last` are documented but not
  read; `data.image_size`, `data.channels`, `data.image_extension` are provenance only.
  Both facts are annotated in the file itself.
- `training.early_stopping.monitor` and `.mode` are declarative provenance, not switches.
- ruff/black/isort are configured in `pyproject.toml` but not installed.
- Roadmap phase numbers were resequenced when the normalisation experiment was inserted;
  `docs/ROADMAP.md` is the authority on current numbering.
