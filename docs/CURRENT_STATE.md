# Current State

Operational memory. Written so another engineer — or the next chat — can continue without
re-deriving context. Every number here is measured or read directly from code and artifacts.

## 1. Git

- **Branch:** `master`
- **Remote:** none configured; nothing has ever been pushed.
- **Phase 5 implementation:** `e67a841daad664d4e5d6458b531ab17f6f54cf19`
  (`e67a841`) `Phase 5: Add ImageNet-pretrained ResNet18 training path`
- **Phase 5 results and documentation:** committed by the revision that contains this file,
  subject `Phase 5: Record pretrained ResNet18 results`. A file cannot record the hash of
  the commit that introduces it; run `git log -1 --oneline` for its SHA. The three
  `pretrained_resnet18_*` metrics files are tracked in that commit. The checkpoint
  remains git-ignored.
- **Phase 6 (error analysis) implementation:** `1502df0d3bf271da6bf56d6069a6213e2fb4ed39`
  (`1502df0`) `Phase 9: Add reproducible error analysis pipeline`.
  Commit subject uses the pre-resequence Phase 9 label; canonical current phase is Phase 6.
- **Phase 6 results and documentation:** `f4a2355a6e146279d252b375704fa1ea35680b39`
  (`f4a2355`) `Phase 9: Record pretrained ResNet18 error analysis`.
  Commit subject uses the pre-resequence Phase 9 label; canonical current phase is Phase 6.
  The predictions CSV, error-summary JSON, and 11 error-analysis figures are tracked in
  that commit. The checkpoint remains git-ignored.
- **Phase 7 (Grad-CAM) implementation, canonical artifacts, and documentation:**
  `9218c5ec76a5b3bf3746181c9b6e0d6703785951` (`9218c5e`)
  `Phase 10: Add deterministic Grad-CAM analysis`.
  Commit subject uses the pre-resequence Phase 10 label; canonical current phase is
  Phase 7. The checkpoint remains git-ignored by policy. Canonical Grad-CAM artifacts
  are listed in section 4e.
- **Phase 8 (standalone inference) implementation and documentation:**
  `75f97a8f9ec03d86921b5d33e5484d4be70cb895` (`75f97a8`)
  `Phase 8: Add standalone inference`.
  No metrics or figure artifact was written. The checkpoint remains git-ignored by
  policy.
- **Phase 9 (README finalization) implementation and documentation:**
  `62e467c6a629682ebd8854accf33f08c70bc15b6` (`62e467c`)
  `Phase 9: Finalize README`.
  No training. No new metric or figure artifact. The checkpoint remains git-ignored by
  policy.
- **Phase 10 (presentation finalization) speaker-notes lock:**
  `372a05b` `Phase 10: Finalize presentation notes`.
  No slide deck file. No training. No new metric or figure artifact. The checkpoint
  remains git-ignored by policy.
- **Kaggle late submission (Experiment 8):** implementation and documentation are
  uncommitted in the working tree (`src/submission.py`, `scripts/generate_submission.py`,
  docs). The CSV is git-ignored. No training. The checkpoint remains git-ignored.
- **Phase 3 implementation commit:** `934afcd2819faaa37a33ba9a564fe010755b7520`
  (`934afcd`) `Phase 3: Add converged baseline training controls`
- **Phase 3 results and documentation:** `d66e2f50bbdf13fdfd9dba7d945a589cc359e16f`
  (`d66e2f5`) `Phase 3: Record converged baseline results`
- **Phase 4 preparation:** `b5d313c5d7e7315170985302d87f437fe861d9d0` (`b5d313c`)
  `Phase 4: Prepare dataset-specific normalization experiment`
- **Phase 4 results and documentation:** `2f6c086cef8d8124a8f95dd9e80f6934844f5b3f`
  (`2f6c086`) `Phase 4: Record dataset normalization results`. The three
  `dataset_normalized_baseline_cnn_*` metrics files are tracked in that commit. The
  checkpoint remains git-ignored.

### What the Phase 4 preparation commit contains

Twelve files: `.gitignore`, `README.md`, `configs/config.yaml`,
`data/train_normalization_stats.json`, `docs/ARCHITECTURE.md`, `docs/CURRENT_STATE.md`
(this file), `docs/PRESENTATION_NOTES.md`, `docs/ROADMAP.md`,
`scripts/compute_normalization_stats.py`, `scripts/verify_normalization_stats.py`,
`src/normalization_stats.py`, `src/transforms.py`.

Phase 4 training was **NOT** in that commit. The 30-epoch run happened afterwards, after
an external shutdown interrupted a one-epoch attempt that was deleted and excluded.

**No experiment value other than `data.normalization` changed.** A key-by-key comparison of
`configs/config.yaml` against `d66e2f5` reports 2 values changed
(`experiment.name`, `data.normalization`), 35 identical, 0 keys added or removed.

### Git history notes

- **Parents of the Phase 3 chain:** `731b05e` `docs: add project external memory`, itself on
  top of `1b6d482` `Phase 2: Data pipeline and baseline CNN`.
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

**Phase 4 is COMPLETE and committed.** **Phase 5 is COMPLETE.** The project reference is
now **0.9971155347841053** (`pretrained_resnet18`, epoch 27).

**Phase 6 — Error Analysis is COMPLETE and committed.** **Phase 7 Grad-CAM Analysis is
COMPLETE and committed.** **Phase 8 Standalone Inference is COMPLETE and committed**
(`75f97a8`). **Phase 9 README Finalization is COMPLETE and committed** (`62e467c`).
**Phase 10 Presentation Finalization is COMPLETE and committed** (`372a05b`).
**Experiment 8 Kaggle late submission is implemented locally** (public **0.9572**,
private **0.9311**); commit is left to the operator. Threshold analysis remains
unnumbered **FUTURE** work, pending an explicit clinical error-cost objective, and is
not approved. No training experiment is approved.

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

**Phase 4 — Dataset-specific normalisation. Status: COMPLETE and committed.**

| Stage | Status |
|---|---|
| Train-only statistics measured | **COMPLETE** |
| Artifact versioned | **COMPLETE** |
| `histopathology_train` preset | **COMPLETE** |
| `configs/config.yaml` configured | **COMPLETE** — name + normalisation only |
| Verification + subset smoke test | **COMPLETE** |
| Full training run | **COMPLETE** — clean restart, 30 of 30 epochs, exit 0 |
| Interrupted one-epoch attempt | **NON-CANONICAL**, deleted, excluded |
| Deterministic evaluation | **COMPLETE** — byte-identical across two processes |
| Documentation | **COMPLETE** for Experiment 3 |
| Commit | **DONE** — this revision, subject `Phase 4: Record dataset normalization results` |

Canonical result: ROC-AUC **0.9876085411262334**, delta **−4.499704190652487e-05** vs
Experiment 2. Decision: no practically meaningful difference. ImageNet retained. Project
reference remained **0.9876535381681399** after this experiment. Experiment 4 later
superseded it.

**Phase 5 — ImageNet-pretrained ResNet18. Status: COMPLETE.**

| Stage | Status |
|---|---|
| Protocol locked (96x96, vanilla stem, IMAGENET1K_V1, full FT, AdamW 1e-4) | **COMPLETE** |
| Registry + init/rebuild split | **COMPLETE** |
| `configs/config.yaml` switched to `pretrained_resnet18` | **COMPLETE** |
| Verification gates | **COMPLETE** — `scripts/verify_resnet18.py` exit 0 |
| Full 30-epoch training | **COMPLETE** — exit 0, 30 of 30 epochs, best epoch 27 |
| Deterministic evaluation | **COMPLETE** — byte-identical across two processes |
| ResNet18 result | **0.9971155347841053** |
| Commit | **DONE** — this revision, subject `Phase 5: Record pretrained ResNet18 results` |

**Phase 6 — Error Analysis. Status: COMPLETE and committed.**

| Stage | Status |
|---|---|
| Protocol locked | **COMPLETE** |
| `deterministic_cudnn` moved to `src/utils.py` | **COMPLETE** — evaluator SHA-256 unchanged |
| `scripts/analyze_errors.py` + `src/error_analysis.py` | **COMPLETE** |
| Verification | **COMPLETE** — `scripts/verify_error_analysis.py` exit 0, including evaluator SHA regression and 257-row remainder smoke |
| Canonical 44,005-patch run | **COMPLETE** — Gate 0 PASS, Gate S same-shape replay PASS |
| Second `--force` rerun | **COMPLETE** — predictions CSV and error-summary JSON byte-identical |
| Canonical result | **YES** — descriptive analysis of epoch 27 on the model-selection split |
| Commit | **DONE** — `1502df0` (implementation) and `f4a2355` (results), subject `Phase 9: Record pretrained ResNet18 error analysis`. Commit subject uses the pre-resequence Phase 9 label; canonical current phase is Phase 6. |

**Phase 7 — Grad-CAM Analysis. Status: COMPLETE and committed.**

| Stage | Status |
|---|---|
| Protocol locked | **COMPLETE** |
| `src/gradcam.py` + `scripts/generate_gradcam.py` + `scripts/verify_gradcam.py` | **COMPLETE** |
| Verification | **COMPLETE** — `scripts/verify_gradcam.py` exit 0 (synthetic CAM, hooks, offline rebuild, 64 Phase 6 error IDs + 64 TP/TN controls, two byte-identical smokes) |
| Canonical 128 × 2 run | **COMPLETE** — exit 0, 256 rows, batch size 64 |
| Canonical result | **YES** — descriptive attribution on the model-selection split |
| Documentation | **COMPLETE** — included in this Phase 7 record revision |
| Commit | **DONE** — `9218c5e`, subject `Phase 10: Add deterministic Grad-CAM analysis`. Commit subject uses the pre-resequence Phase 10 label; canonical current phase is Phase 7. |

Verification precedes canonical generation:

```powershell
.\.venv\Scripts\python.exe scripts\verify_gradcam.py
.\.venv\Scripts\python.exe scripts\generate_gradcam.py --mode canonical
```

Observed wall-clock runtime reported for the canonical run: 25.6 s; runtime is not
serialized in the canonical summary.

**Phase 8 — Standalone Inference. Status: COMPLETE.**

| Stage | Status |
|---|---|
| Protocol locked | **COMPLETE** |
| `src/predict.py` + `scripts/predict.py` + `scripts/verify_predict.py` | **COMPLETE** |
| Verification | **COMPLETE** — Python compilation PASS; `scripts/verify_predict.py` Gates A–G PASS |
| Canonical library device | **`cuda:0`** on this machine |
| Batch-1 vs locked Phase 6 CSV | max \|logit\| `0.0016756058`; max \|p\| `4.2915344e-06` (sanity, not exact parity) |
| Same-shape replay | max \|logit\| `1.7763568e-15`; max \|p\| `1.110223e-16` |
| Two CLI `--json` stdout | **byte-identical** |
| CPU and CUDA CLI | **PASS** |
| Malformed input/checkpoint failures | **PASS** |
| Protected hashes | **unchanged** |
| Kaggle test images | **not read** |
| Production CLI file writes | **none** |
| Documentation | **COMPLETE** — committed in `75f97a8` |
| Training / config / metrics artifacts | **none** — not a training experiment |

**Phase 9 — README Finalization. Status: COMPLETE.**

| Stage | Status |
|---|---|
| Scope locked (portfolio README, no new measurements) | **COMPLETE** |
| `README.md` rewrite | **COMPLETE** |
| `docs/ROADMAP.md` + `docs/CURRENT_STATE.md` | **COMPLETE** |
| Training / inference / analysis | **none** |
| New metrics or figures | **none** |
| Documentation | **COMPLETE** — committed in `62e467c` |
| Commit | **DONE** — `62e467c`, subject `Phase 9: Finalize README` |

**Phase 10 — Presentation Finalization. Status: COMPLETE.**

| Stage | Status |
|---|---|
| Scope locked (speaker notes only; no deck file) | **COMPLETE** |
| `docs/PRESENTATION_NOTES.md` editorial lock | **COMPLETE** |
| `docs/ROADMAP.md` + `docs/CURRENT_STATE.md` + README project-state | **COMPLETE** |
| Training / inference / analysis | **none** |
| New metrics, figures, or slide-deck file | **none** |
| Documentation | **COMPLETE** — included in this Phase 10 record revision |

No training experiment is approved.

## 3. Current best result

**`pretrained_resnet18`, epoch 27 — validation ROC-AUC 0.9971155347841053.**

This is the project reference. Experiment 2 (`converged_baseline_cnn`) measured
**0.9876535381681399**. Experiment 4's continuous delta is **+0.009461996615965362**,
which met the preregistered +0.0010 practical-improvement threshold. Adopted as the new
reference. This is a system comparison: architecture, ImageNet initialisation, and LR
moved together.

| Metric | `baseline_cnn` (ep 9/10) | `converged_baseline_cnn` (ep 30/30) | `pretrained_resnet18` (ep 27/30) |
|---|---|---|---|
| Normalisation | ImageNet | ImageNet | ImageNet |
| ROC-AUC | 0.97927192701084 | 0.9876535381681399 | **0.9971155347841053** |
| val_loss | 0.192590 | 0.136952 | 0.076872 |
| Accuracy | 0.923895 | 0.950983 | 0.979957 |
| Precision | 0.968839 | 0.955725 | 0.972974 |
| Recall | 0.839084 | 0.921674 | 0.977669 |
| F1 | 0.899305 | 0.938391 | 0.975316 |
| Confusion (tn/fp/fn/tp) | 25,701 / 481 / 2,868 / 14,955 | 25,421 / 761 / 1,396 / 16,427 | 25,698 / 484 / 398 / 17,425 |

Experiment 4 vs Experiment 2: absolute improvement +0.009461996615965362. All figures are
deterministic re-evaluations at threshold 0.5 on the same 44,005 validation patches.

Experiment 4 run facts: 30 of 30, early stopping did not fire, best epoch 27, 73.62 min,
1,688 MiB. Full record in `docs/EXPERIMENT_LOG.md`.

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

## 4b. Experiment 3 artifacts

| Path | Content | Git |
|---|---|---|
| `outputs/checkpoints/dataset_normalized_baseline_cnn_best.pt` | best-ROC-AUC weights, 1,146,099 bytes, SHA-256 `d1d532a29a6aa0b8631f6e9e4076f53c8a57e75f1e0bdeeaf2b5ec0c6fe52175` | ignored by policy |
| `outputs/metrics/dataset_normalized_baseline_cnn_history.csv` | 30 rows x 16 columns, SHA-256 `7b5b55601ab4dc5721fc630c1c33470f37947a5b8b927211b7d7463728b17315` | committed |
| `outputs/metrics/dataset_normalized_baseline_cnn_summary.json` | SHA-256 `341b90094f9b5e52b906a1f573b768c6493e88c873321574c7f773d8ba875e4a` | committed |
| `outputs/metrics/dataset_normalized_baseline_cnn_evaluation.json` | canonical deterministic metrics, SHA-256 `446e106af687c85425bb7b36dbbf04d4c3fdceafc08c0c6798056cc26dafe296` | committed |

Checkpoint verification (measured): loads with `weights_only=True` and `strict=True`,
0 missing and 0 unexpected keys, 93,601 trainable parameters, all weights finite,
`config.data.normalization` is `histopathology_train` and matches the train-normalization
artifact, scheduler state present (`T_max=30`, `eta_min=1e-05`, `last_epoch=29`).

## 4c. Experiment 4 artifacts

| Path | Content | Git |
|---|---|---|
| `outputs/checkpoints/pretrained_resnet18_best.pt` | best-ROC-AUC weights, 134,264,305 bytes, SHA-256 `f388fdec7cfea69c05fd30b24b2164edb1a9d16cce1302776c3285a50f052dcf` | ignored by policy |
| `outputs/metrics/pretrained_resnet18_history.csv` | 30 rows x 16 columns, SHA-256 `8d04d65e978fcb7e5ae2074c00b22ce44fe05d765155f851a1fde7ef0fca19e1` | committed |
| `outputs/metrics/pretrained_resnet18_summary.json` | SHA-256 `a5eda5909440d64edfd0f54c283d4a20f9d8ccc1c0f251142ea91bac4e643839` | committed |
| `outputs/metrics/pretrained_resnet18_evaluation.json` | canonical deterministic metrics, SHA-256 `2bc97976f852dd719b7ed3236e968951bb8c73d42bb69ddfef30adecf9429579` | committed |

Checkpoint verification (measured): loads with `weights_only=True` and `strict=True`,
0 missing and 0 unexpected keys, **11,177,025** trainable parameters, all weights finite,
`model_kwargs` is `{num_classes: 1}`, `initialization.weights_name` is
`ResNet18_Weights.IMAGENET1K_V1`, scheduler state present (`T_max=30`, `eta_min=1e-06`,
`last_epoch=26`).

## 4d. Phase 6 error-analysis artifacts

Descriptive analysis of the **same 44,005 validation patches used to select epoch 27**.
Not independent confirmation. Not cross-slide evidence. Threshold remains 0.5, untuned.
No checkpoint was modified.

| Path | Content | Git |
|---|---|---|
| `outputs/metrics/pretrained_resnet18_predictions.csv` | per-sample predictions; SHA-256 `5d3a2f1c87dbf0eca5ef1ef1803e809f444f96273f9e0ba746200db72e2394f4` | committed |
| `outputs/metrics/pretrained_resnet18_error_summary.json` | rates, gates, provenance; SHA-256 `158ab4f7c08d06526187d400cfdd9c476f775e550b26042a731a38bdfb142440` | committed |
| `outputs/figures/pretrained_resnet18_error_*.png` | 11 locked stems, including within-group-normalised pixel-std | committed |

Gate 0 PASS against `pretrained_resnet18_evaluation.json` (SHA-256 `2bc97976…f9429579`).
Gate S same-shape replay PASS: ID/label/raw-pixel checksum exact; logit and probability
deltas 0. Last sentinel original inference batch size = replay batch size = 37.
Predictions CSV and summary JSON were byte-identical across two canonical `--force`
reruns. Training/evaluation/checkpoint hashes unchanged
(`f388fdec…` / `8d04d65e…` / `a5eda590…` / `2bc97976…`).

Headline counts: TN/FP/FN/TP **25698 / 484 / 398 / 17425**. ROC-AUC
**0.9971155347841053**.

Low-texture negatives: 1,292 (FP=3) vs 24,890 non-LT (FP=481); FP rates 0.0023219814 vs
0.0193250301; RR 0.1201541. Low-texture negatives were easier for this selected system on
this split. This does not distinguish shortcut learning from correct recognition of
genuinely easy empty-background negatives.

Low-texture positives: 21 of 17,823 (FN=12, TP=9), FN rate 12/21 = 0.5714; non-LT 17,802
(FN=386, TP=17,416), FN rate ≈ 0.02168; descriptive FN RR ≈ 26.35. Low-texture positives
were extremely rare but disproportionately difficult. n=21 is very small; this was a
descriptive follow-up to preregistered counts; it does not identify a cause.

Near-threshold (margin cuts 0.0001 / 0.001 / 0.01 / 0.05): 0/0, 4/1, 21/10, 114/57
samples/errors. Most errors were not immediately adjacent to threshold 0.5. Larger
threshold movements remain untested. Threshold analysis remains unnumbered FUTURE work
pending an explicit clinical error-cost objective.

Centre/border: FN vs TP and FP vs TN centre-minus-border distributions overlap and both
cross zero. Coarse summaries provide no clear separable signature. Those summaries are
not localization attribution. Phase 7 Grad-CAM Analysis is the attribution analysis.

Galleries: four deterministic ranked prefixes (confident FN/FP, boundary FN/FP). No
manual selection. No TP/TN “representative” gallery.

## 4e. Phase 7 Grad-CAM artifacts

Descriptive positive-logit Grad-CAM of the **same validation split used to select epoch
27**. Not independent confirmation. Not cross-slide evidence. Not attention, segmentation,
or spatial reliance. Threshold remains 0.5, untuned. No checkpoint was modified.

Canonical workflow (verification precedes generation):

```powershell
.\.venv\Scripts\python.exe scripts\verify_gradcam.py
.\.venv\Scripts\python.exe scripts\generate_gradcam.py --mode canonical
```

Observed wall-clock runtime reported for the canonical run: 25.6 s; runtime is not
serialized in the canonical summary. 128 samples × 2 layers = 256 rows. All replay
windows batch size 64. Max logit delta **7.105e-15**; max probability delta
**5.960e-08**.

| Path | Content | Git |
|---|---|---|
| `outputs/metrics/pretrained_resnet18_gradcam_metrics.csv` | 256 sample×layer rows; SHA-256 `8b05f5a42a3980e436c476d4297fc9c19408036aaf5caf544f2a02a1fc30bbaa` | committed |
| `outputs/metrics/pretrained_resnet18_gradcam_summary.json` | provenance, ordered IDs, group summaries; SHA-256 `4a2cca439000a3a9c71810eb3d32e972f6b057bf0a65720601f07280554ecd45` | committed |
| `outputs/figures/pretrained_resnet18_gradcam_gallery_fn_confident.png` | primary layer3 gallery; SHA-256 `28e41626eafede395988c02d214a56a9848aaeb7873370ec00e907cdcd349ecd` | committed |
| `outputs/figures/pretrained_resnet18_gradcam_gallery_fn_boundary.png` | primary layer3 gallery; SHA-256 `3f11857ccc39a1d43039dd60cb483ad28560df04ca3bfbda01984a8e0353c6a5` | committed |
| `outputs/figures/pretrained_resnet18_gradcam_gallery_fp_confident.png` | primary layer3 gallery; SHA-256 `81bf7c0ce3532d9ef80e854bd3a656704bd1d4644e3725fe51e419598018b5e7` | committed |
| `outputs/figures/pretrained_resnet18_gradcam_gallery_fp_boundary.png` | primary layer3 gallery; SHA-256 `8767f0481a9567dcb1b60e23e2adf2852e891de9d38fbba041c6aa8b525f6227` | committed |
| `outputs/figures/pretrained_resnet18_gradcam_presentation_rank1.png` | rank-1 of four error groups only; SHA-256 `0af815b05f56875f36a18f09873a38d95d58cea59614d6bdcbd53303eaa7c2bf` | committed |

The four gallery figures are primary `layer3[-1].conv2` overlays only. No layer4 gallery
figures were generated.

The presentation figure contains only confident FN, boundary FN, confident FP, and
boundary FP at rank 1. It does **not** contain TP/TN controls. The primary-layer
`tp_confident` rank-1 zero-CAM is in the metrics CSV only.

**Primary layer3 conclusion:** On the preregistered layer3 target, Grad-CAM did not
reveal a single consistent pattern of positive-logit attribution concentration within the
central 32×32 region. Group distributions were broad and overlapping, and center peaks
were uncommon. This descriptive result is layer-dependent and does not establish spatial
reliance.

**Sensitivity:** layer4 zero-CAMs for 13/16 confident FN and 16/16 confident TN. layer3
and layer4 must not be combined.

Code: `src/gradcam.py`, `scripts/generate_gradcam.py`, `scripts/verify_gradcam.py`.
Full table: `docs/EXPERIMENT_LOG.md` Experiment 6.

## 4f. Phase 8 standalone-inference record

Operational verification of one-image inference from the frozen epoch-27 checkpoint. Not
a training experiment, not model selection, not threshold tuning, and not test-set
evaluation. No metrics or figure artifact was written. No checkpoint was modified.

```powershell
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif --json
```

Arguments: positional image path; `--checkpoint`; `--device {auto,cpu,cuda}`; `--json`.
There is no threshold override, config flag, directory mode, batch mode, or output-file
flag. Production CLI writes no files.

Canonical checkpoint: `outputs/checkpoints/pretrained_resnet18_best.pt`, SHA-256
`f388fdec7cfea69c05fd30b24b2164edb1a9d16cce1302776c3285a50f052dcf`. Model `resnet18`,
epoch 27, 11,177,025 parameters, ImageNet normalisation, threshold 0.5 from the
checkpoint (not claimed optimal).

Python compilation PASS. Gates A–G PASS. Canonical library device `cuda:0`. Batch-size-1
max absolute logit delta vs locked Phase 6 CSV **0.0016756058**; max absolute probability
delta **4.2915344e-06** (sanity, not exact parity). Original batch-shape replay max logit
delta **1.7763568e-15**; max probability delta **1.110223e-16**. Two independent CLI
`--json` outputs byte-identical. CPU and CUDA CLI paths PASS. Malformed
input/checkpoint failures PASS. Protected checkpoint/Phase 6/Phase 7 hashes unchanged.
Kaggle test images were not read.

Code: `src/predict.py`, `scripts/predict.py`, `scripts/verify_predict.py`. Full record:
`docs/EXPERIMENT_LOG.md` Experiment 7.

## 5. Protocol that produced the current best result

Experiment 4 (`pretrained_resnet18`). Confirmed by reading the config block recorded
inside the checkpoint:

- torchvision `resnet18`, **11,177,025** trainable parameters, unmodified 7x7-stride-2
  stem, `fc` replaced by `Linear(512, 1)`, single raw logit, no sigmoid module
- Input **native 96x96** RGB; no crop to the central 32x32, no upscale to 224x224
- Normalisation: **ImageNet** (matches `IMAGENET1K_V1`)
- Train-time initialisation: `ResNet18_Weights.IMAGENET1K_V1` on the backbone; `fc`
  randomly initialised
- Train augmentations: D4 (RandomHorizontalFlip 0.5, RandomVerticalFlip 0.5, RandomRotation
  90 degrees)
- Validation: no augmentation, deterministic
- Optimizer: AdamW, lr **1e-4**, weight decay 1e-4
- Scheduler: CosineAnnealingLR, `T_max=30`, `eta_min=1e-6`, stepped once per epoch after
  validation
- Early stopping: patience 7 on `val_roc_auc`, max, strict `>`; **did not fire**
- Loss: `BCEWithLogitsLoss`, no class weights
- Batch size 64, 4 workers, seed 42, FP32, no AMP
- Split: 176,020 / 44,005, seed 42, stratified, persisted
- Selection metric: validation ROC-AUC
- Threshold: 0.5 (untuned, reporting only)

The previous project reference (`converged_baseline_cnn`) used `BaselineCNN` (93,601
parameters), peak LR 1e-3, `eta_min=1e-5`, and no pretrained weights. Those differences
are the system change; they are not isolated. Training used `cudnn.benchmark=True`;
evaluation ran inside `deterministic_cudnn()`. The Kaggle test set was never touched.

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

**Measured in Experiments 2, 3, and 4: early stopping never fired.** All three used the
full 30-epoch budget. Experiment 4's worst streak was 3 (epochs 28-30) against patience 7.
Patience 7 therefore remains an **untested safety mechanism**.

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

## 7. Phase 4 — COMPLETE and committed

`dataset_normalized_baseline_cnn`. One variable: `data.normalization` ImageNet →
`histopathology_train`. Protocol otherwise identical to section 5.

### Interrupted attempt (excluded)

An external computer shutdown stopped the first launch after one completed epoch. Those
artifacts were non-canonical, were not resumed, and were deleted before a clean epoch-1
restart. Their ROC-AUC is not recorded and is not a result.

### Canonical restarted run

30 of 30 epochs, early stopping did not fire, best epoch 30, training-time best ROC-AUC
0.9876086804193742, runtime 3,981.4934621 s = 66.36 min, peak reserved VRAM 616 MiB,
epoch-30 LR 1.2711661792704668e-05, checkpoint `last_epoch=29`.

Canonical deterministic metrics (44,005 val, threshold 0.5):

- ROC-AUC **0.9876085411262334**
- val_loss 0.13783363151341702
- accuracy 0.950505624360868, precision 0.9540309942538743, recall 0.9222353139202154,
  F1 0.937863745292708
- TN/FP/FN/TP 25,390 / 792 / 1,386 / 16,437
- predicted-positive rate 0.3915236904897171

**delta = −4.499704190652487e-05**. `abs(delta) < 0.0010` → **no practically meaningful
difference.** Dataset-specific normalisation did not meet the practical improvement
threshold. ImageNet normalisation is retained. Project reference remains
**0.9876535381681399**.

This is not statistical equivalence, not proof that normalisation never matters, not
proof that ImageNet statistics are intrinsically better, and not a significance test.
Training-run variance is unknown. One seed cannot establish a population-level causal
effect. The result applies to this from-scratch baseline protocol only and does not
determine normalisation for ImageNet-pretrained ResNets. Best epoch was the final epoch,
so no hard architecture ceiling was established. Runtime and VRAM differences from Phase 3
are not attributed to normalisation.

### NEXT ACTION

Phase 5 is complete. New project reference: **0.9971155347841053**. This is a
**system-level** improvement, not an isolated pretraining or architecture effect.

**Phase 6 Error Analysis is COMPLETE and committed.** Descriptive error analysis of
epoch 27 on the model-selection split.

**Phase 7 Grad-CAM Analysis is COMPLETE and committed.** Implementation, canonical
artifacts, and documentation are included in this Phase 7 record revision. Descriptive
Grad-CAM of 128 preregistered samples.

**Phase 8 Standalone Inference is COMPLETE and committed** (`75f97a8`). One-image CLI
from the frozen checkpoint; batch size 1; no file writes; not clinical deployment.

**Phase 9 README Finalization is COMPLETE and committed** (`62e467c`). Public README is a
self-contained portfolio page. No new measurements.

**Phase 10 Presentation Finalization is COMPLETE and committed** (`372a05b`). Speaker
notes locked for the **2 September** talk.

**Experiment 8 — frozen Kaggle late submit.** Local CSV generated for 57,458 test
images in 39.9 s from checkpoint SHA `f388fdec…052dcf`. Kaggle UI: public ROC-AUC
**0.9572**, private **0.9311**, Complete (after deadline). Not used for selection or
threshold tuning. CSV git-ignored. Source and docs are in the working tree pending an
operator commit.

**No training experiment is approved.** Threshold analysis remains unnumbered **FUTURE**
work pending an explicit clinical error-cost objective. It is not approved. Phase 11
Optional MLOps remains **FUTURE** except that Kaggle CSV generation is done.

1. **ResNet34 remains deferred.** Extra depth is currently less informative than the
   completed spatial attribution analysis of the ResNet18 system.

No training may start without approval. The Kaggle test set was scored once with a
frozen checkpoint (Experiment 8) and was not used for selection or threshold tuning.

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

### Phase 5 verification (implemented protocol, no full training)

`scripts/verify_model.py` exit 0 (baseline unchanged: 93,601 parameters).
`scripts/verify_resnet18.py` exit 0. Smoke artifacts deleted. Canonical SHA-256 unchanged
(13 files: 9 metrics + 1 stats JSON + 3 checkpoints).

Measured on this machine during the gates (not a full-run cost):

- ResNet18 1-logit parameter count: **11,177,025** trainable = total.
- Synthetic two-step VRAM probe, batch 64, 96x96, FP32: **488 MiB** reserved (6.0% of
  7.96 GiB).
- Real 3-epoch subset smoke (4,000 train / 2,000 val, batch 64, DataLoader workers=4):
  **1,694 MiB** peak reserved, 1.17 min, `cuda:0`. The synthetic probe underestimates the
  real training footprint; both fit. The difference is not attributed.
- Cosine opening rates at peak 1e-4: 0.00010000, 0.00009973, 0.00009892 — first three
  steps of the real `T_max=30` schedule.
- IMAGENET1K_V1 cache file SHA-256 prefix `f37072fd47e89c5e…` (matches the torchvision
  filename `resnet18-f37072fd.pth`).
- Rebuild with `torch.hub.load_state_dict_from_url` patched out: pass.
- `evaluate_baseline.py` on the smoke checkpoint under deterministic cuDNN: exit 0.

The smoke ROC-AUC is **plumbing evidence, not a result**, and must never be quoted as a
Phase 5 measurement. The 30-epoch run has completed; quote Experiment 4's canonical
evaluation JSON.

## 10. Risks and open questions

- **Attribution is impossible within Experiment 4.** Architecture, ImageNet
  initialisation, peak LR, `eta_min`, parameter count, and the absence of BaselineCNN
  dropout moved together. The result shows the combination helps. No claim is made that
  pretraining, ResNet architecture, or the 1e-4 learning rate specifically caused the gain.
- **No hard architecture ceiling was demonstrated for ResNet18.** Best epoch was 27 of 30.
  Training-time ROC-AUC over epochs 27-30 stayed within ~2e-5 of 0.997115. That is a late
  plateau of this run, not a proven capacity limit. A longer schedule would be a new
  experiment.
- **Extending `T_max` would be a NEW experiment**, not a continuation, and needs its own
  hypothesis and log entry.
- **Early stopping is still untested** in a run where it matters.
- **No slide/patient metadata exists.** Because that metadata is unavailable, the random
  patch split may produce an optimistic validation estimate and does not measure
  independent cross-slide generalisation, and the presentation must say so.
- **ImageNet vs dataset-specific normalisation on this from-scratch protocol has been
  tested (Experiment 3).** Delta −4.50e-5, middle band; ImageNet retained. That does not
  establish statistical equivalence, a population-level causal effect, or the
  normalisation choice for ImageNet-pretrained ResNets.
- **Training-run variance has never been estimated.** No experiment in this project has
  been repeated at a second seed, so the run-to-run spread of validation ROC-AUC is
  unknown. This remains the main limitation of the single-seed Phase 4 comparison.
- **The threshold is untuned.** The recall gain (0.839 -> 0.922) is a by-product of better
  ranking, not of a chosen operating point. Threshold analysis remains unnumbered FUTURE
  work pending an explicit clinical error-cost objective and must use validation only.
  Phase 6 found most errors were not immediately adjacent to 0.5; that does not claim
  larger threshold movements cannot help.
- **Shortcut-learning risk is not proven.** On this split, low-texture negatives were
  easier for the selected system (FP RR 0.1201541). That does not distinguish shortcut
  learning from correct recognition of genuinely easy empty-background negatives.
  Low-texture positives were extremely rare (21/17,823) but disproportionately difficult
  (12/21 FN; descriptive FN RR ≈ 26.35). n=21 is very small; that follow-up is not a
  cause identification.
- **Validation performance is not Kaggle test performance.** The test set has never been
  touched.
- **Grad-CAM does not establish spatial reliance.** On the preregistered layer3 target,
  group center-mass distributions were broad and overlapping, and center peaks were
  uncommon. layer4 differed (13/16 confident FN and 16/16 confident TN were zero-CAM).
  The analysis used the model-selection split. Overlays are bilinear upsamples from 6×6
  or 3×3, not pixel-precise maps. Attribution outside the centre is not automatically a
  defect: the full patch contains contextual class signal.

## 11. Known open items (non-blocking)

- `scripts/train_baseline.py` is generic but keeps its original name; renaming would churn
  the README.
- `scripts/evaluate_baseline.py` still defaults to `--tag baseline_cnn`, deliberately, so
  the reference stays one command away. Every other run needs an explicit `--tag`.
- `configs/config.yaml` currently describes `pretrained_resnet18`, the completed Phase 5
  experiment. The completed Phase 3 and Phase 4 runs remain fully described by their own
  committed artifacts and by git history. ImageNet remains the normalisation this
  pretrained run used.
- `configs/config.yaml`: `loader.pin_memory` and `loader.drop_last` are documented but not
  read; `data.image_size`, `data.channels`, `data.image_extension` are provenance only.
- `training.early_stopping.monitor` and `.mode` are declarative provenance, not switches.
- ruff/black/isort are configured in `pyproject.toml` but not installed.
- The history CSV's epoch-30 confusion matrix (25,424 / 758 / 1,400 / 16,423) differs by
  3-4 samples from the canonical deterministic evaluation (25,421 / 761 / 1,396 / 16,427).
  This is the documented autotuner effect, not a defect; quote the deterministic values.
- `docs/ROADMAP.md` is the authority on phase numbering.
