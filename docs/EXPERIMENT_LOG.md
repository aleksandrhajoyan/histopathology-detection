# Experiment Log

One section per experiment. Only measured values are recorded. Hypotheses are labelled.
No section is written before the run that produces it.

---

## Experiment 0 — Environment verification

**Status:** COMPLETE, PASSED
**Objective:** Confirm the hardware and software stack before any modelling.

### Environment
| Component | Value |
|---|---|
| OS | Windows 11 |
| Shell | PowerShell 5.1 (`&&` unsupported; use `;`) |
| Python | 3.12.10, 64-bit |
| PyTorch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| CUDA | 12.8 (driver 12.9) |
| cuDNN | available |
| GPU | NVIDIA RTX 5060 Laptop, Blackwell, sm_120 |
| VRAM | 7.96 GiB |
| System RAM | 16 GB |

### Verified
- CUDA available; GPU detected; sm_120 supported natively.
- GPU matmul, convolution, backward pass, and memory stability all pass.
- Data pipeline: **21 passed, 0 failed, 0 skipped**.
- Model checks pass on both CPU and CUDA.
- Raw dataset integrity matches `data/dataset_manifest.json`:
  220,025 train files / 6,146,398,375 bytes; 57,458 test files / 1,605,089,230 bytes;
  `train_labels.csv` SHA-256 `25d2b938…3b3748a4`.

### VRAM probe (`BaselineCNN`, synthetic tensors, two steps)
| Batch | Peak allocated | Peak reserved | % of VRAM |
|---|---|---|---|
| 32 | 210.5 MiB | 344.0 MiB | 4.2% |
| 64 | 401.1 MiB | 692.0 MiB | 8.5% |
| 128 | 768.8 MiB | 1480.0 MiB | 18.2% |

Batch size 64 selected. The synthetic probe reports 692 MiB; the real training run
measured 756 MiB. Quote 756 MiB when describing the experiment.

### Conclusions
Environment is sound. No CUDA or PyTorch reinstallation is needed or permitted.

---

## Experiment 1 — Baseline CNN (10 epochs)

**Status:** COMPLETE
**Tag:** `baseline_cnn`
**Objective:** Establish a reference point with as few moving parts as possible. Not
intended to be competitive.

### Protocol
| Parameter | Value |
|---|---|
| Architecture | `BaselineCNN`: 3 × (Conv3x3 `bias=False` → BatchNorm → ReLU → MaxPool2) at widths 32/64/128, then AdaptiveAvgPool2d(1) → Dropout(0.2) → Linear(128,1) |
| Output | One raw logit; no sigmoid in the model |
| Parameter count | **93,601** trainable / 93,601 total |
| Input | 96x96 RGB, native (no crop to 32x32, no upscale to 224x224) |
| Preprocessing | `ToTensor` (fixed /255 divisor) |
| Normalisation | ImageNet (0.485,0.456,0.406) / (0.229,0.224,0.225) |
| Train augmentation | D4: hflip p=0.5, vflip p=0.5, rot90 ∈ {0,90,180,270}. Lossless. |
| Val augmentation | none — normalisation only, deterministic |
| Loss | `BCEWithLogitsLoss` |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Scheduler | **none** (constant learning rate) |
| Early stopping | **none** |
| Class weights | none |
| Pretrained weights | none |
| Epochs | 10 (fixed budget) |
| Batch size | 64 |
| Seed | 42 |
| Split | 176,020 train / 44,005 validation, stratified, seed 42 |
| Selection metric | validation ROC-AUC |
| Threshold | 0.5, untuned |
| cuDNN | `benchmark=True` during training |

### Cost
- **Training time:** 13.82 min (828.98 s total; mean 82.9 s/epoch — 62.0 s train, 21.0 s val)
- **Peak VRAM:** 756 MiB reserved (9.3% of 7.96 GiB)
- **Throughput:** ~3,043 img/s train, ~2,174 img/s val

### Per-epoch history
| Epoch | train_loss | val_loss | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 1 | 0.369071 | 0.377136 | 0.925702 | 0.828429 | 0.928720 | 0.624306 | 0.746678 |
| 2 | 0.324667 | 0.712773 | 0.921682 | 0.741120 | 0.617179 | 0.950233 | 0.748321 |
| 3 | 0.288729 | 0.277407 | 0.954076 | 0.890012 | 0.854940 | 0.877293 | 0.865973 |
| 4 | 0.263224 | 0.464646 | 0.957776 | 0.815703 | 0.697202 | 0.963362 | 0.808952 |
| 5 | 0.245148 | 0.218104 | 0.969537 | 0.912942 | 0.937359 | 0.841273 | 0.886720 |
| 6 | 0.230568 | 0.250465 | 0.966327 | 0.897012 | 0.960693 | 0.777535 | 0.859464 |
| 7 | 0.219716 | 0.204967 | 0.974364 | 0.924531 | 0.901140 | 0.913931 | 0.907490 |
| 8 | 0.210472 | 0.216614 | 0.974424 | 0.912396 | 0.966159 | 0.812153 | 0.882487 |
| **9** | **0.204097** | **0.192596** | **0.979272** | 0.923895 | 0.968839 | 0.839084 | 0.899305 |
| 10 | 0.198072 | 0.185448 | 0.978443 | 0.930394 | 0.952650 | 0.871458 | 0.910247 |

Learning rate was 0.001 in every epoch.

### Best epoch: 9

Canonical values, from the deterministic re-evaluation
(`outputs/metrics/baseline_cnn_evaluation.json`, `cudnn_deterministic: true`):

| Metric | Value |
|---|---|
| ROC-AUC | **0.97927192701084** |
| Accuracy | 0.9238950119304624 |
| Precision | 0.9688390774812128 |
| Recall | 0.8390843292375021 |
| F1 | 0.8993054511560781 |
| val_loss | 0.192590115376053 |
| Predicted positive rate | 0.3507783206453812 |

### Confusion matrix (44,005 validation patches, threshold 0.5)
| | predicted 0 | predicted 1 |
|---|---|---|
| **actual 0** | 25,701 | 481 |
| **actual 1** | 2,868 | 14,955 |

### Checkpoint
- **File:** `outputs/checkpoints/baseline_cnn_best.pt` (1,143,890 bytes, git-ignored)
- **SHA-256:** `8123effd9142afe10110742799a4ea9c4050168e34913c03ed244bc18e44d64b`
- Loads with `weights_only=True` and `strict=True`; 0 missing, 0 unexpected keys.
- Training-time recorded ROC-AUC inside the checkpoint: `0.9792722088115786`. The
  deterministic re-evaluation gives `0.97927192701084`. The confusion matrix and the
  other four metrics are identical to full printed precision; only ROC-AUC differs, by
  2.8e-7. Both are measured; the deterministic value is canonical for reporting.

### Reproducibility note (measured)
With `cudnn.benchmark=True`, cuDNN's autotuner selects a convolution algorithm by timing,
and the selection depends on machine load. Two regimes were observed:

| Regime | ROC-AUC | tn | fp | fn | tp |
|---|---|---|---|---|---|
| `cudnn.deterministic=True` | 0.979271927 | 25,701 | 481 | 2,868 | 14,955 |
| `cudnn.benchmark=True` (alternative algorithm) | 0.979268938 | 25,701 | 481 | 2,872 | 14,951 |

Within a single process, repeated passes are **bitwise identical** (max |Δp| = 0.000e+00
over three passes in each regime). Across processes the result can land in either regime.
The gap is 3e-6 in ROC-AUC and 4 of 44,005 samples (0.009%), caused by 12 patches within
0.001 of the threshold and **zero** within 0.0001.

Evaluation now pins deterministic cuDNN, verified byte-identical across three separate
processes. Training deliberately keeps `benchmark=True` for speed.

### Conclusions
1. A 93,601-parameter CNN trained from scratch reaches validation ROC-AUC 0.9793 — a
   strong reference.
2. **The run did not converge.** Training loss was still falling at epoch 10
   (0.3691 → 0.1981) and validation loss reached its minimum at epoch 10 (0.185448),
   below epoch 9's 0.192596. The 10 epochs were a budget, not a convergence point.
3. ROC-AUC peaked at epoch 9 while validation loss kept improving — a divergence between
   ranking quality and calibrated loss.
4. **The operating point is unstable.** ROC-AUC climbed fairly steadily while precision
   and recall lurched: epoch 2 gave precision 0.617 at recall 0.950; epoch 6 gave
   precision 0.961 at recall 0.778. The ranking was learning; where the decision boundary
   sat was not settling. Standard deviation of `val_loss` over the last five epochs was
   0.023, large next to the 0.007 total improvement across those same epochs.
   **HYPOTHESIS:** a constant AdamW rate of 1e-3 held to the final epoch is the cause.
   This is the motivation for Experiment 2 and is not established fact.
5. At threshold 0.5 the model is conservative: 35.08% predicted positive against a true
   rate of 40.50%, trading recall (0.839) for precision (0.969).

### Limitations
- Not converged; the score is not demonstrated to be the architecture's ceiling.
- Threshold never tuned, so accuracy/precision/recall/F1 describe one arbitrary operating
  point.
- No slide/patient metadata exists, so patches from one WSI may span the split.
  Validation is an **upper bound** on cross-slide generalisation. No cross-slide claim
  is made.
- ImageNet normalisation was used for a from-scratch model, although the dataset's own
  channel means (≈0.70/0.55/0.70) are far from ImageNet's. Untested confound.
- **HYPOTHESIS (untested):** the low-texture negative population found in EDA may permit
  a "blank background → negative" shortcut rather than genuine tumour morphology
  detection.

---

## Experiment 2 — Converged Baseline

**Status: READY TO RUN — NOT EXECUTED. NO RESULTS EXIST.**

**Tag:** `converged_baseline_cnn`

### Objective
Determine whether Experiment 1's validation ROC-AUC of 0.97927192701084 was limited by
the 10-epoch constant-learning-rate budget rather than by the capacity of the
93,601-parameter network. Until this is settled, any later claim that a new architecture
beats the baseline is confounded with training length.

### Falsifiable predictions (HYPOTHESES, recorded before the run)
- **H1:** validation ROC-AUC reaches ≥ 0.983.
- **H2:** standard deviation of `val_loss` over the final five epochs falls below 0.010,
  versus a measured 0.023 in Experiment 1.

If H1 fails while H2 holds, that is positive evidence of a real capacity limit. Both
outcomes are informative.

### Locked protocol
| Parameter | Value | vs Experiment 1 |
|---|---|---|
| Architecture | `BaselineCNN` | unchanged |
| Parameter count | 93,601 | unchanged |
| Input | 96x96 RGB, `[B,3,96,96]` | unchanged |
| Preprocessing | `ToTensor` /255 | unchanged |
| Normalisation | **ImageNet** | unchanged |
| Train augmentation | D4: hflip 0.5, vflip 0.5, rot90 | unchanged |
| Val augmentation | normalisation only | unchanged |
| Loss | `BCEWithLogitsLoss` | unchanged |
| Optimizer | AdamW | unchanged |
| Weight decay | 1e-4 | unchanged |
| Peak LR | 1e-3 | unchanged |
| Batch size | 64 | unchanged |
| Seed | 42 | unchanged |
| Class weights | none | unchanged |
| Pretrained weights | none | unchanged |
| Threshold | 0.5, untuned | unchanged |
| Selection metric | validation ROC-AUC | unchanged |
| Split | 176,020 / 44,005, seed 42 | unchanged |
| **Max epochs** | **30** | **was 10** |
| **Scheduler** | **`CosineAnnealingLR`, `T_max=30`, `eta_min=1e-5`, no warmup, stepped once per epoch after validation** | **was none** |
| **Early stopping** | **enabled, patience 7, monitor validation ROC-AUC, mode max** | **was none** |
| **Early-stopping improvement test** | **strict `value > best`; `min_delta` is NOT implemented and is not used** | **was none** |

Early-stopping detail, read from `src/trainer.py` rather than assumed:
`EarlyStopping.__init__` accepts `patience` and nothing else, and `update` tests
`value > self.best`. There is no minimum-delta tolerance anywhere in the class or in
`configs/config.yaml`. That is the same test the baseline already used to decide when to
write a checkpoint, so stopping and model selection cannot disagree: the run always ends
holding the weights that produced `best`. A NaN metric compares False and counts as a bad
epoch. The config's `monitor` and `mode` keys are declarative provenance — the class
hard-codes higher-is-better and the script passes it `metrics.roc_auc`.

### Config snippet
```yaml
experiment:
  name: converged_baseline_cnn

training:
  epochs: 30
  batch_size: 64
  learning_rate: 0.001
  weight_decay: 0.0001
  optimizer: adamw
  loss: bce_with_logits
  seed: 42
  monitor_metric: val_roc_auc
  threshold: 0.5
  scheduler:
    name: cosine_annealing
    t_max: 30
    eta_min: 0.00001
    step_per: epoch
  early_stopping:
    enabled: true
    patience: 7
    monitor: val_roc_auc
    mode: max
```

### Planned learning-rate trajectory (measured from the closed form, not from a run)
Each value is the rate the epoch is trained at. Max deviation from the analytic cosine
across all 30 steps: **1.084e-19**.

| Epoch | LR | Epoch | LR | Epoch | LR |
|---|---|---|---|---|---|
| 1 | 0.00100000 | 11 | 0.00075250 | 21 | 0.00025750 |
| 2 | 0.00099729 | 12 | 0.00070633 | 22 | 0.00021405 |
| 3 | 0.00098918 | 13 | 0.00065796 | 23 | 0.00017378 |
| 4 | 0.00097577 | 14 | 0.00060792 | 24 | 0.00013714 |
| 5 | 0.00095721 | 15 | 0.00055674 | 25 | 0.00010454 |
| 6 | 0.00093368 | 16 | 0.00050500 | 26 | 0.00007632 |
| 7 | 0.00090546 | 17 | 0.00045326 | 27 | 0.00005279 |
| 8 | 0.00087286 | 18 | 0.00040208 | 28 | 0.00003423 |
| 9 | 0.00083622 | 19 | 0.00035204 | 29 | 0.00002082 |
| 10 | 0.00079595 | 20 | 0.00030367 | 30 | 0.00001271 |

`eta_min` (1e-5) is reached only after the 30th step, i.e. it would be epoch 31's rate
and is never used for training.

### Expected cost (extrapolated, not measured at 30 epochs)
- Runtime: ~41 minutes (30 × 82.9 s measured per-epoch). Less if early stopping fires.
- Peak VRAM: ~760 MiB. The baseline measured 756 MiB; the 3-epoch smoke run measured
  764 MiB.

### Pre-run verification (COMPLETE, all passed)
- Cosine schedule matches the closed form over all 30 steps; starts at exactly 1e-3,
  reaches exactly 1e-5, monotonically decreasing.
- Early stopping does not fire at patience−1, fires exactly at patience, resets on a new
  best, treats NaN as no improvement.
- 3-epoch end-to-end run on 4,000 train / 2,000 val, `cuda:0`, 764 MiB peak; recorded
  rates 0.00100000 → 0.00099729 → 0.00098918; all metrics finite.
- Checkpoint carries every required key; scheduler state round-trips under
  `weights_only=True`; rebuild from `model_kwargs` loads `strict=True` with zero
  mismatches; 93,601 parameters; no NaN or Inf in the state_dict.
- Training subprocess stderr was empty — no scheduler-ordering warning, confirming
  `optimizer.step()` precedes `scheduler.step()`.
- Original baseline verified unchanged: exact metric match and identical checkpoint hash.

The smoke run's ROC-AUC (~0.895 on 4,000 images over 3 epochs) is plumbing evidence only
and is **not** a scientific result.

### Fairness statement
Three variables move together, so a positive result demonstrates that the combination
helps — not which component earned the credit. It will NOT be claimed that cosine
annealing specifically caused any gain. This is accepted deliberately: the question is
whether the 10-epoch ceiling was real.

### Note on a potential future variant
**Potential future variant: EarlyStopping with `min_delta = 1e-5`. Not used in the official
experiment.** It is not implemented in `src/trainer.py`, is not present in
`configs/config.yaml`, and forms no part of this protocol. The motivation for considering
it is that measured cuDNN autotuner jitter moves ROC-AUC by roughly 3e-6, so a gain that
small is numerical noise rather than learning, yet under a strict `>` test it resets the
patience counter. Whether to adopt it will be decided **after** this experiment, from its
measured epoch-to-epoch ROC-AUC deltas, and would require deciding whether the checkpoint
criterion moves with it. See `docs/ARCHITECTURE.md` section 12 and the TODO in
`docs/ROADMAP.md`.

### Results

**NOT YET RUN. No metrics, no checkpoint, no conclusions. Nothing below is filled in.**

To be completed from `outputs/metrics/converged_baseline_cnn_evaluation.json` (canonical,
deterministic cuDNN) and `outputs/metrics/converged_baseline_cnn_summary.json`.

#### Cost
- Training time: _pending_
- Mean seconds per epoch: _pending_
- Peak VRAM: _pending_
- Epochs run vs allowed, and whether early stopping fired: _pending_

#### Per-epoch history
_pending — to be transcribed from `converged_baseline_cnn_history.csv` (16 columns)._

| Epoch | train_loss | val_loss | ROC-AUC | Accuracy | Precision | Recall | F1 | LR |
|---|---|---|---|---|---|---|---|---|
| _pending_ | | | | | | | | |

#### Best epoch
_pending._

| Metric | Value |
|---|---|
| ROC-AUC | _pending_ |
| Accuracy | _pending_ |
| Precision | _pending_ |
| Recall | _pending_ |
| F1 | _pending_ |
| val_loss | _pending_ |
| Predicted positive rate | _pending_ |

#### Confusion matrix (44,005 validation patches, threshold 0.5)
_pending._

#### Checkpoint
- File, byte size, SHA-256: _pending_
- `weights_only=True` + `strict=True` load result: _pending_

#### Verdict on the recorded hypotheses
- **H1** (validation ROC-AUC >= 0.983): _pending_
- **H2** (std of `val_loss` over the final five epochs < 0.010, vs 0.023 in Experiment 1):
  _pending_

#### Conclusions
_pending — not to be written before the run that produces them._

#### Limitations
_pending. The following are known in advance and will apply regardless of outcome: three
variables moved together, so no single-component causal claim is available; no
slide/patient metadata exists, so validation remains an upper bound on cross-slide
generalisation; ImageNet normalisation on a from-scratch model remains an untested
confound; the threshold stays untuned at 0.5._

### Commands
```powershell
.\.venv\Scripts\python.exe scripts\train_baseline.py
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --tag converged_baseline_cnn
```