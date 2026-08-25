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
4. **The operating-point metrics are unstable.** Threshold-dependent metrics at the fixed,
   untuned 0.5 threshold varied substantially between epochs: epoch 2 gave precision 0.617
   at recall 0.950; epoch 6 gave precision 0.961 at recall 0.778, while ROC-AUC climbed
   fairly steadily over the same span. What is measured is variation in threshold-dependent
   metrics, not a directly observed movement of a learned decision boundary. Standard
   deviation of `val_loss` over the last five epochs was 0.023, large next to the 0.007
   total improvement across those same epochs.
   **HYPOTHESIS:** a constant AdamW rate of 1e-3 held to the final epoch is the cause.
   This is the motivation for Experiment 2 and is not established fact.
5. At threshold 0.5 the model is conservative: 35.08% predicted positive against a true
   rate of 40.50%, trading recall (0.839) for precision (0.969).

### Limitations
- Not converged; the score is not demonstrated to be the architecture's ceiling.
- Threshold never tuned, so accuracy/precision/recall/F1 describe one arbitrary operating
  point.
- No slide/patient metadata exists, so whether patches from one WSI span the split cannot
  be checked. Because that metadata is unavailable, the random patch split **may produce
  an optimistic validation estimate** and does not measure independent cross-slide
  generalisation. No cross-slide claim is made.
- ImageNet normalisation was used for a from-scratch model, although the dataset's own
  channel means (≈0.70/0.55/0.70) are far from ImageNet's. Untested at the time of this
  experiment. Experiment 3 later tested dataset-specific statistics under the *converged*
  from-scratch protocol, not under this 10-epoch protocol.
- **HYPOTHESIS (untested):** the low-texture negative population found in EDA may permit
  a "blank background → negative" shortcut rather than genuine tumour morphology
  detection.

---

## Experiment 2 — Converged Baseline

**Status: COMPLETE. Executed 20-21 August 2026. Results measured and recorded below.**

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

### Expected cost (PREDICTION recorded before the run — see Results for what was measured)
- Runtime: ~41 minutes (30 × 82.9 s measured per-epoch). Less if early stopping fires.
- Peak VRAM: ~760 MiB. The baseline measured 756 MiB; the 3-epoch smoke run measured
  764 MiB.

The VRAM prediction held. The runtime prediction did **not**: the run took 57.08 minutes.
Recorded and analysed under "Measured surprise" below.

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

**MEASURED FACTS.** Canonical values come from
`outputs/metrics/converged_baseline_cnn_evaluation.json` (`cudnn_deterministic: true`).
Per-epoch values come from `converged_baseline_cnn_history.csv`; run-level values from
`converged_baseline_cnn_summary.json`.

#### Run-level outcome
| Quantity | Value |
|---|---|
| Epochs trained | **30 of 30 allowed** |
| `stopped_early` | **false — early stopping did NOT fire** |
| Worst bad-epoch streak | **2** (epoch 15), against patience 7 |
| Best epoch | **30 — the final epoch of the budget** |
| Best validation ROC-AUC (canonical, deterministic) | **0.9876535381681399** |
| Best validation ROC-AUC (training-time, `benchmark=True`) | 0.9876496240308834 |
| Learning rate epoch 30 trained at | 1.2711661792704668e-05 |
| Scheduler rate after the 30th step | 1e-05 (`eta_min`, never used to train) |

#### Cost (measured)
- **Training time: 3,424.87 s = 57.08 min** for 30 epochs.
- Train phase 2,587.9 s total, mean **86.3 s/epoch** (min 57.09, max 151.6).
- Validation phase 836.2 s total, mean **27.9 s/epoch**.
- **Peak VRAM: 744 MiB reserved**, flat across all 30 epochs — 9.1% of 7.96 GiB.

#### Per-epoch history
Learning rate is the rate the epoch was trained at. `bad` is
`epochs_without_improvement`.

| Epoch | LR | train_loss | val_loss | ROC-AUC | Accuracy | Precision | Recall | F1 | bad |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.00100000 | 0.369158 | 0.375803 | 0.926478 | 0.828860 | 0.929980 | 0.624474 | 0.747206 | 0 |
| 2 | 0.00099729 | 0.324763 | 0.731013 | 0.921976 | 0.737098 | 0.612855 | 0.952758 | 0.745909 | 1 |
| 3 | 0.00098918 | 0.287974 | 0.281989 | 0.953182 | 0.888308 | 0.849848 | 0.879650 | 0.864492 | 0 |
| 4 | 0.00097577 | 0.262900 | 0.418634 | 0.957615 | 0.835155 | 0.724576 | 0.956629 | 0.824588 | 0 |
| 5 | 0.00095721 | 0.245156 | 0.217168 | 0.970396 | 0.912260 | 0.941110 | 0.835662 | 0.885257 | 0 |
| 6 | 0.00093368 | 0.230887 | 0.238116 | 0.965626 | 0.904215 | 0.949406 | 0.806486 | 0.872129 | 1 |
| 7 | 0.00090546 | 0.219584 | 0.214824 | 0.973848 | 0.920145 | 0.886208 | 0.921113 | 0.903323 | 0 |
| 8 | 0.00087286 | 0.210142 | 0.216483 | 0.974907 | 0.912124 | 0.967068 | 0.810638 | 0.881971 | 0 |
| 9 | 0.00083622 | 0.202955 | 0.182685 | 0.979437 | 0.928735 | 0.959399 | 0.860461 | 0.907241 | 0 |
| 10 | 0.00079595 | 0.196975 | 0.185423 | 0.978041 | 0.930462 | 0.948315 | 0.876059 | 0.910756 | 1 |
| 11 | 0.00075250 | 0.190228 | 0.173810 | 0.980239 | 0.935326 | 0.947422 | 0.889693 | 0.917650 | 0 |
| 12 | 0.00070633 | 0.186052 | 0.181015 | 0.981802 | 0.928508 | 0.971960 | 0.847949 | 0.905729 | 0 |
| 13 | 0.00065796 | 0.181999 | 0.167178 | 0.982303 | 0.936507 | 0.959518 | 0.880379 | 0.918247 | 0 |
| 14 | 0.00060792 | 0.179230 | 0.183826 | 0.981883 | 0.932144 | 0.900416 | 0.935982 | 0.917854 | 1 |
| 15 | 0.00055674 | 0.173366 | 0.189615 | 0.978995 | 0.925031 | 0.968456 | 0.842339 | 0.901005 | 2 |
| **16** | 0.00050500 | 0.172295 | 0.153956 | **0.983954** | 0.943847 | 0.951583 | 0.907535 | 0.929037 | 0 |
| 17 | 0.00045326 | 0.168556 | 0.156645 | 0.984549 | 0.941098 | 0.966208 | 0.885541 | 0.924117 | 0 |
| 18 | 0.00040208 | 0.167090 | 0.149629 | 0.985334 | 0.946052 | 0.945962 | 0.919318 | 0.932449 | 0 |
| 19 | 0.00035204 | 0.163052 | 0.150266 | 0.985453 | 0.944211 | 0.964964 | 0.894743 | 0.928528 | 0 |
| 20 | 0.00030367 | 0.161530 | 0.151581 | 0.985396 | 0.945324 | 0.936668 | 0.927734 | 0.932180 | 1 |
| 21 | 0.00025750 | 0.159793 | 0.152789 | 0.985736 | 0.942438 | 0.970230 | 0.885036 | 0.925677 | 0 |
| 22 | 0.00021405 | 0.157584 | 0.144851 | 0.986920 | 0.945529 | 0.968477 | 0.894631 | 0.930090 | 0 |
| 23 | 0.00017378 | 0.155710 | 0.146114 | 0.986252 | 0.946688 | 0.939513 | 0.928127 | 0.933785 | 1 |
| 24 | 0.00013714 | 0.155089 | 0.140468 | 0.987116 | 0.950278 | 0.951591 | 0.924255 | 0.937724 | 0 |
| 25 | 0.00010454 | 0.153217 | 0.139714 | 0.987316 | 0.948301 | 0.962518 | 0.907704 | 0.934307 | 0 |
| 26 | 0.00007632 | 0.152000 | 0.140227 | 0.987400 | 0.948324 | 0.966909 | 0.903327 | 0.934037 | 0 |
| 27 | 0.00005279 | 0.151336 | 0.138172 | 0.987450 | 0.950278 | 0.959286 | 0.916120 | 0.937206 | 0 |
| 28 | 0.00003423 | 0.150002 | 0.137688 | 0.987479 | 0.950233 | 0.959659 | 0.915615 | 0.937120 | 0 |
| 29 | 0.00002082 | 0.150143 | 0.137202 | 0.987560 | 0.951051 | 0.957382 | 0.920103 | 0.938373 | 0 |
| **30** | 0.00001271 | 0.149767 | 0.136955 | **0.987650** | 0.950960 | 0.955881 | 0.921450 | 0.938350 | 0 |

Epoch 16 is marked because it is where H1's 0.983 threshold was first crossed. Epoch 30 is
marked because it is the selected best.

#### Best epoch: 30 of 30

Canonical values, from the deterministic re-evaluation
(`outputs/metrics/converged_baseline_cnn_evaluation.json`, `cudnn_deterministic: true`):

| Metric | Value |
|---|---|
| ROC-AUC | **0.9876535381681399** |
| Accuracy | 0.950982842858766 |
| Precision | 0.9557249243658367 |
| Recall | 0.921674241149077 |
| F1 | 0.9383907914655394 |
| val_loss | 0.13695210034556585 |
| Predicted positive rate | 0.39059197818429725 |

#### Confusion matrix (44,005 validation patches, threshold 0.5)
| | predicted 0 | predicted 1 |
|---|---|---|
| **actual 0** | 25,421 | 761 |
| **actual 1** | 1,396 | 16,427 |

Predicted positive rate 39.06% against a true rate of 40.50%.

**Note on the two confusion matrices for epoch 30.** The history CSV records the
training-time validation pass under `cudnn.benchmark=True` as
tn=25,424 fp=758 fn=1,400 tp=16,423 with ROC-AUC 0.98765, while the deterministic
re-evaluation above gives tn=25,421 fp=761 fn=1,396 tp=16,427 with ROC-AUC
0.9876535381681399. The two differ by 3-4 of 44,005 samples and by 3.9e-6 in ROC-AUC.
This is the **same autotuner effect measured in Experiment 1** (3e-6, 4 samples), not a
defect. The deterministic values are canonical for reporting; the history CSV values are
what training saw when it selected the checkpoint.

#### Checkpoint
- **File:** `outputs/checkpoints/converged_baseline_cnn_best.pt` (1,145,504 bytes,
  git-ignored)
- **SHA-256:** `bd683b125f43e17108e1460e859a7fa6845486267f6fede19f2a4b732cebfd6e`
- Loads with `weights_only=True` and `strict=True`: **0 missing, 0 unexpected keys**,
  93,601 trainable parameters, all weights finite.
- `torch_version` stored as the plain string `'2.11.0+cu128'`.
- Scheduler state present: `T_max=30`, `eta_min=1e-05`, `last_epoch=29`. The 29 is correct
  and not an off-by-one: the checkpoint is written before that epoch's `scheduler.step()`.
- `early_stopping_state`: `{patience: 7, best: 0.9876496240308834, best_epoch: 30,
  num_bad_epochs: 0}`.
- Recorded `determinism`: `{cudnn_benchmark: true, cudnn_deterministic: false}` — training,
  as intended.

#### Reproducibility (measured)
- Two independent evaluation processes produced a **byte-identical** evaluation JSON,
  SHA-256 `33B93790F33465E8E534411B4F7A8E3B1FD5728F2054281A1EEB521115548D15`.
- The committed baseline was not disturbed: `baseline_cnn_best.pt` still hashes to
  `8123effd9142afe10110742799a4ea9c4050168e34913c03ed244bc18e44d64b`, and no
  `baseline_cnn_*` metrics file was modified.
- Training remains non-deterministic across processes by design (`benchmark=True`), so a
  re-run will not be bitwise identical. Reported metrics come from the fixed checkpoint
  under deterministic cuDNN and are reproducible.

#### Comparison against Experiment 1
Both columns are deterministic re-evaluations of a saved checkpoint on the same 44,005
validation patches at threshold 0.5.

| Metric | Experiment 1 (epoch 9/10) | Experiment 2 (epoch 30/30) | Change |
|---|---|---|---|
| ROC-AUC | 0.97927192701084 | **0.9876535381681399** | **+0.0083816111572999** (+0.86%) |
| val_loss | 0.192590 | 0.136952 | −0.055638 |
| Accuracy | 0.923895 | 0.950983 | +2.71 pp |
| Precision | 0.968839 | 0.955725 | −1.31 pp |
| Recall | 0.839084 | 0.921674 | **+8.26 pp** |
| F1 | 0.899305 | 0.938391 | +3.91 pp |
| False negatives | 2,868 | **1,396** | −51.3% |
| False positives | 481 | 761 | +58.2% |
| Predicted positive rate | 35.08% | 39.06% | true rate 40.50% |

ROC-AUC's distance from 1.0 fell from 0.02072807298916 to 0.0123464618318601 — **about
40.4% of the remaining gap closed** by the combined training-protocol change alone.

#### Verdict on the recorded hypotheses

**H1 — validation ROC-AUC >= 0.983: PASS (MEASURED).**
Reached 0.983954 at **epoch 16** and finished at 0.987650. The threshold was cleared with
14 epochs of budget still remaining.

**H2 — population std of `val_loss` over the final five epochs < 0.010: PASS (MEASURED).**
Final five values (epochs 26-30): 0.140227, 0.138172, 0.137688, 0.137202, 0.136955.
Population std **0.001166** (sample std 0.001304), against **0.022857** for Experiment 1's
last five epochs — a **19.6x reduction in volatility**.

Both hypotheses were recorded before the run and both passed.

#### Conclusions

MEASURED FACTS:
1. The same 93,601-parameter architecture, on the same split with the same preprocessing,
   reached validation ROC-AUC **0.9876535381681399** when given 30 epochs with cosine
   annealing, versus 0.97927192701084 at 10 epochs with a constant rate.
2. Validation-loss volatility over the final five epochs fell from 0.022857 to 0.001166.
3. False negatives fell from 2,868 to 1,396 while false positives rose from 481 to 761, at
   the same untuned 0.5 threshold.
4. **Early stopping did not fire.** `stopped_early` is false, the worst streak was 2 bad
   epochs against patience 7, and the run used its full 30-epoch budget.
5. **The best epoch was epoch 30 — the last one.** ROC-AUC was still rising over the final
   four epochs: 0.987450, 0.987479, 0.987560, 0.987650.
6. Epoch 30 trained at 1.2711661792704668e-05, about **1.27% of the 1e-3 peak**.

INTERPRETATION:
7. **0.97927192701084 was not an established architecture-capacity ceiling.** The
   architecture and every data-related factor were held fixed while the combined training
   protocol changed, and the score moved to 0.9876535381681399. The earlier score therefore
   depended on the original 10-epoch constant-LR protocol rather than on the capacity of
   the network. The experiment cannot separate the effect of the additional epochs from
   that of the cosine schedule, and early stopping was configured but did not fire. This
   retires the confound that would otherwise have contaminated every later architecture
   comparison.
8. H2 measures one quantity: the population std of `val_loss` over the final five epochs,
   which fell from 0.022857 to 0.001166 under the combined protocol. That reduction is
   consistent with Experiment 1's conclusion 4, which was explicitly labelled a HYPOTHESIS
   at the time, but it does not confirm it. Three variables moved together, so the
   reduction cannot be attributed to learning-rate decay specifically, and a smaller
   `val_loss` std is not itself a measurement of where the decision boundary sits. That
   hypothesis remains untested.
9. The run reached 0.9876535381681399 and the best epoch was the final epoch, so **no hard
   architecture ceiling was established.** The related measurement is item 6: the learning
   rate was near `eta_min`, so the LR schedule was nearly exhausted. That describes how
   much of the schedule remained; it does not establish how much additional performance a
   longer schedule could produce.
10. Any future claim that a new architecture beats the baseline must be measured against
    **0.9876535381681399**, not against 0.97927192701084.

#### Limitations
- **Attribution is impossible between the three changed variables.** Epoch budget, learning
  rate schedule, and early stopping all moved together. The result demonstrates that the
  *combination* helps. It is **NOT** evidence that cosine annealing specifically caused the
  gain, and no such claim is made.
- **Early stopping remains an untested safety mechanism.** It never fired, so patience 7 has
  not been exercised in anger by any experiment in this project.
- **No hard ceiling was demonstrated** (see conclusion 9). Best epoch was the final epoch.
- **`min_delta` is NOT implemented.** `EarlyStopping.__init__` takes `patience` only and
  `update` tests a strict `value > best`. The proposed `min_delta = 1e-5` formed no part of
  this experiment. Whether to adopt it can now be decided against this run's measured
  epoch-to-epoch deltas.
- **Extending `T_max` beyond 30 would be a NEW experiment**, with its own hypothesis and its
  own entry in this log. It is not a continuation of Experiment 2, and Experiment 2's
  numbers must not be quoted as though they came from a longer schedule.
- **No slide/patient metadata exists**, so the random patch split **may produce an
  optimistic validation estimate** and does not measure independent cross-slide
  generalisation. No cross-slide claim is made.
- **ImageNet normalisation on a from-scratch model was an untested confound at the time of
  this experiment.** Experiment 3 later tested it under the same protocol; see that section.
  At the time of Experiment 2 the dataset's own channel means were known only approximately
  (~0.70 / 0.55 / 0.70) from EDA.
- **The threshold was not tuned.** Accuracy, precision, recall, and F1 describe the single
  arbitrary 0.5 operating point. The improved recall is a by-product of better ranking, not
  of any threshold decision.
- Validation performance is not Kaggle test performance. The test set was never touched.

#### Measured surprise: runtime

MEASURED FACTS:
- The run took **57.08 min** against a predicted ~41 min.
- Per-epoch train time was **not** a smooth ramp. Epochs 1-5 took 64.96, 59.80, 58.54,
  58.33, 58.29 s. Epoch 18 spiked to 145.87 s, then **epoch 19 returned to 60.22 s**.
  From epoch 23 onward it stayed high: 141.52, 137.74, 136.42, 138.39, 140.51, 148.79,
  151.60, 145.09 s.
- Validation time followed the same shape, rising from ~20 s to ~38-45 s.
- **Peak VRAM stayed flat at 744 MiB** for every epoch.

UNVERIFIED HYPOTHESIS (requires measurement before it may be stated as fact):
- Something outside the training graph changed the achievable throughput mid-run. Flat VRAM
  and an unchanged model make a GPU-memory explanation unlikely, and the epoch-18-then-19
  recovery is inconsistent with a monotonic cause. Candidate explanations include host-side
  data-loading contention and thermal behaviour, but **neither was measured and neither may
  be reported as the cause.** Diagnosing it needs instrumentation (per-phase timing, GPU
  clocks and temperature, host CPU and disk load) that this run did not collect.
- Relevance: the ~82.9 s/epoch figure used to budget experiments is no longer safe to
  extrapolate from. This matters for sizing the transfer-learning phase, where per-epoch
  cost will be substantially higher.

#### Artifacts
| Path | Notes |
|---|---|
| `outputs/checkpoints/converged_baseline_cnn_best.pt` | git-ignored by policy; SHA-256 `bd683b12…2cebfd6e` |
| `outputs/metrics/converged_baseline_cnn_history.csv` | 30 rows x 16 columns |
| `outputs/metrics/converged_baseline_cnn_summary.json` | best metric, epochs run vs allowed, `stopped_early`, early-stopping state, full config, full history |
| `outputs/metrics/converged_baseline_cnn_evaluation.json` | canonical deterministic metrics; SHA-256 `33B93790…548D15` |

### Commands
```powershell
.\.venv\Scripts\python.exe scripts\train_baseline.py
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --tag converged_baseline_cnn
```

---

## Experiment 3 — Dataset-specific normalization

**Status: COMPLETE.** Canonical evidence is the clean restarted run. An earlier attempt was
stopped by an external computer shutdown after one completed epoch; that attempt is
**NON-CANONICAL**, was deleted before a clean epoch-1 restart, and is **excluded from all
conclusions**. Its ROC-AUC is not a result and is not recorded here.

**Tag:** `dataset_normalized_baseline_cnn`
**Phase:** Phase 4

### Objective
Test whether normalising with this dataset's own train-split channel statistics beats
ImageNet statistics for a from-scratch `BaselineCNN` under the locked Phase 3 protocol.
Every prior result used ImageNet values. The statistics themselves were measured before
this experiment (176,020 training images only) and frozen in
`data/train_normalization_stats.json`.

### Interrupted attempt (excluded)

An external shutdown stopped the first launch after **one completed epoch**. A checkpoint
and a one-row history file existed; no summary and no evaluation JSON were written. Those
artifacts were labelled non-canonical, were **not** resumed (the entry point does not
restore complete RNG / DataLoader / epoch-loop state), and were deleted by an authorized
`--force` restart from epoch 1. Nothing from that attempt is used below.

### Locked protocol — one scientific variable

`data.normalization`: `imagenet` → `histopathology_train`. `experiment.name` also changed,
because it names artifacts; that is metadata, not a scientific variable.

| Parameter | Value | vs Experiment 2 |
|---|---|---|
| Architecture | `BaselineCNN` | unchanged |
| Parameter count | 93,601 | unchanged |
| Input | 96x96 RGB, native | unchanged |
| Preprocessing | `ToTensor` /255 | unchanged |
| **Normalisation** | **`histopathology_train`**, train-split mean/std below | **was ImageNet** |
| Train augmentation | D4: hflip 0.5, vflip 0.5, rot90 | unchanged |
| Val augmentation | none — normalisation only, deterministic | unchanged |
| Loss | `BCEWithLogitsLoss` | unchanged |
| Optimizer | AdamW, peak LR 1e-3, weight decay 1e-4 | unchanged |
| Scheduler | `CosineAnnealingLR`, `T_max=30`, `eta_min=1e-5`, step per epoch after validation | unchanged |
| Early stopping | patience 7 on validation ROC-AUC, strict `>` | unchanged |
| Class weights | none | unchanged |
| Pretrained weights | none | unchanged |
| Max epochs | 30 | unchanged |
| Batch size | 64 | unchanged |
| Seed | 42 | unchanged |
| Split | 176,020 / 44,005, seed 42 | unchanged |
| Selection metric | validation ROC-AUC | unchanged |
| Threshold | 0.5, untuned | unchanged |

Frozen preset, transcribed from `data/train_normalization_stats.json` (SHA-256
`dafd2c1a…3f061008`), `/255` scale, population std `ddof=0`, 176,020 images,
1,622,200,320 pixels per channel:

| Channel | Mean | Std |
|---|---|---|
| R | 0.7024460239166962 | 0.2388996638676132 |
| G | 0.5461419992598114 | 0.28211615740727636 |
| B | 0.696436132758011 | 0.216240679534569 |

The estimator saw only training pixels. The same frozen transform was applied to
validation. That is not leakage.

### Preregistered decision rule

Recorded before the run. **Reference:** Experiment 2 canonical deterministic validation
ROC-AUC **0.9876535381681399**. `delta` = this experiment's deterministic validation
ROC-AUC minus that number.

| Outcome | Condition | Decision |
|---|---|---|
| Practical improvement | `delta >= +0.0010` (ROC-AUC >= 0.9886535381681399) | Adopt `histopathology_train` for future from-scratch runs |
| No practically meaningful difference | `abs(delta) < 0.0010` | Retain ImageNet normalisation as the incumbent |
| Practical degradation | `delta <= -0.0010` | Reject; ImageNet stands |

The continuous delta is reported in every case. This is a **practical decision threshold,
not a significance test.** Deterministic evaluation jitter (~3e-6) is far below the band.
**Training-run variance has not been estimated.** One seed cannot establish statistical
equivalence or a population-level causal effect. The experiment tests normalisation only
under this from-scratch protocol. It does **not** determine preprocessing for
ImageNet-pretrained ResNets.

### Results

**MEASURED FACTS.** Canonical values come from
`outputs/metrics/dataset_normalized_baseline_cnn_evaluation.json`
(`cudnn_deterministic: true`). Per-epoch values come from
`dataset_normalized_baseline_cnn_history.csv`; run-level values from
`dataset_normalized_baseline_cnn_summary.json`.

#### Run-level outcome
| Quantity | Value |
|---|---|
| Epochs trained | **30 of 30 allowed** |
| `stopped_early` | **false — early stopping did NOT fire** |
| Worst bad-epoch streak | **2** (epochs 9 and, separately, later 1-epoch dips), against patience 7 |
| Best epoch | **30 — the final epoch of the budget** |
| Best validation ROC-AUC (canonical, deterministic) | **0.9876085411262334** |
| Best validation ROC-AUC (training-time, `benchmark=True`) | 0.9876086804193742 |
| Learning rate epoch 30 trained at | 1.2711661792704668e-05 |
| Scheduler `last_epoch` in the checkpoint | 29 (written before that epoch's `scheduler.step()`) |

#### Cost (measured)
- **Training time: 3,981.4934621 s = 66.36 min** for 30 epochs.
- **Peak reserved VRAM: 616 MiB**, reported every epoch.

These are facts about this run. They differ from Experiment 2's 57.08 min / 744 MiB.
**That difference is not attributed to normalisation.** Host load, autotuner timing, and
the earlier unmeasured throughput drift are all untested alternative explanations.

#### Per-epoch history
Learning rate is the rate the epoch was trained at. `bad` is
`epochs_without_improvement`. ROC-AUC values below are training-time (`benchmark=True`).

| Epoch | LR | train_loss | val_loss | ROC-AUC | bad |
|---|---|---|---|---|---|
| 1 | 0.00100000 | 0.368274 | 0.364526 | 0.929108 | 0 |
| 2 | 0.00099729 | 0.321444 | 0.528966 | 0.931365 | 0 |
| 3 | 0.00098918 | 0.285886 | 0.276449 | 0.952299 | 0 |
| 4 | 0.00097577 | 0.260714 | 0.472335 | 0.951970 | 1 |
| 5 | 0.00095721 | 0.242468 | 0.215391 | 0.970302 | 0 |
| 6 | 0.00093368 | 0.227990 | 0.204754 | 0.972574 | 0 |
| 7 | 0.00090546 | 0.217512 | 0.193840 | 0.975061 | 0 |
| 8 | 0.00087286 | 0.209097 | 0.232180 | 0.973475 | 1 |
| 9 | 0.00083622 | 0.201194 | 0.233306 | 0.973876 | 2 |
| 10 | 0.00079595 | 0.196045 | 0.187197 | 0.979055 | 0 |
| 11 | 0.00075250 | 0.189762 | 0.169525 | 0.981785 | 0 |
| 12 | 0.00070633 | 0.185416 | 0.174659 | 0.980959 | 1 |
| 13 | 0.00065796 | 0.182081 | 0.165289 | 0.981900 | 0 |
| 14 | 0.00060792 | 0.178391 | 0.168273 | 0.982275 | 0 |
| 15 | 0.00055674 | 0.173786 | 0.161044 | 0.983142 | 0 |
| 16 | 0.00050500 | 0.171921 | 0.153615 | 0.984248 | 0 |
| 17 | 0.00045326 | 0.168942 | 0.152845 | 0.984644 | 0 |
| 18 | 0.00040208 | 0.167329 | 0.151242 | 0.985117 | 0 |
| 19 | 0.00035204 | 0.162757 | 0.148878 | 0.985793 | 0 |
| 20 | 0.00030367 | 0.161231 | 0.149056 | 0.985830 | 0 |
| 21 | 0.00025750 | 0.159672 | 0.149006 | 0.986216 | 0 |
| 22 | 0.00021405 | 0.157573 | 0.147386 | 0.986915 | 0 |
| 23 | 0.00017378 | 0.155459 | 0.143438 | 0.986527 | 1 |
| 24 | 0.00013714 | 0.154179 | 0.141247 | 0.986959 | 0 |
| 25 | 0.00010454 | 0.152917 | 0.140863 | 0.986916 | 1 |
| 26 | 0.00007632 | 0.151697 | 0.140983 | 0.987337 | 0 |
| 27 | 0.00005279 | 0.151195 | 0.138803 | 0.987478 | 0 |
| 28 | 0.00003423 | 0.149586 | 0.138133 | 0.987506 | 0 |
| 29 | 0.00002082 | 0.149719 | 0.137727 | 0.987579 | 0 |
| **30** | **0.00001271** | 0.149693 | 0.137833 | **0.987609** | 0 |

#### Best epoch: 30 of 30

Canonical values, from the deterministic re-evaluation
(`outputs/metrics/dataset_normalized_baseline_cnn_evaluation.json`,
`cudnn_deterministic: true`):

| Metric | Value |
|---|---|
| ROC-AUC | **0.9876085411262334** |
| Accuracy | 0.950505624360868 |
| Precision | 0.9540309942538743 |
| Recall | 0.9222353139202154 |
| F1 | 0.937863745292708 |
| val_loss | 0.13783363151341702 |
| Predicted positive rate | 0.3915236904897171 |

#### Confusion matrix (44,005 validation patches, threshold 0.5)
| | predicted 0 | predicted 1 |
|---|---|---|
| **actual 0** | 25,390 | 792 |
| **actual 1** | 1,386 | 16,437 |

On this run the epoch-30 history CSV confusion matrix matches the deterministic
evaluation exactly (tn/fp/fn/tp = 25,390 / 792 / 1,386 / 16,437). Training-time ROC-AUC
0.9876086804193742 differs from the deterministic value by 1.4e-7. Quote the
deterministic ROC-AUC.

Two independent evaluation processes produced a **byte-identical** evaluation JSON,
SHA-256 `446e106af687c85425bb7b36dbbf04d4c3fdceafc08c0c6798056cc26dafe296`.

#### Checkpoint
- **File:** `outputs/checkpoints/dataset_normalized_baseline_cnn_best.pt` (1,146,099 bytes,
  git-ignored)
- **SHA-256:** `d1d532a29a6aa0b8631f6e9e4076f53c8a57e75f1e0bdeeaf2b5ec0c6fe52175`
- Loads with `weights_only=True` and `strict=True`: 0 missing, 0 unexpected keys, 93,601
  trainable parameters, all weights finite.
- `config.data.normalization` is `histopathology_train`; resolving that preset matches the
  train-normalization artifact bit for bit.
- Scheduler state: `T_max=30`, `eta_min=1e-05`, `last_epoch=29`.
- Recorded determinism: `{cudnn_benchmark: true, cudnn_deterministic: false}` — training,
  as intended.

#### Comparison against Experiment 2 and the decision rule

Both columns are deterministic re-evaluations of a saved checkpoint on the same 44,005
validation patches at threshold 0.5.

| Metric | Experiment 2 (ImageNet) | Experiment 3 (`histopathology_train`) |
|---|---|---|
| ROC-AUC | **0.9876535381681399** | 0.9876085411262334 |
| val_loss | 0.136952 | 0.137834 |
| Accuracy | 0.950983 | 0.950506 |
| Precision | 0.955725 | 0.954031 |
| Recall | 0.921674 | 0.922235 |
| F1 | 0.938391 | 0.937864 |
| Confusion (tn/fp/fn/tp) | 25,421 / 761 / 1,396 / 16,427 | 25,390 / 792 / 1,386 / 16,437 |

**delta = 0.9876085411262334 − 0.9876535381681399 = −4.499704190652487e-05**

**Decision: no practically meaningful difference**, because `abs(delta) < 0.0010`.
Dataset-specific normalisation **did not meet the practical improvement threshold** of
+0.0010 (ROC-AUC 0.9886535381681399). **ImageNet normalisation is retained as the
incumbent.** After this experiment the project reference remained
**0.9876535381681399**. Experiment 4 later superseded it.

This is not statistical equivalence, not proof that normalisation never matters, not
proof that ImageNet statistics are intrinsically better, and not a significance test.
Training-run variance is unknown. One seed cannot establish a population-level causal
effect. The result applies to this from-scratch `BaselineCNN` protocol only and does not
determine normalisation for ImageNet-pretrained ResNets.

#### Conclusions

1. Under the locked Phase 3 protocol, switching only the normalisation preset from
   ImageNet to `histopathology_train` produced deterministic validation ROC-AUC
   **0.9876085411262334**, a continuous delta of **−4.50e-5** versus Experiment 2.
2. That delta falls in the preregistered middle band. ImageNet normalisation remains the
   incumbent for project continuity. Future from-scratch runs keep ImageNet statistics
   unless a new experiment says otherwise.
3. **No hard architecture ceiling was established.** The best epoch was the final epoch.
4. Early stopping did not fire. Patience 7 remains untested as a stopping path.
5. The Kaggle test set was never touched. The threshold remains untuned.

#### Limitations
- Single seed. Training-run variance has never been estimated in this project.
- The middle band is a practical decision, not an equivalence claim.
- Scope is this architecture, resolution, schedule, split, and from-scratch training.
- Best epoch was the last epoch, so the architecture's ceiling is still unknown.
- No slide/patient metadata exists; the random patch split may produce an optimistic
  validation estimate.

#### Artifacts
| Path | Notes |
|---|---|
| `outputs/checkpoints/dataset_normalized_baseline_cnn_best.pt` | git-ignored; SHA-256 `d1d532a2…6fe52175` |
| `outputs/metrics/dataset_normalized_baseline_cnn_history.csv` | 30 rows x 16 columns; SHA-256 `7b5b5560…28b17315` |
| `outputs/metrics/dataset_normalized_baseline_cnn_summary.json` | SHA-256 `341b9009…ba875e4a` |
| `outputs/metrics/dataset_normalized_baseline_cnn_evaluation.json` | canonical deterministic metrics; SHA-256 `446e106a…dafe296` |

### Commands
```powershell
.\.venv\Scripts\python.exe scripts\train_baseline.py --force
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --tag dataset_normalized_baseline_cnn
```

`--force` was used only to delete the incomplete interrupted artifacts before the clean
restart. It is not part of the scientific protocol.

---

## Experiment 4 — ImageNet-pretrained ResNet18

**Status: COMPLETE.** Executed 21 August 2026. 30 of 30 epochs, exit 0.

**Tag:** `pretrained_resnet18`
**Phase:** Phase 5

### Objective

Test whether one complete ImageNet-pretrained ResNet18 modelling system outperforms the
current project reference — from-scratch `BaselineCNN` under the locked Phase 3 protocol,
canonical deterministic validation ROC-AUC **0.9876535381681399** — on the fixed 44,005
patch validation split.

This is a **system comparison**, not a component isolation. Architecture, ImageNet
initialisation, peak learning rate, and `eta_min` moved together. The run cannot prove
that pretraining alone, ResNet architecture alone, or the LR change alone caused any
delta.

### Locked protocol

| Parameter | Value | vs Experiment 2 |
|---|---|---|
| Architecture | torchvision ResNet18, unmodified 7x7-stride-2 stem, `fc` -> `Linear(512, 1)` | was `BaselineCNN` |
| Parameter count | **11,177,025** trainable = total | was 93,601 |
| Extra dropout on the head | none | BaselineCNN has Dropout 0.2 |
| Input | 96x96 RGB, native | unchanged |
| Preprocessing | `ToTensor` /255 | unchanged |
| Normalisation | ImageNet | unchanged |
| Train augmentation | D4: hflip 0.5, vflip 0.5, rot90 | unchanged |
| Val augmentation | none — normalisation only, deterministic | unchanged |
| Loss | `BCEWithLogitsLoss` | unchanged |
| Optimizer | AdamW | unchanged |
| Weight decay | 1e-4 | unchanged |
| **Peak LR** | **1e-4** | **was 1e-3** |
| Scheduler | `CosineAnnealingLR`, `T_max=30`, **`eta_min=1e-6`**, step per epoch after validation | `eta_min` was 1e-5 |
| Early stopping | patience 7 on validation ROC-AUC, strict `>` | unchanged |
| Class weights | none | unchanged |
| **Pretrained weights** | **`ResNet18_Weights.IMAGENET1K_V1`**, backbone only; `fc` randomly initialised | was none |
| Max epochs | 30 | unchanged |
| Batch size | 64 | unchanged |
| Seed | 42 | unchanged |
| Split | 176,020 / 44,005, seed 42 | unchanged |
| Selection metric | validation ROC-AUC | unchanged |
| Threshold | 0.5, untuned | unchanged |
| Mixed precision | none (FP32) | unchanged |

### Preregistered decision rule

Recorded before the run. **Reference:** Experiment 2 canonical deterministic validation
ROC-AUC **0.9876535381681399**. `delta` = this experiment's deterministic validation
ROC-AUC minus that number.

| Outcome | Condition | Decision |
|---|---|---|
| Practical improvement | `delta >= +0.0010` (ROC-AUC >= 0.9886535381681399) | Adopt this system as the new project reference |
| No practically meaningful difference | `abs(delta) < 0.0010` | Retain BaselineCNN as the reference; still report the number |
| Practical degradation | `delta <= -0.0010` | Reject as an upgrade |

Practical threshold, not a significance test. Training-run variance unknown. One seed
cannot establish a population-level causal effect. Never compare against 0.979271927.

### Results

**MEASURED FACTS.** Canonical values come from
`outputs/metrics/pretrained_resnet18_evaluation.json` (`cudnn_deterministic: true`).
Per-epoch values come from `pretrained_resnet18_history.csv`; run-level values from
`pretrained_resnet18_summary.json`.

#### Run-level outcome
| Quantity | Value |
|---|---|
| Epochs trained | **30 of 30 allowed** |
| `stopped_early` | **false — early stopping did NOT fire** |
| Worst bad-epoch streak | **3** (epochs 28-30), against patience 7 |
| Best epoch | **27** (not the final epoch) |
| Best validation ROC-AUC (canonical, deterministic) | **0.9971155347841053** |
| Best validation ROC-AUC (training-time, `benchmark=True`) | 0.997115006541656 |
| Learning rate epoch 27 trained at | 5.279499846691251e-06 |
| Scheduler `last_epoch` in the checkpoint | 26 (written before that epoch's `scheduler.step()`) |

#### Cost (measured)
- **Training time: 4,417.2127271 s = 73.62 min** for 30 epochs.
- **Peak reserved VRAM: 1,688 MiB**, reported every epoch, 20.7% of 7.96 GiB.

These are facts about this run. They differ from Experiment 2's 57.08 min / 744 MiB.
Per-epoch train time was not constant (epoch 1 train 96.5 s; later epochs ~80-160 s),
continuing the unmeasured throughput drift seen in Experiment 2. **Runtime and VRAM
differences are not attributed to architecture beyond the observation itself.**

#### Per-epoch history
Learning rate is the rate the epoch was trained at. `bad` is
`epochs_without_improvement`. ROC-AUC values below are training-time (`benchmark=True`).

| Epoch | LR | train_loss | val_loss | ROC-AUC | bad |
|---|---|---|---|---|---|
| 1 | 0.00010000 | 0.198736 | 0.150288 | 0.984799 | 0 |
| 2 | 0.00009973 | 0.141709 | 0.125438 | 0.989108 | 0 |
| 3 | 0.00009892 | 0.119493 | 0.125346 | 0.990332 | 0 |
| 4 | 0.00009758 | 0.107559 | 0.108989 | 0.991670 | 0 |
| 5 | 0.00009572 | 0.097293 | 0.094886 | 0.993712 | 0 |
| 6 | 0.00009337 | 0.088446 | 0.091804 | 0.994033 | 0 |
| 7 | 0.00009055 | 0.081917 | 0.107890 | 0.993748 | 1 |
| 8 | 0.00008729 | 0.074684 | 0.092671 | 0.993839 | 2 |
| 9 | 0.00008362 | 0.068887 | 0.086283 | 0.995067 | 0 |
| 10 | 0.00007960 | 0.063885 | 0.089725 | 0.994498 | 1 |
| 11 | 0.00007525 | 0.059142 | 0.079796 | 0.995595 | 0 |
| 12 | 0.00007063 | 0.054472 | 0.074832 | 0.995964 | 0 |
| 13 | 0.00006580 | 0.049894 | 0.078134 | 0.995825 | 1 |
| 14 | 0.00006079 | 0.045468 | 0.076173 | 0.996029 | 0 |
| 15 | 0.00005567 | 0.042280 | 0.076461 | 0.995922 | 1 |
| 16 | 0.00005050 | 0.038412 | 0.074757 | 0.996454 | 0 |
| 17 | 0.00004533 | 0.034808 | 0.075703 | 0.996371 | 1 |
| 18 | 0.00004021 | 0.030096 | 0.071957 | 0.996753 | 0 |
| 19 | 0.00003520 | 0.028523 | 0.073897 | 0.996651 | 1 |
| 20 | 0.00003037 | 0.024936 | 0.078008 | 0.996531 | 2 |
| 21 | 0.00002575 | 0.022361 | 0.075554 | 0.996737 | 3 |
| 22 | 0.00002140 | 0.020308 | 0.076240 | 0.996806 | 0 |
| 23 | 0.00001738 | 0.017670 | 0.075797 | 0.997017 | 0 |
| 24 | 0.00001371 | 0.016647 | 0.075508 | 0.996999 | 1 |
| 25 | 0.00001045 | 0.014324 | 0.074765 | 0.997091 | 0 |
| 26 | 0.00000763 | 0.013147 | 0.077201 | 0.997084 | 1 |
| **27** | **0.00000528** | 0.012008 | 0.076894 | **0.997115** | 0 |
| 28 | 0.00000342 | 0.011677 | 0.075606 | 0.997094 | 1 |
| 29 | 0.00000208 | 0.011056 | 0.076685 | 0.997107 | 2 |
| 30 | 0.00000127 | 0.010611 | 0.077079 | 0.997107 | 3 |

Epoch 2 is where training-time ROC-AUC first exceeded the Experiment 2 reference. Epoch 27
is the selected best.

#### Best epoch: 27 of 30

Canonical values, from the deterministic re-evaluation
(`outputs/metrics/pretrained_resnet18_evaluation.json`, `cudnn_deterministic: true`):

| Metric | Value |
|---|---|
| ROC-AUC | **0.9971155347841053** |
| Accuracy | 0.9799568230882855 |
| Precision | 0.9729744821039701 |
| Recall | 0.977669303708691 |
| F1 | 0.9753162431434008 |
| val_loss | 0.07687231946946944 |
| Predicted positive rate | 0.40697647994546077 |

#### Confusion matrix (44,005 validation patches, threshold 0.5)
| | predicted 0 | predicted 1 |
|---|---|---|
| **actual 0** | 25,698 | 484 |
| **actual 1** | 398 | 17,425 |

Predicted positive rate 40.70% against a true rate of 40.50%.

**Note on the two confusion matrices for epoch 27.** The history CSV records the
training-time validation pass under `cudnn.benchmark=True` as
tn=25,697 fp=485 fn=399 tp=17,424 with ROC-AUC 0.997115, while the deterministic
re-evaluation above gives tn=25,698 fp=484 fn=398 tp=17,425 with ROC-AUC
0.9971155347841053. They differ by 1 of 44,005 samples and by 5.3e-7 in ROC-AUC. This is
the same autotuner effect measured in Experiments 1 and 2, not a defect. Quote the
deterministic values.

Two independent evaluation processes produced a **byte-identical** evaluation JSON,
SHA-256 `2bc97976f852dd719b7ed3236e968951bb8c73d42bb69ddfef30adecf9429579`.

#### Checkpoint
- **File:** `outputs/checkpoints/pretrained_resnet18_best.pt` (134,264,305 bytes,
  git-ignored)
- **SHA-256:** `f388fdec7cfea69c05fd30b24b2164edb1a9d16cce1302776c3285a50f052dcf`
- Loads with `weights_only=True` and `strict=True`: 0 missing, 0 unexpected keys,
  11,177,025 trainable parameters, all weights finite.
- `model_kwargs` is `{num_classes: 1}` — architecture rebuild only.
- `initialization` records `ResNet18_Weights.IMAGENET1K_V1`, URL
  `https://download.pytorch.org/models/resnet18-f37072fd.pth`, cache SHA-256
  `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
- Scheduler state: `T_max=30`, `eta_min=1e-06`, `last_epoch=26`.
- Recorded determinism: `{cudnn_benchmark: true, cudnn_deterministic: false}` — training,
  as intended.
- `torch_version` stored as the plain string `'2.11.0+cu128'`.

The committed Experiment 1-3 artifacts were not disturbed. Checkpoint hashes:
`baseline_cnn_best.pt` `8123effd…e44d64b`; `converged_baseline_cnn_best.pt`
`bd683b12…2cebfd6e`; `dataset_normalized_baseline_cnn_best.pt` `d1d532a2…6fe52175`.

#### Comparison against Experiment 2 and the decision rule

Both columns are deterministic re-evaluations of a saved checkpoint on the same 44,005
validation patches at threshold 0.5.

| Metric | Experiment 2 (`BaselineCNN`) | Experiment 4 (pretrained ResNet18) |
|---|---|---|
| ROC-AUC | 0.9876535381681399 | **0.9971155347841053** |
| val_loss | 0.136952 | 0.076872 |
| Accuracy | 0.950983 | 0.979957 |
| Precision | 0.955725 | 0.972974 |
| Recall | 0.921674 | 0.977669 |
| F1 | 0.938391 | 0.975316 |
| Confusion (tn/fp/fn/tp) | 25,421 / 761 / 1,396 / 16,427 | 25,698 / 484 / 398 / 17,425 |
| False negatives | 1,396 | **398** |
| False positives | 761 | 484 |
| Predicted positive rate | 39.06% | 40.70% (true 40.50%) |

**delta = 0.9971155347841053 − 0.9876535381681399 = +0.009461996615965362**

**Decision: practical improvement**, because `delta >= +0.0010`. This system is adopted as
the **new project reference**. Canonical ROC-AUC **0.9971155347841053**.

ROC-AUC's distance from 1.0 fell from 0.0123464618318601 to 0.0028844652158947 — about
**76.6% of the remaining gap closed** by the combined system change.

This is not a significance test, not a population-level causal effect, and **not**
evidence that pretraining, ResNet architecture, or the 1e-4 learning rate specifically
caused the gain. Those variables moved together.

#### Conclusions

1. Under the locked Phase 5 protocol, ImageNet-pretrained ResNet18 reached deterministic
   validation ROC-AUC **0.9971155347841053**, a continuous delta of **+0.00946** versus
   Experiment 2, above the preregistered +0.0010 band.
2. **The project reference is now 0.9971155347841053.** Later comparisons use this number,
   not 0.9876535381681399 and not 0.97927192701084.
3. Best epoch was 27 of 30. Training-time ROC-AUC over epochs 27-30 was 0.997115, 0.997094,
   0.997107, 0.997107. That is a late plateau of this run, **not** a proven architecture
   ceiling.
4. Early stopping did not fire. Patience 7 remains untested as a stopping path.
5. The Kaggle test set was never touched. The threshold remains untuned.

#### Limitations
- System comparison only. Architecture, parameter count, ImageNet initialisation, peak LR,
  `eta_min`, and the absence of BaselineCNN dropout all moved.
- Single seed. Training-run variance has never been estimated in this project.
- No slide/patient metadata exists; the random patch split may produce an optimistic
  validation estimate and does not measure independent cross-slide generalisation.
- Best epoch was not the final epoch, but a hard capacity ceiling was not demonstrated.
- Validation performance is not Kaggle test performance.

#### Artifacts
| Path | Notes |
|---|---|
| `outputs/checkpoints/pretrained_resnet18_best.pt` | git-ignored; SHA-256 `f388fdec…0f052dcf` |
| `outputs/metrics/pretrained_resnet18_history.csv` | 30 rows x 16 columns; SHA-256 `8d04d65e…0fca19e1` |
| `outputs/metrics/pretrained_resnet18_summary.json` | SHA-256 `a5eda590…4e643839` |
| `outputs/metrics/pretrained_resnet18_evaluation.json` | canonical deterministic metrics; SHA-256 `2bc97976…f9429579` |

### Commands
```powershell
.\.venv\Scripts\python.exe scripts\train_baseline.py
.\.venv\Scripts\python.exe scripts\evaluate_baseline.py --tag pretrained_resnet18
```

---

## Experiment 5 — Descriptive error analysis of `pretrained_resnet18` (Phase 6)

**Status:** COMPLETE
**Tag:** `pretrained_resnet18` (frozen checkpoint; no training, no threshold tuning)
**Objective:** Characterise errors of the selected system on the same validation split
used to select epoch 27.

### Scope limitation

Every conclusion below is descriptive analysis of that model-selection split. It is
**not** independent confirmation, **not** cross-slide evidence, **not** a significance
test, **not** threshold tuning, **not** proof of shortcut learning, and **not** proof of
spatial reliance.

### Canonical model and error counts

| Item | Value |
|---|---|
| Model | `pretrained_resnet18`, epoch 27 |
| Validation ROC-AUC | **0.9971155347841053** |
| Threshold | 0.5, untuned |
| TN / FP / FN / TP | **25698 / 484 / 398 / 17425** |
| n | 44,005 |

Gate 0 PASS against `outputs/metrics/pretrained_resnet18_evaluation.json`.

### Low-texture negatives (preregistered split inside label=0)

Cutoff: `pixel_std < 20` on full uint8 RGB.

| Group | n | FP | FP rate |
|---|---|---|---|
| Low-texture negatives | 1,292 | 3 | 0.0023219814 |
| Non-low-texture negatives | 24,890 | 481 | 0.0193250301 |

FP risk ratio **0.1201541** (finite).

**Allowed wording:** Low-texture negatives were easier for this selected system on this
split. **Immediate qualifier:** this does not distinguish shortcut learning from correct
recognition of genuinely easy empty-background negatives.

### Low-texture positives (descriptive follow-up to preregistered counts)

| Group | n | FN | TP | FN rate |
|---|---|---|---|---|
| Low-texture positives | 21 of 17,823 | 12 | 9 | 12/21 = 0.5714 |
| Non-low-texture positives | 17,802 | 386 | 17,416 | 386/17,802 ≈ 0.02168 |

Descriptive FN risk ratio ≈ **26.35** (finite). Totals reconcile: 12+386=398 FN;
9+17,416=17,425 TP.

**Allowed wording:** Low-texture positives were extremely rare but disproportionately
difficult.

**Qualifiers:** n=21 is very small. These rates are a descriptive follow-up to the
preregistered low-texture counts, not a significance test. They do not identify shortcut
learning, unusual morphology, annotation effects, or context as the cause.

### Near-threshold

| margin < | n samples | n errors |
|---|---|---|
| 0.0001 | 0 | 0 |
| 0.001 | 4 | 1 |
| 0.01 | 21 | 10 |
| 0.05 | 114 | 57 |

**Only this sentence:** Most errors were not immediately adjacent to threshold 0.5.
Do **not** claim that threshold tuning cannot help. Larger threshold movements remain
untested. Threshold analysis remains unnumbered FUTURE work pending an explicit clinical
error-cost objective.

### Centre / border

FN and TP centre-minus-border distributions overlap and both cross zero. FP and TN
distributions also overlap. Coarse intensity/texture summaries provide no clear
separable centre/border signature. Those summaries are not localization attribution.
Phase 7 Grad-CAM is recorded as Experiment 6.

### Galleries

All four galleries are deterministic ranked prefixes of N=16, ordered by margin then id.
No manual selection. No TP/TN “representative” gallery.

- confident FN
- confident FP
- boundary FN
- boundary FP

### Reproducibility

- Gate 0 PASS (in-memory and CSV round-trip).
- Gate S same-shape replay PASS: ID/label/raw-pixel checksum exact; logit and
  probability absolute deltas 0. Configured batch size 64; last sentinel original
  inference batch size = replay batch size = **37**. Batch=1 forwards are diagnostic
  only (different batch shapes may select different deterministic cuDNN kernels).
- Predictions CSV byte-identical across two canonical `--force` runs,
  SHA-256 `5d3a2f1c…2394f4`.
- Error-summary JSON byte-identical across those two runs, SHA-256 `158ab4f7…142440`.
- Evaluation JSON, training summary, history, and checkpoint hashes unchanged.
  Evaluation SHA-256 `2bc97976…f9429579`. Checkpoint SHA-256 `f388fdec…0f052dcf`.
- 11 figures under `outputs/figures/pretrained_resnet18_error_*.png`. Pixel-std figure
  uses within-group fractions (FN/TP each sum to 1; FP/TN each sum to 1) so class
  imbalance does not hide the error distributions. Cutoff at 20 retained.
- No checkpoint modification.

### Commands (analysis only; do not train)

```powershell
.\.venv\Scripts\python.exe scripts\verify_error_analysis.py
.\.venv\Scripts\python.exe scripts\analyze_errors.py --tag pretrained_resnet18
```

`--limit-val` cannot be combined with `--tag pretrained_resnet18`.

---

## Experiment 6 — Grad-CAM of `pretrained_resnet18` (Phase 7)

**Status:** COMPLETE
**Tag:** `pretrained_resnet18` (frozen checkpoint; no training, no threshold tuning)
**Kind:** analysis, not a training experiment
**Record:** Implementation, canonical artifacts, and documentation are included in this
Phase 7 record revision. The checkpoint remains git-ignored by policy.
**Objective:** On preregistered errors and correct controls of the selected system, where
does positive-logit Grad-CAM mass lie relative to the labelled central 32×32 region?

### Scientific question

On the same validation split used to select epoch 27, for 128 preregistered samples,
where is positive-class raw-logit Grad-CAM mass on `layer3[-1].conv2`, and what
descriptive fraction of that mass falls in the central 32×32? This is post-hoc
gradient-based localization attribution. It is not attention, segmentation, causal
reliance, or an independent test.

### Scope limitation

Every conclusion below is descriptive analysis of the **model-selection split**. Patient,
slide, and WSI metadata are unavailable, so the random patch split may be optimistic and
does not measure independent cross-slide generalisation. The Kaggle test set was not
used. Zero-CAMs were retained. Samples were not replaced after viewing maps.

### Preregistered samples

Derived from locked `outputs/metrics/pretrained_resnet18_predictions.csv` (SHA-256
`5d3a2f1c87dbf0eca5ef1ef1803e809f444f96273f9e0ba746200db72e2394f4`) by margin then full
id, stable mergesort, before any CAM forward.

| Group | n | Rule |
|---|---|---|
| confident FN | 16 | Phase 6 `rank_gallery`, margin descending |
| boundary FN | 16 | Phase 6 `rank_gallery`, margin ascending |
| confident FP | 16 | Phase 6 `rank_gallery`, margin descending |
| boundary FP | 16 | Phase 6 `rank_gallery`, margin ascending |
| confident TP | 16 | same sort among TP |
| boundary TP | 16 | same sort among TP |
| confident TN | 16 | same sort among TN |
| boundary TN | 16 | same sort among TN |

128 unique IDs.

### Target and layers

- Target: **positive-class raw logit** for every sample. Not sigmoid probability. Not
  predicted-class score.
- Primary: `layer3[-1].conv2`, expected feature map 6×6.
- Sensitivity: `layer4[-1].conv2`, expected feature map 3×3.
- Layers are not averaged or otherwise combined.

Grad-CAM: eval mode; spatial-mean channel weights; ReLU of the weighted activation sum;
explicit all-zero maps; nonzero maps divided by their maximum, bilinear upsample to
96×96 with `align_corners=False`, clamp to [0, 1]. Center area baseline **1/9 ≈ 0.1111**.

### Deterministic replay

Each selected ID is forwarded in its original contiguous Phase 6 validation window
(configured batch size 64; last remainder 37). A separate forward/backward is run per
sample and layer. Rebuild: `weights_only=True`, architecture-only `build_model`,
`strict=True`, no `apply_initialization`. Shared `deterministic_cudnn()`. ImageNet
validation transform from the checkpoint config.

Canonical workflow (verification precedes generation; neither command is rerun here):

```powershell
.\.venv\Scripts\python.exe scripts\verify_gradcam.py
.\.venv\Scripts\python.exe scripts\generate_gradcam.py --mode canonical
```

Observed wall-clock runtime reported for the canonical run: 25.6 s; runtime is not
serialized in the canonical summary. 256 rows. All 128 selected IDs used batch size
**64** (none fell in the final 37-sample window). Max locked-CSV logit delta
**7.105e-15**; max probability delta **5.960e-08**.

### Verification (before the canonical run)

`scripts/verify_gradcam.py` exit 0: synthetic analytical CAM; hook cleanup including
exception; checkpoint state remained unchanged; parameter gradients were cleared after
each CAM call; offline rebuild 11,177,025 parameters; 64 error IDs exactly matched the
four Phase 6 `rank_gallery` prefixes; 64 TP/TN controls matched the preregistered
margin/full-ID stable mergesort; pixel hashes exact; two independent temporary smokes
byte-identical; Phase 6 artifacts unchanged.

### Primary layer3 center-mass (nonzero CAMs)

| Group | zeros | median | Q1 | Q3 | center peaks |
|---|---|---|---|---|---|
| confident FN | 0/16 | 0.174 | 0.119 | 0.190 | 3/16 |
| boundary FN | 0/16 | 0.095 | 0.024 | 0.148 | 1/16 |
| confident FP | 1/16 | 0.045 | 0.010 | 0.153 | 2/15 |
| boundary FP | 0/16 | 0.150 | 0.084 | 0.202 | 3/16 |
| confident TP | 1/16 | 0.037 | 0.020 | 0.104 | 0/15 |
| boundary TP | 1/16 | 0.115 | 0.034 | 0.198 | 2/15 |
| confident TN | 0/16 | 0.153 | 0.101 | 0.172 | 1/16 |
| boundary TN | 0/16 | 0.154 | 0.083 | 0.231 | 4/16 |

Some group medians are above 1/9 and others below it. Error and control distributions
overlap. Center mass and center peak can disagree for diffuse maps. This is **not** a
uniform centre-localization pattern.

Primary zero-CAMs retained: confident FP rank 7; confident TP rank 1; boundary TP rank 9.
The confident TP rank-1 zero-CAM is **not** in the presentation figure.

### Sensitivity layer4

Keep separate from the primary result. Confident FN: **13/16** zero-CAM. Confident TN:
**16/16** zero-CAM. That is consistent with the preregistered limitation that ReLU
Grad-CAM can suppress negative evidence for a positive-logit target. It does not identify
a cause and does not describe model attention. layer3 and layer4 must not be combined or
treated as equivalent.

### Approved conclusion

On the preregistered layer3 target, Grad-CAM did not reveal a single consistent pattern of
positive-logit attribution concentration within the central 32×32 region. Group
distributions were broad and overlapping, and center peaks were uncommon. This descriptive
result is layer-dependent and does not establish spatial reliance.

Bilinear 6×6→96×96 and 3×3→96×96 overlays are not pixel-precise. Attribution outside
the centre is not automatically a defect: Phase 1 found class signal across the full patch.

### Unsupported claims

Do not say that the model looks at, relies on, or attends to a region; that a heatmap
explains a prediction; or that the result is causal, a segmentation, a necessity test, a
shortcut proof, tumour morphology, independent validation, or cross-slide generalisation.

### Presentation figure

`outputs/figures/pretrained_resnet18_gradcam_presentation_rank1.png` contains only rank-1
of the four locked error groups: confident FN, boundary FN, confident FP, boundary FP.
It does not contain TP/TN controls.

The four `pretrained_resnet18_gradcam_gallery_*.png` files contain primary
`layer3[-1].conv2` CAMs only. No layer4 gallery figures were generated.

### Artifacts

| Path | SHA-256 |
|---|---|
| `outputs/metrics/pretrained_resnet18_gradcam_metrics.csv` | `8b05f5a42a3980e436c476d4297fc9c19408036aaf5caf544f2a02a1fc30bbaa` |
| `outputs/metrics/pretrained_resnet18_gradcam_summary.json` | `4a2cca439000a3a9c71810eb3d32e972f6b057bf0a65720601f07280554ecd45` |
| `outputs/figures/pretrained_resnet18_gradcam_gallery_fn_confident.png` | `28e41626eafede395988c02d214a56a9848aaeb7873370ec00e907cdcd349ecd` |
| `outputs/figures/pretrained_resnet18_gradcam_gallery_fn_boundary.png` | `3f11857ccc39a1d43039dd60cb483ad28560df04ca3bfbda01984a8e0353c6a5` |
| `outputs/figures/pretrained_resnet18_gradcam_gallery_fp_confident.png` | `81bf7c0ce3532d9ef80e854bd3a656704bd1d4644e3725fe51e419598018b5e7` |
| `outputs/figures/pretrained_resnet18_gradcam_gallery_fp_boundary.png` | `8767f0481a9567dcb1b60e23e2adf2852e891de9d38fbba041c6aa8b525f6227` |
| `outputs/figures/pretrained_resnet18_gradcam_presentation_rank1.png` | `0af815b05f56875f36a18f09873a38d95d58cea59614d6bdcbd53303eaa7c2bf` |

Checkpoint SHA-256 unchanged: `f388fdec7cfea69c05fd30b24b2164edb1a9d16cce1302776c3285a50f052dcf`.
No raw CAM arrays. No timestamps.

### Commands (analysis only; do not train)

```powershell
.\.venv\Scripts\python.exe scripts\verify_gradcam.py
.\.venv\Scripts\python.exe scripts\generate_gradcam.py --mode canonical
```

---

## Experiment 7 — Standalone Inference (Phase 8)

**Status:** COMPLETE
**Tag:** `pretrained_resnet18` (frozen checkpoint)
**Kind:** operational verification. **Not** a training experiment. **Not** model
selection. **Not** threshold tuning. **Not** test-set evaluation.
**Record:** Implementation and documentation are included in this Phase 8 record
revision. The checkpoint remains git-ignored by policy. No metrics or figure artifact
was written. Production CLI writes no files.

### Objective

Provide the required standalone inference path: load a local saved checkpoint without
retraining, accept one raw TIFF, apply the checkpoint's validation preprocessing, and
print a human-readable prediction and score under deterministic cuDNN.

### Scope

One local image. Batch size 1. Default checkpoint
`outputs/checkpoints/pretrained_resnet18_best.pt`. No directory mode, no batch mode, no
Kaggle test traversal, no output-file flag, no threshold override, no config YAML path.

### Architecture

- `src/predict.py` is a side-effect-free library (no argparse, no printing on import, no
  `__main__`, no YAML).
- `scripts/predict.py` is the CLI.
- `scripts/verify_predict.py` is the verification entry point.
- `src/` has no CLI.

### Checkpoint contract

Rebuild uses `load_checkpoint(..., weights_only=True)`, architecture-only `build_model`,
and `load_state_dict(..., strict=True)`. No `apply_initialization`, no download, no YAML
fallback. Validation transform comes from checkpoint `config.data.normalization`.
Canonical checkpoint:

| Item | Value |
|---|---|
| Path | `outputs/checkpoints/pretrained_resnet18_best.pt` |
| SHA-256 | `f388fdec7cfea69c05fd30b24b2164edb1a9d16cce1302776c3285a50f052dcf` |
| Model | `resnet18` |
| Epoch | 27 |
| Parameters | 11,177,025 |
| Normalisation | ImageNet |
| Threshold | 0.5 from the checkpoint, not claimed optimal |

### Image contract

One `.tif` or `.tiff` (suffix compared case-insensitively), converted to RGB. Decoded
size must be exactly 96×96. No resizing, cropping, padding, or TTA. Transformed tensor
must be float32 `[3, 96, 96]`.

### Batch-size-1 decision

Canonical standalone batch size is 1. Forward uses `model.eval()`,
`torch.inference_mode()`, and shared `deterministic_cudnn()`. Input `[1, 3, 96, 96]`;
logits `[1, 1]`. Dummy batch padding is not used. Phase 6 measured that different batch
shapes may select different deterministic cuDNN kernels, so batch-size-1 scores need not
be byte-identical to validation batch-64/37 scores.

### Output definitions

| Field | Meaning |
|---|---|
| `logit` | raw one-logit model output |
| `positive_probability` | sigmoid model score for the positive class |
| `prediction` | `positive_probability >=` checkpoint threshold |
| `predicted_class_score` | `p` if positive, otherwise `1-p` |
| `margin` | distance from threshold |
| positive description | metastatic tissue predicted in central 32x32 region |
| negative description | metastatic tissue not predicted in central 32x32 region |

There is no `confidence` schema field.

### Verifier gates

Python compilation PASS. `scripts/verify_predict.py` Gates A–G PASS. Canonical library
device on this machine: CUDA (`cuda:0`). CPU and CUDA CLI paths PASS. Malformed
input/checkpoint failures PASS. Protected checkpoint/Phase 6/Phase 7 hashes unchanged.
Kaggle test images were not read. Production CLI wrote no files.

### Exact measured deltas

These are sanity comparisons against the locked Phase 6 predictions CSV, not exact
parity, except the original batch-shape replay which is the same-shape check:

| Comparison | Max \|logit\| | Max \|probability\| |
|---|---|---|
| Batch size 1 vs locked Phase 6 CSV | `0.0016756058` | `4.2915344e-06` |
| Original batch-shape replay (64/64/37) | `1.7763568e-15` | `1.110223e-16` |

Two independent CLI `--json` outputs were byte-identical.

### Unsupported claims

Model scores are not calibrated clinical probabilities. The threshold is taken from the
checkpoint and is not claimed optimal. Batch-size-1 scores need not be byte-identical to
validation batch-64/37 scores. The model receives the full 96×96 patch. This is
classification, not segmentation or a causal explanation. No patient/slide-independent
generalisation claim. Experiment 7 did not score the Kaggle test set. Not
deployment-ready clinical software.

### Usage

```powershell
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif
.\.venv\Scripts\python.exe scripts\predict.py path\to\patch.tif --json
```

Arguments: positional image path; `--checkpoint`; `--device {auto,cpu,cuda}`; `--json`.

### Artifacts

None. No new model result. No experiment metric. No output file.

---

## Experiment 8 — Frozen Kaggle late submission

**Status:** COMPLETE (local generation measured; Kaggle scores transcribed from the
platform UI).
**Objective:** Score the unlabelled competition `test/` set with the already-selected
`pretrained_resnet18` checkpoint and record the late-submit ROC-AUC. Not model
selection. Not threshold tuning.

### Protocol

- Checkpoint: `outputs/checkpoints/pretrained_resnet18_best.pt`, SHA-256
  `f388fdec7cfea69c05fd30b24b2164edb1a9d16cce1302776c3285a50f052dcf`, epoch **27**,
  ImageNet validation transform, batch size **64** (checkpoint value), deterministic
  cuDNN, `torch.inference_mode()`.
- Id order taken from `sample_submission.csv` (**57,458** ids). Dummy `label` values in
  that file were **ignored** — they are not ground truth.
- Output column `label` is the positive-class **probability** (sigmoid of the one-logit
  head), not a 0/1 decision at 0.5. Threshold 0.5 did not enter the uploaded file.
- Local command: `scripts/generate_submission.py`. Overwrite refused without `--force`.
- The CSV is git-ignored and is **not** a canonical committed metric artifact.

### Local generation (MEASURED)

| Quantity | Value |
|---|---|
| Rows | 57,458 |
| Id order vs `sample_submission.csv` | identical |
| Wall-clock | 39.9 s |
| Device | `cuda:0` |
| Score range | [0.0000, 1.0000] |
| Share of scores ≥ 0.5 | 31.44% (sanity only; test labels unknown) |
| Path | `outputs/submissions/pretrained_resnet18_submission.csv` |

A 128-row `--limit` smoke wrote a separate git-ignored smoke CSV and is not a valid
Kaggle file.

### Kaggle scores (MEASURED from the Submission Details UI)

| Field | Value |
|---|---|
| File | `pretrained_resnet18_submission.csv` (3 MiB) |
| Status | Complete (after deadline) |
| Score (public leaderboard ROC-AUC) | **0.9572** |
| Private score (private leaderboard ROC-AUC) | **0.9311** |
| Select for final score | disabled (contest already ended) |

No local ROC-AUC on `test/` exists: labels are not in this repository.

### Reading

Validation ROC-AUC **0.9971155347841053** remains the project **selection** reference.
The late public/private scores are an external check of the same frozen system. The drop
is consistent with an optimistic random patch split and a different test distribution.
It does **not** prove patient/slide leakage, does not isolate a cause, and was **not**
used to pick a new checkpoint or threshold. Public 0.9572 minus private 0.9311 is a
difference between two hidden test folds, not evidence of public-leaderboard tuning
(this was a single late submit).

### Unsupported claims

This is not a new project reference. Not cross-slide generalisation. Not clinical
deployment. Not a reason to move threshold 0.5.

### Usage

```powershell
.\.venv\Scripts\python.exe scripts\generate_submission.py
.\.venv\Scripts\python.exe scripts\generate_submission.py --force
```

Upload the CSV on the competition Submit page. There is no Kaggle CLI in this stack.
