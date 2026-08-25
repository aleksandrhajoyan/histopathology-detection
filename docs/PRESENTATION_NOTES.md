# Presentation Notes

Working memory for the **2 September** presentation: 10 minutes plus 2 minutes Q&A.
Organised slide by slide. Roughly one minute per slide. Experiment 2 is the
confound-removal centre; allocate time across slides 6–8 (converged baseline, ResNet18
system, error analysis). Grad-CAM (slide 9) stays ~45–60 s so conclusions still fit.

Rules for this document, same as everywhere else in the project: **only measured values are
recorded here.** Anything not yet measured is marked _pending_. Hypotheses are labelled as
such and must be spoken as hypotheses, not findings.

Required pillars, all covered below: Problem & Data; Data Preprocessing; Baseline Model;
Final Architecture; Results & Error Analysis.

---

## Slide 1 — Problem & Motivation

**Task.** Kaggle "Histopathologic Cancer Detection". Binary classification of 96x96 RGB
histopathology image patches taken from digital pathology whole-slide images.

**Label definition, stated precisely.** A patch is labelled 1 when metastatic tissue is
present **in its central 32x32 region**. The surrounding pixels are context and are not
themselves labelled. This detail matters twice later: once in preprocessing (why the patch
is not cropped to 32x32) and once in the Grad-CAM discussion of the labelled centre.

**Medical motivation.**
- Detecting lymph-node metastasis is part of cancer staging, and staging drives treatment
  decisions.
- The work is done by pathologists reading gigapixel slides. It is slow, and it is
  repetitive at exactly the scale where fatigue costs accuracy.
- A patch-level classifier is the building block of a slide-level screening tool: it can
  triage which regions a human looks at first rather than replacing the human.

**Why the task is a good ML problem.**
- Large: 220,025 labelled training patches.
- Clean: every image is the same size, same format, same modality.
- Moderately imbalanced (59.50% / 40.50%), so accuracy alone is not a safe metric — which
  is why the whole project selects on ROC-AUC.
- Small inputs, so a from-scratch CNN is genuinely competitive and the baseline is not a
  straw man.

**Framing to say out loud:** in a screening context a false negative (missed metastasis)
and a false positive (unnecessary review) are not equally expensive. That is why the
threshold is treated as a decision to justify, not a default to accept.

---

## Slide 2 — Dataset & EDA

All figures below are **measured** in `notebooks/01_eda.ipynb`, with file counts and
label-file hashes recorded in `data/dataset_manifest.json`.

**Size and format**
- 220,025 training images, 57,458 test images, 277,483 total.
- Every image is 96x96 RGB uint8 TIFF. No exceptions found.
- IDs are 40-character lowercase hex strings.

**Integrity**
- All 277,483 images decode without error — **no corrupted files**.
- **No duplicates:** no byte-identical, no pixel-identical, and no cross-split duplicate
  images.

**Class distribution**
- 130,908 negative / 89,117 positive = **59.50% / 40.50%**, a ratio of about 1.469:1.
- Moderate imbalance: worth reporting, not severe enough to justify class weighting
  without an experiment behind it.

**Signal-related findings**
- Positives are globally **darker** than negatives: mean intensity 160.07 vs 167.48.
- **Blank-patch phenomenon:** negatives contain a low-texture population (pixel standard
  deviation 0-20) that positives essentially lack. Visually these are near-empty
  background patches.
  - **HYPOTHESIS, not proven:** this may let a model learn "blank background -> negative"
    as a shortcut instead of tumour morphology. Say "we identified a risk", not "the model
    does this". Error analysis of the selected ResNet18 did **not** prove a shortcut:
    low-texture negatives were easier on this split (FP 3/1,292 vs 481/24,890), which does
    not distinguish a blank-background heuristic from genuinely easy empty patches.
    Low-texture positives were rare and disproportionately FN (**12 of 21**). **n=21 is
    small.** That is a descriptive follow-up, not a cause identification.
- **Centre vs border:** within each class, statistics of the central region and the border
  region are similar. So the class signal is **not confined to the labelled central
  32x32 region**. This is the measured justification for keeping the full 96x96 patch.
- Dataset channel means: approximately **R 0.7025, G 0.5463, B 0.6965** — far from
  ImageNet's 0.485 / 0.456 / 0.406. Scope of that figure: all 220,025 images in `train/`,
  and the EDA scan computed no per-channel standard deviation. A separate, narrower
  measurement over the training split alone is on the preprocessing slide, and it is the
  authoritative one.

**Validation split and its limitation**
- Deterministic stratified split, seed 42: **176,020 train / 44,005 validation**, with
  provenance in `data/split_metadata.json`.
- **No patient, slide, or WSI metadata exists in this dataset.** Whether patches cut from
  the same whole-slide image land on both sides of the split therefore cannot be checked
  either way.
- Consequence, to state explicitly and not bury: because that metadata is unavailable, the
  **random patch split may produce an optimistic validation estimate** and does not measure
  independent cross-slide generalisation. No cross-slide claim is made anywhere in this
  project, and no patient grouping was fabricated to pretend otherwise.

---

## Slide 3 — Preprocessing

The pipeline is verified by `scripts/verify_data_pipeline.py`: **21 checks, 21 passed, 0
failed, 0 skipped**.

**Steps, in order**
1. `PIL.Image.open` then `.convert("RGB")`.
2. `ToTensor` — `np.array` -> `permute(2,0,1)` -> float32, divided by a **fixed 255**
   divisor. Fixed, not per-image max, so scaling is identical for every patch.
3. Train only: D4 augmentation.
4. `Normalize` with ImageNet statistics.

**ImageNet normalisation — incumbent after a controlled test**
- Chosen so that the from-scratch baseline and the planned ImageNet-pretrained backbones
  see **identical preprocessing**. If normalisation changed at the same time as the
  architecture, the transfer-learning comparison would be confounded and neither number
  would mean anything.
- Held **fixed** across Experiments 1 and 2 for that reason, then tested as Experiment 3
  under the converged from-scratch protocol.
- **Result, say it exactly:** dataset-specific statistics produced ROC-AUC 0.987609 against
  the ImageNet reference 0.987654, delta −4.50e-5. That is inside the preregistered ±0.0010
  band, so **no practical normalisation benefit was measured** and ImageNet is retained.
  This is not equivalence, not proof that ImageNet statistics are intrinsically better,
  and it does not decide preprocessing for pretrained ResNets.

**The dataset's own statistics — MEASURED, then tested**

Measured over the **176,020 training images only**, 1,622,200,320 pixels per channel, on
the `/255` scale. Recorded to full precision in `data/train_normalization_stats.json`
(SHA-256 `dafd2c1a…3f061008`, committed):

| Channel | Mean | Std (`ddof=0`) | ImageNet mean |
|---|---|---|---|
| R | 0.702446 | 0.238900 | 0.485 |
| G | 0.546142 | 0.282116 | 0.456 |
| B | 0.696436 | 0.216241 | 0.406 |

- **Say the scope out loud, it is the methodological point:** the statistics were fitted on
  the training split alone. Validation images and the Kaggle test set took no part.
  Normalisation statistics are fitted parameters, so estimating them over the whole dataset
  would let held-out pixels shape the training transform — a small, quiet leak that makes a
  validation score look better for reasons unrelated to the model.
- Applying the frozen result to the validation transform as well is **correct and is not
  leakage**: the estimator saw only training pixels, and applying an already-fixed
  transform to held-out data is what deployment does.
- Exactness, if asked: `uint64` sums and squared sums, then rational arithmetic, so the
  answer does not depend on chunk size or worker count. Two full scans with different
  settings produced byte-identical output.
- **Status: Experiment 3 is COMPLETE.** Canonical ROC-AUC 0.9876085411262334, delta
  −4.499704190652487e-05 versus 0.9876535381681399. Decision: no practically meaningful
  difference; ImageNet retained. Do not call this equivalence. The preregistered bands are
  restated on slide 7.

**D4 augmentation (train only)**
- Random horizontal flip p=0.5, random vertical flip p=0.5, random 90-degree rotation from
  {0, 90, 180, 270}.
- Together these generate the **dihedral group of the square** — all 8 orientations.
- All three are **lossless index permutations**: no interpolation, no padding, no cropping,
  no pixel-value change. Shape and pixel sum are preserved, and this is asserted in the
  pipeline checks.
- Justified by the domain: a histopathology patch has no canonical up. A rotated tumour is
  still a tumour, so the label is invariant under exactly these transforms.
- Colour jitter, blur, and random crops are deliberately **withheld** pending controlled
  experiments — each would change what the input distribution is.

**Validation preprocessing**
- Normalisation only, fully deterministic. A metric must be a property of the model alone,
  not of which random flip it happened to get.

**What is deliberately NOT done**
- **No resize.** Native 96x96 throughout. Upscaling to 224x224 would cost roughly **5.4x
  the compute per image** and was not assumed to help.
- **No centre crop to 32x32**, even though the label is defined on that region — EDA
  measured usable signal across the whole patch, and the surrounding tissue is context a
  pathologist would also use.
- No preloading into memory: images are streamed. 220,025 patches as float32 CHW would
  need roughly **22 GB** against 16 GB of system RAM.

---

## Slide 4 — Baseline CNN

**Design intent:** as few moving parts as possible, so it is a reference point rather than
an attempt to win. Every later result is measured against it.

**Architecture**

```
Input [B, 3, 96, 96]
  ConvBlock(3   -> 32)   -> [B,  32, 48, 48]
  ConvBlock(32  -> 64)   -> [B,  64, 24, 24]
  ConvBlock(64  -> 128)  -> [B, 128, 12, 12]
  AdaptiveAvgPool2d(1)   -> [B, 128, 1, 1]
  Flatten -> Dropout(0.2)
  Linear(128 -> 1)       -> [B, 1]   raw logit
```

Each `ConvBlock` is **Conv2d(3x3, padding=1, bias=False) -> BatchNorm2d -> ReLU(inplace)
-> MaxPool2d(2)**.

**Design decisions worth one sentence each**
- **`bias=False` in the convolutions:** BatchNorm immediately subtracts a learned
  per-channel mean, so a convolution bias is redundant.
- **Global average pooling instead of flattening:** keeps the classifier head at **129
  parameters** instead of the roughly **2.4M** a flattened 128x12x12 linear layer would
  need, and makes the head resolution-independent.
- **Dropout 0.2** before the head, as the only explicit regulariser besides weight decay.
- **One raw logit, no sigmoid inside the model.** The sigmoid is applied once, in
  validation, where probabilities are needed for metrics.

**Parameter count: 93,601 trainable / 93,601 total.** Small enough to state as a headline —
this is roughly 0.8% of a ResNet18.

**Training setup**
- Loss: **`BCEWithLogitsLoss`** — numerically stable against a separate sigmoid plus BCE.
  No class weights.
- Optimiser: **AdamW**, learning rate 1e-3, weight decay 1e-4.
- Batch size 64, seed 42, no pretrained weights.
- Selection metric: **validation ROC-AUC**, which is threshold-free and therefore immune
  to both the class imbalance and to wherever the decision boundary happens to sit.
- Threshold 0.5 is a **reporting convention**, not a tuned value.

---

## Slide 5 — Baseline Results

Measured, 10 epochs, tag `baseline_cnn`. Canonical values come from the deterministic
re-evaluation of the saved checkpoint (`baseline_cnn_evaluation.json`, cuDNN
deterministic).

**Best epoch: 9 of 10**, selected on validation ROC-AUC.

| Metric | Value |
|---|---|
| **ROC-AUC** | **0.97927192701084** |
| Accuracy | 0.9238950119304624 |
| Precision | 0.9688390774812128 |
| Recall | 0.8390843292375021 |
| F1 | 0.8993054511560781 |
| Validation loss | 0.192590115376053 |
| Predicted positive rate | 0.3507783206453812 |

**Confusion matrix** — 44,005 validation patches, threshold 0.5

| | predicted 0 | predicted 1 |
|---|---|---|
| **actual 0** | 25,701 | 481 |
| **actual 1** | 2,868 | 14,955 |

**Cost**
- Training time **13.82 minutes** (828.98 s total; mean **82.9 s/epoch** — 62.0 s train,
  21.0 s validation).
- Peak VRAM **756 MiB reserved**, which is **9.3%** of the RTX 5060 Laptop's 7.96 GiB.
- Throughput approximately 3,043 images/s training and 2,174 images/s validation.

**Reading of the numbers — the honest version**
1. ROC-AUC 0.9793 from 93,601 parameters trained from scratch is a strong reference.
2. **The run did not converge.** Training loss was still falling at epoch 10
   (0.3691 -> 0.1981), and validation loss reached its minimum at epoch 10 (0.1854), below
   epoch 9's 0.1926. Ten epochs was a **budget, not a convergence point**. Slide 6 turns
   this from a reading of the curves into a measured fact.
3. ROC-AUC peaked at epoch 9 while validation loss kept improving — ranking quality and
   calibrated loss disagreed.
4. **The operating-point metrics were unstable.** At the fixed, untuned 0.5 threshold the
   threshold-dependent metrics varied substantially between epochs: epoch 2 gave precision
   0.617 at recall 0.950; epoch 6 gave precision 0.961 at recall 0.778, while ROC-AUC
   generally improved. Say it as unstable operating-point metrics, not as a directly
   measured movement of a learned decision boundary. Standard deviation of validation loss
   over the last five epochs was **0.023**, large next to the 0.007 total improvement
   across those same epochs. **HYPOTHESIS, untested:** the constant 1e-3 rate held to the
   final epoch may explain it.
5. At threshold 0.5 the model is **conservative**: 35.08% predicted positive against a
   true rate of 40.50%, trading recall (0.839) for precision (0.969). In a screening
   setting that is the wrong direction, which motivates the threshold work. The converged
   run improved this without touching the threshold: 39.06% predicted positive, recall up
   to 0.922.

**Reproducibility footnote, if asked.** Training runs with `cudnn.benchmark=True` for
speed; evaluation pins deterministic cuDNN. Measured difference between the two regimes:
**3e-6 in ROC-AUC and 4 of 44,005 samples**, because 12 patches sit within 0.001 of the
threshold and none within 0.0001. Reported metrics are the deterministic ones. For this
baseline they were verified byte-identical across **three** separate processes; the
converged baseline's own evaluation was verified across **two**. The two runs were checked
a different number of times, so quote whichever figure matches the model under discussion.

---

## Slide 6 — Converged Baseline

**Status: COMPLETE. Measured results below.** Experiment 2 is the confound-removal
centre of the talk, not the only results slide. Do **not** spend most of the 10 minutes
here; split time across slides 6–8.

**The question.** Was 0.9793 the **capacity** of a 93,601-parameter network, or just the
edge of a 10-epoch budget at a constant learning rate? Training loss was still falling
when the budget ran out, so the ceiling had never been demonstrated. Until that was
settled, any later claim that a bigger architecture "beats the baseline" would be
**confounded with training length**.

**Same network, different schedule.** The identical 93,601-parameter CNN, the same
176,020 / 44,005 split, the same ImageNet normalisation, the same D4 augmentation, the
same AdamW at weight decay 1e-4, batch size 64, seed 42, `BCEWithLogitsLoss`, no class
weights, no pretrained weights, threshold 0.5. Only the training schedule changed:

| Variable | Baseline | Converged baseline |
|---|---|---|
| Max epochs | 10 | 30 |
| LR schedule | constant 1e-3 | cosine annealing 1e-3 -> 1e-5, `T_max=30` |
| Early stopping | none | patience 7 on validation ROC-AUC |

**The result**

| Metric | Baseline (ep 9/10) | **Converged (ep 30/30)** |
|---|---|---|
| ROC-AUC | 0.9793 | **0.9877** |
| Accuracy | 0.9239 | 0.9510 |
| Precision | 0.9688 | 0.9557 |
| Recall | 0.8391 | 0.9217 |
| F1 | 0.8993 | 0.9384 |
| False negatives | 2,868 | **1,396** |
| False positives | 481 | 761 |

**0.979272 -> 0.987654: +0.00838 absolute, +0.86% relative**, closing about 40% of the
remaining gap to a perfect score. False negatives roughly halved.

**Both pre-registered hypotheses passed.**
- **H1 — ROC-AUC >= 0.983: PASS.** Crossed at epoch 16, finished at 0.98765.
- **H2 — std of validation loss over the final five epochs < 0.010: PASS.** Measured
  0.00117 against the baseline's 0.02286, a **19.6x reduction in the variability of that
  one quantity** under the combined protocol. Say what it measures and stop there: it does
  not say which of the three changes reduced the variability, and it is not a measurement
  of where the decision boundary sits.

**The headline sentence to say out loud:** *0.9793 was not an architecture ceiling; it was
the result of the original 10-epoch constant-LR protocol.*

**And immediately after it, the honest qualifier — do not skip this.** Three variables
moved together: epoch budget, cosine annealing, and early stopping. This is a
**combination effect**. It is **NOT** evidence that cosine annealing alone caused the
gain, and that claim will not be made.

Two further caveats, stated rather than buried:
- The run reached **0.987654** and the best epoch was epoch **30 — the last one**, with
  ROC-AUC still rising, so no architecture ceiling was established. The rate had annealed
  to about 1.3% of peak, near `eta_min`, so the LR schedule was nearly exhausted — which
  does not establish how much a longer schedule could add. That would be a separate
  experiment.
- **Early stopping never fired** (worst streak 2 epochs against patience 7), so it remains
  an untested safety net rather than something this run validated.

**Cost:** 57.08 minutes, 744 MiB peak VRAM, against a ~41 minute prediction. Per-epoch
time drifted from about 58 s to about 150 s while VRAM stayed flat. **Cause not measured
— do not speculate on stage.** If asked, say it needs instrumentation and matters for
budgeting the transfer-learning phase.

---

## Slide 7 — Dataset normalisation result, then transfer learning

**Status: Experiment 3 is measured. Transfer learning (ResNet18) is measured.**

### Experiment 3 — dataset-specific normalisation

One variable moved: `data.normalization`, ImageNet → the measured train-only statistics.
Architecture, split, augmentation, optimiser, schedule, batch size, and seed were
byte-for-byte the converged baseline's.

- **Reference:** 0.9876535381681399. **Measured:** 0.9876085411262334.
- **Continuous delta: −4.50e-5.**
- **Preregistered bands:** `delta >= +0.0010` adopt; `abs(delta) < 0.0010` no practical
  difference, keep ImageNet; `delta <= -0.0010` reject.
- **Decision: no practically meaningful difference.** ImageNet remains the incumbent
  **for that from-scratch protocol.** The number to beat **was 0.987654 until
  Experiment 4**.
- **Say this if anyone calls it a test:** it is a **practical decision threshold, not a
  significance test.** Evaluation jitter (~3e-6) is far below the band, but **training-run
  variance has never been estimated here**. One seed cannot establish equivalence, and
  cannot establish a population-level causal effect.
- **Scope:** this from-scratch protocol only. It does **not** decide preprocessing for the
  pretrained ResNets below.
- Best epoch was the final epoch, so no hard architecture ceiling was established.

### Transfer learning

**Measured comparison, under the same split, 96x96, ImageNet normalisation, D4, AdamW,
cosine, batch 64, seed 42:**

| Model | Parameters | Pretrained | ROC-AUC | Notes |
|---|---|---|---|---|
| Baseline CNN, 10 epochs | 93,601 | no | 0.979272 | superseded as a reference |
| Converged baseline CNN | 93,601 | no | 0.987654 | previous reference |
| Same CNN, dataset normalisation | 93,601 | no | 0.987609 | no practical gain vs 0.987654; ImageNet retained |
| **ResNet18** | **11,177,025** | ImageNet V1 | **0.997116** | **current project reference** |

Spoken table: these four measured rows only. ResNet34 is **deferred**; EfficientNet-B0 is
**optional**. Neither is in this talk; do not present them as pending measurements.

**Say this explicitly:** the bar for this comparison was 0.987654, not 0.979272. Comparing
a pretrained network against the under-trained 10-epoch run would manufacture an
improvement out of training length, which is exactly the confound Experiment 2 was run to
remove. Later comparisons now use **0.997116**.

**Measured:** 0.9876535381681399 -> **0.9971155347841053**, delta **+0.009462**, above
the preregistered +0.0010 band. **Decision: practical improvement.** Adopted as the new
reference. Best epoch 27 of 30. False negatives at 0.5: 1,396 -> 398. Cost: 73.62 min,
1,688 MiB.

**The question that remains unanswered:** which part of the system caused the gain?
Architecture, ImageNet initialisation, and learning rate moved together. Do **not** say
pretraining caused it. One seed is not a significance test.

**Decisions that were locked and executed**
- Input resolution: native 96x96. No 224 upsample.
- Stem: unmodified torchvision 7x7 stride-2. No CIFAR-style stem.
- Normalisation: ImageNet, matching `IMAGENET1K_V1`.
- Fine-tuning: full, from epoch 1. No freeze schedule.
- Optimiser: AdamW, peak LR 1e-4, cosine to 1e-6, weight decay 1e-4, 30 epochs, patience 7.
- Batch 64, FP32, no AMP. Batch 64 fitted (1,688 MiB).
- This is a **system comparison**. Architecture, pretraining, and LR moved together.

---

## Slide 8 — Error Analysis

**Status: measured. Descriptive analysis of the same validation split used to select
epoch 27.** Not independent confirmation, not cross-slide evidence, not a significance
test, not threshold tuning, not proof of shortcut learning, and not proof of spatial
reliance. Threshold remains **0.5, untuned**.

**Three headlines only:**
- **398 FN / 484 FP** on 44,005 patches (`pretrained_resnet18`, ROC-AUC
  0.9971155347841053; TN/TP 25,698 / 17,425).
- **Rare low-texture positives were disproportionately difficult.** 21 of 17,823
  positives have `pixel_std < 20`; 12/21 were FN (rate 0.5714 vs ≈ 0.02168 among the
  other positives). n=21 is very small. Descriptive follow-up, not a cause.
- **Coarse centre/border statistics did not separate errors.** FN vs TP and FP vs TN
  centre-minus-border distributions overlap and both cross zero. Coarse summaries are
  not localization attribution. Grad-CAM is the next slide.

**Figures on this slide (two, not eleven):**
1. `outputs/figures/pretrained_resnet18_error_pixel_std_by_label.png` — within-group
   fractions so FN/FP are visible; cutoff at 20.
2. `outputs/figures/pretrained_resnet18_error_gallery_fn_confident.png` — deterministic
   ranked prefix of 16 confident FN. No manual selection.

**If asked, not on the slide:**
- Low-texture negatives were easier on this split (FP 3/1,292 vs 481/24,890; RR 0.120).
  That does **not** distinguish shortcut learning from genuinely easy empty-background
  negatives.
- Most errors were not immediately adjacent to 0.5 (margin <0.05: 114 samples, 57 errors).
  Larger threshold movements remain untested. Threshold analysis remains unnumbered
  FUTURE work pending an explicit clinical error-cost objective.
- Four galleries exist (confident/boundary × FN/FP). No TP/TN “representative” gallery.

---

## Slide 9 — Grad-CAM

**Status: measured.** Positive-logit Grad-CAM on 128 preregistered samples of the
selected `pretrained_resnet18`. Same validation split as model selection. Not
independent confirmation, not cross-slide evidence, not attention, not a causal
explanation.

**One figure:** `outputs/figures/pretrained_resnet18_gradcam_presentation_rank1.png`
— rank-1 of the four locked **error** groups only: confident FN, boundary FN,
confident FP, boundary FP. Original patch beside overlay. **No TP/TN control is on
this slide.**

**One quantitative sentence (layer3, centre = 11.1% of area):**
On the preregistered layer3 target, Grad-CAM did not reveal a single consistent
pattern of positive-logit attribution concentration within the central 32×32.
Group distributions were broad and overlapping, and centre peaks were uncommon.
This does not establish spatial reliance.

**Say out loud, not as a caption:** the primary map is bilinear from 6×6 to 96×96,
so it is not pixel-precise. layer4 (3×3) differed — 13/16 confident FN and 16/16
confident TN were zero-CAM — and must not be mixed with the layer3 result.
Attribution outside the centre is not automatically a defect: class signal exists
across the full patch.

Keep this slide short (~45–60 s) so Slide 10 still fits the 10-minute total.

---

## Slide 10 — Conclusions

**Status: training results, descriptive error analysis, and Grad-CAM are measured.
The operating point still waits for a clinical error-cost (unnumbered FUTURE threshold
analysis; not approved).**

Established by measurement:
- **A 93,601-parameter CNN trained from scratch reaches validation ROC-AUC 0.987654** on
  96x96 histopathology patches, at 744 MiB of VRAM and under an hour of training.
- **The first result was not an architecture ceiling.** Holding the architecture and the
  data-related factors fixed and changing only the training protocol — epoch budget, cosine
  schedule, and early stopping together — moved the score from 0.979272 to 0.987654, and
  final-five validation-loss variability fell 19.6x. Both pre-registered hypotheses passed.
  No single one of those three changes can be credited, and early stopping did not fire.
- **Dataset-specific normalisation did not meet the practical improvement threshold** on
  this from-scratch protocol (delta −4.50e-5 vs 0.987654). ImageNet is retained. This is
  not equivalence and does not decide pretrained-ResNet preprocessing.
- **An ImageNet-pretrained ResNet18 system reaches validation ROC-AUC 0.997116**
  (epoch 27 of 30, 73.62 min, 1,688 MiB). Delta vs 0.987654 is **+0.009462**, above
  +0.0010. Adopted as the new project reference. Architecture, pretraining, and LR moved
  together; this does **not** isolate a cause.
- **A frozen late Kaggle submit of that checkpoint scored 0.9572 public / 0.9311
  private ROC-AUC.** Not used for selection. The drop from 0.997 is consistent with an
  optimistic patch split; it does not prove slide leakage.
- **On that selected system, 398 FN and 484 FP remain at untuned 0.5.** Rare low-texture
  positives were disproportionately difficult (12/21 FN). Coarse centre/border summaries
  did not separate errors. This is the model-selection split, not a new test.
- **Grad-CAM on layer3 did not show a single consistent centre-concentration pattern.**
  Distributions overlapped; centre peaks were uncommon. That is descriptive localization
  attribution, not spatial reliance.

Out of scope for this talk — the presentation is complete without them:
- The chosen operating point and its clinical rationale (threshold analysis remains
  unnumbered FUTURE work pending an explicit clinical error-cost; not approved).
- Whether additional depth (ResNet34) is worth it — **deferred**, not missing.
- What would be done next with more compute — optional, not a hole in the talk.

**Limitations, stated plainly and not as an afterthought:**
- No patient/slide metadata exists, so the random patch split **may produce an optimistic
  validation estimate** and does not measure independent cross-slide generalisation.
- The Kaggle test set was not used for model selection or threshold tuning. A frozen
  late submit scored **0.9572** public / **0.9311** private. Talk numbers for the
  selected system remain the validation figures unless the Kaggle scores are asked for.
- Three variables moved together in the converged run, so no single-component causal claim
  is available.
- The converged BaselineCNN's best epoch was the final epoch (30 of 30), so no hard
  performance ceiling has been demonstrated for that architecture. The selected ResNet18
  checkpoint is epoch 27 of 30.
- Dataset-specific vs ImageNet normalisation on this from-scratch protocol: delta −4.50e-5,
  inside the preregistered ±0.0010 band. ImageNet retained. Not equivalence; training-run
  variance unknown; does not decide pretrained-ResNet preprocessing.
- Training-run variance has never been estimated: no experiment has been repeated at a
  second seed.
- The 0.5 threshold is untuned. Phase 6: most errors were not immediately adjacent to it;
  larger threshold movements remain untested.
- Error analysis is of the model-selection split, not a held-out confirmation set.

---

## Speaker notes — the five things to get right about Experiment 2

These are the points most likely to be probed. Each answer is bounded by what was actually
measured.

1. **Why can you say 0.9793 was not a capacity ceiling?**
   Because capacity was the one thing held constant. Identical architecture, identical
   93,601 parameters, identical split, preprocessing, augmentation, optimiser, weight
   decay, batch size, and seed. Only the training protocol changed, and the score moved by
   +0.00838. A number that moves when you do not touch the model was not measuring the
   model alone: it depended on the original 10-epoch constant-LR protocol. Which part of
   the new protocol earned the gain is not identified.

2. **Why can you not claim cosine annealing caused the improvement?**
   Because three variables moved together: 10 -> 30 epochs, constant -> cosine, and no
   early stopping -> patience 7. The design can attribute the gain to the *combination*
   and nothing finer. Isolating cosine would need a fourth run — 30 epochs at a constant
   rate — which was not performed. Saying "cosine annealing gave us +0.86%" would be an
   unsupported causal claim, so it is not said. If pressed on why the experiment was
   designed that way: the question was whether the ceiling was real, not which knob owned
   the credit, and one run answered that at a third of the cost.

3. **Why is early stopping still described as untested?**
   It never fired. Experiments 2, 3, and 4 all have `stopped_early: false`. The worst
   streak is now 3 (ResNet18, epochs 28-30) against patience 7. The mechanism was armed
   and correct in the smoke tests, but no real run has ever exercised its stopping path.
   Claiming it "worked" would confuse "was present" with "was tested".

4. **Why does epoch 30 being the best epoch matter?**
   Because the run ended while still improving — ROC-AUC over the last four epochs went
   0.987450, 0.987479, 0.987560, 0.987650. The run reached 0.987654 and the best epoch was
   the final one, so no architecture ceiling was established. The measured qualifiers are
   that the learning rate had annealed to about 1.3% of peak, near `eta_min`, so the LR
   schedule was nearly exhausted, and that the final four epochs gained 2.0e-4 in total.
   Both describe this run; neither establishes what a longer schedule would return.
   Extending the schedule would be a new experiment, not a continuation.

5. **Why was ResNet18 compared against 0.98765 and not 0.97927?**
   Because comparing a pretrained ResNet against a deliberately under-trained 10-epoch CNN
   would credit the system with a gain that the change of training protocol already
   explains. That is precisely the confound Experiment 2 was run to remove. Later
   comparisons now use **0.997116**, and that number is a system result, not an isolated
   pretraining or architecture effect.

## Q&A preparation (2 minutes)

Likely questions and the measured answers:

- **"Isn't 0.86% a small improvement for triple the training time?"** In absolute terms
  yes; in error terms it removed about 40% of the remaining distance to a perfect score,
  and it halved false negatives from 2,868 to 1,396. The point of the run was not the
  headline number, though — it was removing a confound that would have contaminated every
  later architecture comparison.
- **"Did the model overfit with 3x the epochs?"** No sign of it in the measurements.
  Validation loss fell monotonically over the final stretch (0.1402, 0.1382, 0.1377,
  0.1372, 0.1370) and ROC-AUC rose alongside it. Training loss ended at 0.1498 against a
  validation loss of 0.1370, so validation was not tracking behind.
- **"Why did it take 57 minutes when you predicted 41?"** Per-epoch time drifted from
  about 58 s to about 150 s while peak VRAM stayed flat at 744 MiB. **The cause was not
  measured**, so no explanation is offered. Diagnosing it needs GPU clock, temperature,
  and host-load instrumentation the run did not collect. The practical consequence is that
  the old ~83 s/epoch figure is no longer a safe basis for budgeting.

- **"Why ROC-AUC and not accuracy?"** Threshold-free, and the classes are imbalanced
  59.50/40.50. Accuracy at a fixed 0.5 would reward a conservative model; the baseline is
  conservative (35.08% predicted positive against 40.50% actual).
- **"Why not just use a ResNet?"** Because "bigger model wins" is not a result. Without a
  converged baseline, any gain is confounded with training length.
- **"Is your validation trustworthy?"** It may be optimistic. There is no patient or slide
  identifier in this dataset, so whether same-slide patches span the split cannot be
  checked, and the split does not measure independent cross-slide generalisation. No
  cross-slide claim is made, and no grouping was invented. Phase 6 analysed that same
  split; it is not a second confirmation set.
- **"Did you prove a blank-background shortcut?"** No. Low-texture negatives were easier
  for this selected system on this split (FP 3/1,292 vs 481/24,890). That does not
  distinguish shortcut learning from correct recognition of genuinely easy
  empty-background negatives. Low-texture positives were rare (21/17,823) and
  disproportionately FN (12/21). n=21 is too small for a cause claim.
- **"Should you just move the 0.5 threshold?"** Most errors were not immediately adjacent
  to 0.5. Larger movements remain untested, need a clinical error-cost, and are
  unnumbered FUTURE threshold analysis. Do not claim they cannot help.
- **"Where is the Grad-CAM mass?"** On layer3 there was no single consistent
  concentration in the central 32×32. Group distributions overlapped; centre peaks were
  uncommon. That is not spatial reliance and not “where the model looks.” layer4 is a
  different, coarser map (many zero-CAMs on confident FN and all confident TN) and must
  not be mixed with layer3. The presentation figure is rank-1 errors only; TP/TN
  controls are in the metrics table, not on that slide.
- **"Are your numbers reproducible?"** Reported classification metrics are re-computed
  from the saved checkpoint under deterministic cuDNN. Evaluation JSONs were
  byte-identical across repeated processes: **three** for the from-scratch baseline,
  **two** for the converged baseline, **two** for pretrained ResNet18. Grad-CAM uses the
  same `deterministic_cudnn()` helper. Two independent noncanonical smoke generations
  produced byte-identical CSV, JSON, and PNG files and equal CAM hashes. Canonical
  Grad-CAM artifacts are pinned by SHA-256 in Experiment 6. That does **not** mean the
  canonical 128×2 Grad-CAM run was repeated twice. Training keeps the cuDNN autotuner on
  for speed, so a retrain is not bitwise identical; the measured evaluation impact is
  3e-6 ROC-AUC.
- **"Why 96x96 and not 224x224?"** No measured reason to upscale, and it costs about 5.4x
  the compute per image. EDA showed signal across the whole native patch.
- **"Why did you keep ImageNet normalisation when the dataset statistics differ?"** They
  were kept so Experiments 1 and 2 would share preprocessing with the planned pretrained
  runs. Experiment 3 then tested the dataset statistics under the converged from-scratch
  protocol: ROC-AUC 0.987609 vs 0.987654, delta −4.50e-5, inside the ±0.0010 band. No
  practical improvement, so ImageNet stays. That is not equivalence, and it does not
  decide preprocessing for ImageNet-pretrained ResNets. The statistics themselves were
  fitted on the training split alone — mean 0.702 / 0.546 / 0.696.
- **"Didn't computing those statistics leak the validation set?"** No. The ID list came
  from `train_split.csv` only; `val_split.csv` was never opened and the test directory was
  never touched. The frozen statistics are then applied to validation too, which is the
  correct thing to do — the estimator saw no held-out pixel, and applying a fixed transform
  to unseen data is exactly what deployment does.
- **"What was your Kaggle score?"** Late submit of the frozen epoch-27 checkpoint:
  public ROC-AUC **0.9572**, private **0.9311**. That is not the 0.997 validation
  number, was not used to pick the model, and does not prove slide leakage. The drop
  is consistent with an optimistic random patch split.
- **"Can you run one image?"** Yes: `scripts/predict.py` on one local 96x96 `.tif` /
  `.tiff`, from the git-ignored checkpoint. Scores are uncalibrated; they are not
  clinical probabilities. A fresh clone cannot run this until
  `outputs/checkpoints/pretrained_resnet18_best.pt` is present locally. This is not
  clinical deployment.
