# Presentation Notes

Working memory for the **2 September** presentation: 10 minutes plus 2 minutes Q&A.
Organised slide by slide. Roughly one minute per slide, with the two results slides given
the most time.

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
is not cropped to 32x32) and once in the Grad-CAM discussion.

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
  - **HYPOTHESIS, untested:** this may let a model learn "blank background -> negative"
    as a shortcut instead of tumour morphology. Say "we identified a risk", not "the model
    does this". Testing it is the error-analysis phase.
- **Centre vs border:** within each class, statistics of the central region and the border
  region are similar. So the class signal is **not confined to the labelled central
  32x32 region**. This is the measured justification for keeping the full 96x96 patch.
- Dataset channel means: approximately **R 0.7025, G 0.5463, B 0.6965** — far from
  ImageNet's 0.485 / 0.456 / 0.406. Flagged here, revisited on the preprocessing slide.

**Validation split and its limitation**
- Deterministic stratified split, seed 42: **176,020 train / 44,005 validation**, with
  provenance in `data/split_metadata.json`.
- **No patient, slide, or WSI metadata exists in this dataset.** Patches cut from the same
  whole-slide image can therefore land on both sides of the split.
- Consequence, to state explicitly and not bury: **validation ROC-AUC is an upper bound**
  on cross-slide generalisation. No cross-slide claim is made anywhere in this project,
  and no patient grouping was fabricated to pretend otherwise.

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

**ImageNet normalisation — an intentional choice, and an honest one**
- Chosen so that the from-scratch baseline and the planned ImageNet-pretrained backbones
  see **identical preprocessing**. If normalisation changed at the same time as the
  architecture, the transfer-learning comparison would be confounded and neither number
  would mean anything.
- Held **fixed** across every experiment so far, for the same reason.
- Stated as a limitation, not defended as optimal: the dataset's own channel means
  (~0.70 / 0.55 / 0.70) are far from ImageNet's, so this is an **untested confound**. A
  dedicated dataset-specific normalisation experiment is on the roadmap as the controlled
  way to settle it.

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
   epoch 9's 0.1926. Ten epochs was a **budget, not a convergence point**.
3. ROC-AUC peaked at epoch 9 while validation loss kept improving — ranking quality and
   calibrated loss disagreed.
4. **The operating point was unstable.** Epoch 2 gave precision 0.617 at recall 0.950;
   epoch 6 gave precision 0.961 at recall 0.778. The ranking was learning; where the
   boundary sat was not settling. Standard deviation of validation loss over the last five
   epochs was **0.023**, large next to the 0.007 total improvement across those same
   epochs.
5. At threshold 0.5 the model is **conservative**: 35.08% predicted positive against a
   true rate of 40.50%, trading recall (0.839) for precision (0.969). In a screening
   setting that is the wrong direction, which motivates the threshold work.

**Reproducibility footnote, if asked.** Training runs with `cudnn.benchmark=True` for
speed; evaluation pins deterministic cuDNN. Measured difference between the two regimes:
**3e-6 in ROC-AUC and 4 of 44,005 samples**, because 12 patches sit within 0.001 of the
threshold and none within 0.0001. Reported metrics are the deterministic ones, verified
byte-identical across three separate processes.

---

## Slide 6 — Converged Baseline (status only)

**Status: READY TO RUN, NOT YET EXECUTED. No results exist. Do not present a number here
until the run has happened.**

**The question.** Was 0.9793 the **capacity** of a 93,601-parameter network, or just the
edge of a 10-epoch budget at a constant learning rate? Training loss was still falling
when the budget ran out, so the ceiling was never demonstrated. Until this is settled, any
later claim that a bigger architecture "beats the baseline" is **confounded with training
length** — and that is the real reason this experiment exists.

**Hypotheses, recorded before the run**
- **H1:** validation ROC-AUC reaches >= 0.983.
- **H2:** standard deviation of validation loss over the final five epochs falls below
  0.010, versus a measured 0.023 in the baseline.

**What changes** (exactly three things)

| Variable | Baseline | Converged baseline |
|---|---|---|
| Max epochs | 10 | 30 |
| LR schedule | constant 1e-3 | cosine annealing 1e-3 -> 1e-5, `T_max=30` |
| Early stopping | none | patience 7 on validation ROC-AUC |

**What stays fixed:** architecture and parameter count (93,601), native 96x96 input,
`ToTensor` /255, ImageNet normalisation, D4 augmentation, AdamW, weight decay 1e-4, peak
LR 1e-3, batch size 64, seed 42, `BCEWithLogitsLoss`, no class weights, no pretrained
weights, the same 176,020 / 44,005 split, selection on validation ROC-AUC, threshold 0.5.

**Fairness statement — say this, do not skip it.** Three variables move together, so a
positive result shows the **combination** helps. It will not be claimed that cosine
annealing specifically caused any gain. That trade was accepted deliberately: the question
being asked is whether the ceiling was real, not which knob owns the credit.

**Expected cost:** approximately 41 minutes (30 x 82.9 s measured per-epoch), less if early
stopping fires; roughly 760 MiB peak VRAM.

**Why both outcomes are useful:** if H1 fails while H2 holds, that is positive evidence of
a genuine **capacity limit** — which is exactly the "identify limitations" beat the
narrative needs before introducing a larger architecture.

**Results:** _pending._

---

## Slide 7 — Transfer Learning (placeholder)

**Status: NOT STARTED. No results.**

**Planned comparison, under the same convergence protocol:**

| Model | Parameters | Pretrained | ROC-AUC | Notes |
|---|---|---|---|---|
| Baseline CNN | 93,601 | no | _pending_ | reference |
| ResNet18 | _pending_ | ImageNet | _pending_ | |
| ResNet34 | _pending_ | ImageNet | _pending_ | only if ResNet18 justifies it |
| EfficientNet-B0 | _pending_ | ImageNet | _pending_ | optional |

**The question:** do ImageNet features transfer to 96x96 histopathology patches at all?
Natural images and stained tissue are very different domains, so this is **not assumed** to
help.

**Decisions to make before running, each a potential confound**
- Input resolution: native 96x96 versus upscaling to 224x224, which costs roughly 5.4x the
  compute per image.
- Normalisation: ImageNet statistics versus the measured dataset statistics.
- Freeze-then-finetune versus full finetuning.

**Constraint:** 7.96 GiB VRAM and 16 GB system RAM. Batch size may need to drop, and if it
does, that is itself a change to declare rather than hide.

---

## Slide 8 — Error Analysis (placeholder)

**Status: NOT STARTED. No results.**

Planned analyses, in the order they will be presented:

- **False positives:** what do they look like, and do they share pixel statistics?
- **False negatives:** the clinically expensive error. The baseline made **2,868** of them
  against 481 false positives at threshold 0.5, so this is where the analysis has to
  start.
- **Shortcut test (HYPOTHESIS, untested):** do errors concentrate in the low-texture
  negative population found in EDA? That would be evidence for a "blank background ->
  negative" shortcut rather than learned tumour morphology.
- **Confidence histogram:** distribution of predicted probability, split by correct and
  incorrect, plus hardest examples ranked by margin. The baseline already shows the
  relevant fragility — 12 validation patches sit within 0.001 of the threshold.
- **Grad-CAM visualisation:** overlays for true positives, false positives, and false
  negatives. Specifically, does attention fall inside the labelled central 32x32 region?
  Note in advance: EDA found signal spread across the whole patch, so attention outside
  the centre would **not** by itself indicate a defect.
- **Threshold trade-off:** ROC and precision-recall curves, F1-optimal and Youden
  thresholds, and a stated operating point with a clinical rationale — moving off the
  arbitrary 0.5. Thresholds are selected on **validation only, never on test.**

---

## Slide 9 — Conclusions (placeholder)

**Status: to be written only once the experiments above have produced measured results.**

Structure to fill in:
- What was built, and what it scored.
- Whether the baseline's ceiling was budget or capacity (from the converged run).
- Whether ImageNet transfer helped on this domain, and at what compute cost.
- What the model gets wrong, and whether it relies on a shortcut.
- The chosen operating point and why.
- **Limitations, stated plainly:** no patient/slide metadata exists, so validation is an
  upper bound on cross-slide generalisation; the Kaggle test set was never used for model
  selection or threshold tuning; ImageNet normalisation on a from-scratch model remains an
  untested confound unless the normalisation experiment is run.
- What would be done next with more compute.

---

## Q&A preparation (2 minutes)

Likely questions and the measured answers:

- **"Why ROC-AUC and not accuracy?"** Threshold-free, and the classes are imbalanced
  59.50/40.50. Accuracy at a fixed 0.5 would reward a conservative model; the baseline is
  conservative (35.08% predicted positive against 40.50% actual).
- **"Why not just use a ResNet?"** Because "bigger model wins" is not a result. Without a
  converged baseline, any gain is confounded with training length.
- **"Is your validation trustworthy?"** It is an upper bound. There is no patient or slide
  identifier in this dataset, so same-slide patches may span the split. No cross-slide
  claim is made, and no grouping was invented.
- **"Are your numbers reproducible?"** Reported metrics are re-computed from the saved
  checkpoint under deterministic cuDNN and were verified byte-identical across three
  processes. Training keeps the cuDNN autotuner on for speed, so a retrain is not bitwise
  identical; the measured impact is 3e-6 ROC-AUC.
- **"Why 96x96 and not 224x224?"** No measured reason to upscale, and it costs about 5.4x
  the compute per image. EDA showed signal across the whole native patch.
- **"Why did you keep ImageNet normalisation when the dataset statistics differ?"** To keep
  preprocessing identical between from-scratch and pretrained runs so the comparison is not
  confounded. It is a declared, untested confound with a dedicated experiment planned.
