# Research Protocol — Does a pneumonia classifier's FP32 evidence survive INT8 deployment?

**Status:** pre-specified. Written 2026-11-16, 22:00 (UTC+05:45), *before* any result of the
patient-level experiments existed (the first training run started 21:55 the same evening).
This document supersedes `RESEARCH_PLAN.md`. All earlier results (image-level split,
Hugging Face copy of Kermany) are **not used** in this study.

Any change made after results are seen is recorded in §9 (Deviations) with date and reason.

*Amendment A (2026-11-16, 22:02, before any evaluation had been run — fold 0 of the first model was still
training): §5.3 now carries the FP32 threshold over to INT8 (re-selection moved to
RQ4a, §5.4), and PTQ calibration images are a seeded random sample instead of the first
batches of a path-sorted (class-ordered) loader.*

*Amendment B (2026-11-16, before any evaluation had been run): §6 now defines how the
"best INT8 variant" of each model is chosen for RQ2 — on validation data only, never on
test. ECE is specified as binary top-label ECE.*

---

## 1. Problem

Lightweight chest X-ray (CXR) pneumonia classifiers are **trained, selected, calibrated and
explained in full precision (FP32)**, but are **deployed in INT8** to fit the memory and
latency budgets of low-resource settings. Whether the evidence gathered in FP32 still holds
for the INT8 model that is actually deployed is rarely checked:

1. *Which model to deploy* — selected on FP32 metrics.
2. *What its probabilities mean* — calibration measured on FP32.
3. *What the model looks at* — saliency maps computed on FP32.

## 2. Gap in prior work

- **Ozdemir & Li (CHIL 2026, PMLR 333:952–965)** — the closest work — show INT8
  post-training quantization (PTQ) degrades discrimination and calibration across three
  medical datasets and eight backbones, and that quantization-aware training (QAT) recovers
  it. Their PTQ uses PyTorch's **default** quantization configuration only (verified in their
  released code); they do **not** measure memory, test post-hoc recalibration, analyse
  explanations (listed by them as high-priority future work), or study pediatric pneumonia.
- **Rabbi et al. (arXiv 2607.22872, 2026)** show quantization changes Grad-CAM/LIME
  explanations on non-medical binary tasks; no expert ground truth for localisation.
- No study found evaluates whether quantization moves explanations **away from
  radiologist-marked pathology** on CXR.

## 3. Aim and research questions

**Aim:** determine whether the model choice, probability calibration and explanation
localisation established in FP32 remain valid for the INT8 model deployed on CPU, for
binary pediatric pneumonia detection.

| RQ | Question | Hypothesis |
|---|---|---|
| RQ1 | How do discrimination and calibration change under INT8 PTQ, and how much depends on the quantization configuration? | H1a: per-channel PTQ has a smaller AUC drop than default PTQ for depthwise-separable backbones (EfficientNet-B0, MobileNetV3-Small). H1b: calibration degrades relatively more than discrimination. |
| RQ2 | Does the model ranked best in FP32 remain best once deployed in INT8, when accuracy, calibration, size, latency and peak RAM are considered together? | H2: the INT8 ranking differs from the FP32 ranking. |
| RQ3 | Does INT8 quantization move the explanation away from radiologist-marked lung opacity? | H3: INT8 occlusion maps place less attribution inside expert boxes than the FP32 maps of the same model. |
| RQ4 | Can reliability be restored (a) post hoc without retraining, (b) with QAT? | H4a: validation-fitted temperature scaling + threshold re-selection restore ECE and specificity within the margins of §6. H4b: QAT does so where post-hoc fails. |

## 4. Data

| Role | Dataset | Details |
|---|---|---|
| Train / validation / test | Kermany 2018, **original release** (Mendeley `rscbjbr9sj` v2, `ChestXRay2017.zip`, CC BY 4.0) | Train pool 5,232 images → 5,206 after removing 26 byte-identical duplicates. Official test set kept unchanged: n = 624 (234 normal, 390 pneumonia). |
| External test (RQ1, RQ2) | RSNA Pneumonia Detection (adult) | "Normal" → NORMAL, "Lung Opacity" → PNEUMONIA, "No Lung Opacity / Not Normal" excluded. **Fixed subset: 2,000 patients (1,000 + 1,000), seed 42**, one image per patient. |
| Localisation ground truth (RQ3) | RSNA "Lung Opacity" bounding boxes (radiologist-drawn) | **Fixed subset: 300 Lung-Opacity patients, seed 42**, drawn independently of the RQ1 subset (RSNA is never used for training or fitting). |

**Patient-level integrity.** Patient IDs are parsed from original filenames. Bacterial and
viral `person` numbers are separate namespaces (the official train/test split shares 0
same-type IDs out of >1,000, but 170 cross-type ones). The official test set is
patient-disjoint from training. Validation and cross-validation folds are built with
`StratifiedGroupKFold` by patient. (Measured: an image-level 80/20 split would have put
400/1,042 = 38% of validation images in the same patient as a training image.)
Report: `results/patient_split/metrics/dataset_validation.json`.

## 5. Methods

### 5.1 Models and training
EfficientNet-B0, ResNet-18, MobileNetV3-Small (ImageNet-pretrained, shared binary head),
identical pipeline (`configs/patient_split/*.yaml`). 5-fold patient-grouped
cross-validation; every fold's checkpoint is evaluated on the same official test set.
Training on Apple MPS.

### 5.2 Precision variants (per checkpoint)
| Variant | Definition |
|---|---|
| FP32 | Trained checkpoint. |
| PTQ-default | FX static PTQ, `get_default_qconfig_mapping(backend)` (as in Ozdemir & Li). |
| PTQ-perchannel | FX static PTQ, per-channel symmetric INT8 weights + histogram activation observers. |
| QAT (EfficientNet-B0 only) | §5.5. |

Backend: `qnnpack` (only engine available on the Apple ARM host; reported as a limitation).
Calibration data for PTQ: a **seeded random sample (seed 42) of 512 images** of the
**patient-clean validation fold**, non-augmented (the loader is path-sorted, i.e. class-ordered,
so "first N batches" would be almost all NORMAL). The test set is never used for any fitting.

### 5.3 Deployed operating point (fixed before results)
For every model and fold, the decision threshold is chosen on that fold's validation set
from the **FP32** outputs, as **the highest threshold giving validation sensitivity ≥ 0.95**
(screening setting: missed pneumonia is the costlier error). The **same threshold is carried
over unchanged to every INT8 variant of that checkpoint** — this is what happens when a
model validated in FP32 is quantized for deployment, and is exactly the transfer this study
tests. It is applied unchanged to the test set and to RSNA. Results at the conventional 0.5
threshold are reported as secondary.

### 5.4 Post-hoc recalibration (RQ4a)
Fitted on the validation fold's outputs of the *quantized* model, applied unchanged to test:
(i) temperature scaling (single scalar, NLL); (ii) threshold re-selection on the quantized
model's validation outputs by the rule of §5.3. Both are compared with the carried-over
FP32 threshold of §5.3.

### 5.5 QAT (RQ4b)
EfficientNet-B0, initialised from each fold's FP32 checkpoint, same per-channel qconfig
with fake quantization; 3 epochs, AdamW, lr 1e-5, same training augmentation; observers
frozen after epoch 2, BatchNorm statistics frozen after epoch 1; then converted to INT8 on
`qnnpack`. **Timing gate:** one fold is run first; if it takes ≤ 1 h, all 5 folds are run,
and QAT is extended to MobileNetV3-Small; otherwise QAT is run on all 5 EfficientNet-B0
folds only. The fake-quant model is not used for evaluation — only the converted INT8 model.

### 5.6 Efficiency (RQ2)
Per model × variant, on fold 0 checkpoints (weights do not change cost): on-disk size of
the deployable artefact; CPU latency at batch 1 (warm-up, then repeated timing; mean and
p95); peak inference memory as the kernel high-water mark (`ru_maxrss`) increase over a
full test-set pass, 5 runs in fresh processes, median and range (`src.memory_worker`).

### 5.7 Explanations (RQ3)
**Occlusion sensitivity** (gradient-free, so computed on the *real* INT8 model; a pilot
showed the fake-quant twin does not reproduce INT8 outputs: r = 0.78): 32 × 32 px grey
patch, stride 16, on the 224 × 224 input; attribution = drop in pneumonia logit.
Same procedure for FP32 and INT8. Fold 0 checkpoint of each model. Variants whose test
AUC < 0.90 are declared *collapsed* and excluded from RQ3 (reported as such).
Metrics per image: (i) **box energy** = share of positive attribution inside the union of
expert boxes; (ii) **pointing hit** = maximum of the map falls inside a box; (iii) FP32-vs-INT8
**map agreement** = Spearman correlation and top-10% IoU. Chance level for (i) is reported
as the box-area fraction.

## 6. Outcomes and decision rules

**Primary outcomes:** binary top-label ECE (10 equal-width confidence bins) and specificity at the deployed operating
point, official test set. **Secondary:** ROC-AUC, Brier score, sensitivity, accuracy, F1;
RSNA versions of all; efficiency metrics; RQ3 metrics.

**An INT8 variant is "reliability-equivalent" to its FP32 model** if, averaged over the 5
folds, **ΔAUC ≥ −0.01**, **ΔECE ≤ +0.02** and **Δspecificity ≥ −0.05** at the deployed
operating point.

**Best INT8 variant of a model (for RQ2)** — chosen on **validation** outputs only: among
that model's INT8 variants with mean validation AUC ≥ 0.90, the one with the highest mean
validation specificity at the carried-over FP32 threshold (§5.3). If none qualifies, the
model has no deployable INT8 variant and is reported as such.

**Deployment ranking (RQ2)** — applied identically to FP32 and to the best INT8 variant of
each model: (1) eligible if test AUC ≥ 0.90, size < 50 MB, peak inference RAM < 2 GB;
(2) among eligible, rank by mean specificity at the deployed operating point; (3) ties
(difference < 0.01) broken by lower mean ECE. *Ranking reversal* = the top model differs
between FP32 and INT8.

**H3 supported** if INT8 box energy < FP32 box energy (paired, per image, Wilcoxon
signed-rank, two-sided α = 0.05) with median paired difference reported with bootstrap CI.

## 7. Statistical analysis

- Per fold: paired comparison FP32 vs each INT8 variant on identical test images —
  DeLong test for AUC; paired bootstrap (2,000 resamples) for ECE and specificity differences.
- Across folds: mean ± SD of each metric and of each paired difference, and the number of
  folds (out of 5) in which the effect has the hypothesised sign.
- Effect sizes with 95% CIs are the primary report; p-values are descriptive (no
  multiplicity correction; stated as a limitation).

## 8. Outputs

All results under `results/patient_split/`; checkpoints under `models/patient_split/`.
Every number in the thesis must trace to a file there.

## 9. Deviations log

| Date | Change | Reason |
|---|---|---|
| 2026-11-17 | RQ3 FP32-vs-INT8 Spearman agreement is computed only over images where both 13×13 occlusion grids vary; images with a constant grid (output unchanged by any occlusion) and images with no positive attribution are counted and reported separately. RQ3 re-run; first-run summary kept as `rq3_summary_run1.json`. | First run returned NaN for EfficientNet-B0 INT8 because some INT8 grids were constant (Spearman undefined). Computation fix only; metrics, subset and decision rule unchanged. |
| 2026-11-17 | Reporting addition (no rule changed): deployed **sensitivity** per fold is reported next to the §6 equivalence verdict. | §6 equivalence omits sensitivity; ResNet-18 PTQ-default passes it on the 5-fold mean while fold 4 drops to sensitivity 0.690. Seen after results; the verdict is not altered, only qualified. |
| 2026-11-17 (before any QAT result) | QAT (§5.5) runs on **CPU**; activation quantizers use the **histogram** observer and are **calibrated once** (fake-quant off) on the same seeded 512 validation images as PTQ, then **kept fixed** during fine-tuning; weight observers update until frozen after epoch 2. Everything else in §5.5 unchanged. | Fake quantization is not implemented on Apple MPS. Moving-average min/max activation ranges set from the first augmented batch gave a broken start in a smoke test; histogram calibration gives a start equal to PTQ-perchannel (train-mode loss 0.256 vs FP32 0.200), so QAT's effect is isolated to the fine-tuning. Per-step histogram updates are impractically slow. |
| 2026-11-17 | Timing gate (§5.5) record. Fold 0 wall time 6,522 s included a lid-closed sleep (08:10:38–09:01:18, 3,040 s); active time ≈ 3,482 s ≤ 3,600 s → gate **passed**, QAT extended to MobileNetV3-Small as specified. Fold 1 then ran uninterrupted in **3,730 s** (> 3,600 s). | Disclosure: the pass was borderline and the sleep-corrected estimate was slightly optimistic. The gate is a feasibility rule (it cannot change any outcome) and was applied to fold 0 exactly as written; the decision is not reversed. |
| 2026-11-17 14:30 (before the QAT efficiency run) | The **reported** efficiency numbers (§5.6) are those from a re-run on an **idle machine at night** (scheduled 23:30, same script, 5 repeats, all variants incl. QAT). The afternoon run inside the QAT chain is kept on disk as `efficiency_daytime.json` but not reported. Decided before either measurement existed. | The afternoon run overlaps with the author's normal use of the machine, which would add CPU contention to the latency timings. Accuracy, calibration and RQ3 results are unaffected by machine load. |
| 2026-11-17 17:10 | The idle re-run is moved from 23:30 to now: the author restarted the machine and confirmed it will be idle. It starts once the 1-minute load average is < 2.0 (post-boot activity settled), or — if that has not happened after 30 min (added 17:14, before any measurement) — at the 30-min mark at whatever load there is; the load at start and end is logged and will be reported. Same script, 5 repeats, all variants. | The machine was idle earlier than planned; the requirement (idle machine) is unchanged. Disclosure: the daytime run's model sizes and peak-RAM values were displayed in the provisional RQ2 table at 15:44 (sizes are file sizes and do not depend on load); daytime latencies were not inspected. |
| 2026-11-18 | **Correction** to the 2026-11-17 QAT deviation entry above: the cited smoke-test loss of 2.73 was measured on single-class (all-NORMAL) batches, a flaw of the smoke test itself, and is not evidence about moving-average initialisation. The QAT design is unchanged; its rationale is that histogram calibration makes QAT start exactly from the PTQ-perchannel model, isolating the effect of fine-tuning, and that per-step histogram updates are too slow on CPU. | Accuracy of the record. |

### Amendment C — exploratory diagnostic of the MobileNetV3-Small INT8 failure (2026-11-18, before running)

Not a pre-registered hypothesis test: it explains an observed result and changes no
reported number. MobileNetV3-Small QAT reached a healthy training loss (~0.22) yet its
converted INT8 model stayed collapsed (test AUC 0.75 ± 0.09, specificity ≈ 0). Two
explanations are distinguished on **fold 0 only**, scored on the fold's validation set and
the official test set (AUC, ECE, specificity at the carried-over FP32 threshold):

- **D1 — simulation vs deployment.** QAT is re-run on fold 0 with exactly the §5.5 /
  deviation-log settings, and both the fake-quantized model (eval mode) and the converted
  INT8 model are evaluated. A working fake-quant model with a failing converted model
  points to the conversion / `qnnpack` kernels, not to MobileNetV3's quantizability.
- **D2 — which component breaks.** PTQ-perchannel is repeated with one component group
  left in FP32 at a time: (a) all `Hardswish`, (b) all `Hardsigmoid` (SE gates), (c) all
  `SqueezeExcitation` blocks, (d) first convolution, (e) classifier head. Recovery of
  test AUC ≥ 0.90 when a group is excluded identifies that group.

Outputs: `results/patient_split/diagnostics/mnv3_*`. Reported as a diagnostic in the
discussion of RQ4b; the protocol's RQ4b verdict for MobileNetV3-Small is not changed.

*Addendum C.1 (2026-11-18, after the first D2 run, before D1 finished):* inspecting the
converted model showed (i) `Hardsigmoid` is never quantized by PyTorch FX (a fixed-qparams
op whose qconfig is ignored), so D2(b) is a no-op and the SE gates are FP32 in every run;
(ii) excluding `Hardswish` by object type had no effect (all 18 stayed INT8), so D2(a) and
D2(f) were invalid. D2(a)/(f) are re-run excluding Hardswish **by module name**. Because no
single group restored accuracy, **D3 — depth localisation** is added: PTQ-perchannel with
only feature blocks 0..k quantized (blocks > k and the classifier head in FP32), for every
k, to find the first block at which test AUC falls below 0.90.

*Addendum C.2 (2026-11-18, after D1–D3):* D1 showed the fake-quant QAT model is healthy
(test AUC 0.960) while its converted INT8 model collapses (0.798); D3 showed that quantizing
only feature block 0 (conv → BN → Hardswish) already collapses the model; Hardswish could not
be excluded by type or name (identical outputs). **D4 — kernel unit test:** the quantized
`Hardswish` operator on `qnnpack` is compared with float `hardswish` on the same quantized
inputs, using both synthetic inputs and the scale/zero-point of the model's first quantized
Hardswish; the error is compared with that of a control quantized op (ReLU) and with the
INT8 rounding step. *Result:* the quantized Hardswish kernel is exact (0 LSB error, synthetic and in-model),
so it is **not** the cause. The model's first quantized conv output spans about −90 to +84
(scale 0.68). **D5 — layer comparison:** for the "only block 0 quantized" model, each
converted layer of block 0 is compared with the corresponding FP32 layer (conv+BN output,
Hardswish output) on the same 64 validation images (range, SQNR in dB). *Result:* block-0 SQNR ≈ 18 dB (moderate), but FP32 block-0 activations have extreme
outliers (1st–99th percentile −6.8…4.9, extremes ±229; INT8 grid step 0.68, clipped at ±90),
and the network output SQNR collapses to −2.3 dB. **D6 — sensitivity test without any
quantization:** in the FP32 model only, block 0's output is perturbed by (a) Gaussian noise
with the 8-bit rounding standard deviation (step/√12 at the observed step 0.68) and (b)
clipping to the observed INT8 range [−90.05, 83.91]; test AUC and specificity at the
carried-over threshold are reported (noise: mean of 5 seeds). *Result:* MobileNetV3 FP32 with 8-bit-sized noise at block 0 → test AUC 0.587
(clean 0.980); clipping alone → no change. The EfficientNet-B0 contrast used MobileNetV3's
step (0.68), not its own, and also collapsed (0.38) — so that contrast is uninformative.
**D6b (correction):** EfficientNet-B0's own block-0 INT8 step and FP32 activation
percentiles are measured from its PTQ-perchannel model, and the noise test is repeated with
that step; the MobileNetV3 vs EfficientNet difference is then judged by step size relative to
the typical activation range. *Result:* EfficientNet-B0's own block-0 step is 0.57 (3.6 % of its p1–p99 span, vs
12.8 % for MobileNetV3). With its own-step noise, FP32 EfficientNet-B0 **also** collapses (AUC
0.61) although its real PTQ model works (0.94): i.i.d. noise is **not** a valid proxy for INT8
rounding, so D6 does **not** establish the mechanism and that interpretation is withdrawn.

**Conclusion of Amendment C (stated for the thesis):** established — (1) the MobileNetV3-Small
QAT model works in fake-quant simulation (test AUC 0.960) but not after conversion to real INT8
on `qnnpack` (0.798); (2) quantizing feature block 0 alone suffices to collapse PTQ; (3) the
quantized Hardswish kernel is exact; (4) block-0 INT8 resolution relative to the typical
activation range is ~3.5× coarser than EfficientNet-B0's, owing to extreme activation
outliers (up to ±229). Not established — the causal mechanism; it is reported as an open
limitation. Methodological consequence: fake-quant (simulated) accuracy is not a reliable
stand-in for the deployed INT8 model's accuracy and must not be reported in its place.

### Amendment D — exploratory additions after the main results (2026-11-18, before running)

Added after a critical review of the completed study; labelled exploratory, they do not
change any pre-specified verdict.

- **D-1 In-domain explanation stability.** RQ3 used only adult RSNA images, so explanation
  drift could be confounded with domain shift. FP32-vs-INT8 occlusion-map agreement
  (Spearman over the 13×13 grid, excluding and counting constant grids; IoU of the top-10%
  pixels) is computed on the **official Kermany test set** — a seeded stratified sample of
  300 images (150 per class, seed 42) — for fold 0, for every non-collapsed INT8 variant
  (same occlusion settings as §5.7). Medians with 95% bootstrap CIs are compared with the
  RSNA values. Interpretation fixed now: drift is "not explained by domain shift" if
  EfficientNet-B0's INT8 median agreement is below ResNet-18 PTQ-perchannel's with
  non-overlapping CIs in-domain as well.
- **D-2 Single-image memory.** The §5.6 RAM figure is the increase during a batch-32 pass.
  For deployment, each fold-0 artefact is also measured in a fresh process: (a) resident
  memory added by loading the model, (b) peak increase during batch-1 inference over 100
  test images; 5 repeats, median and range, idle machine (1-min load average < 2.0, or the
  load at start is reported).

### Amendment E — exploratory uncertainty analysis (2026-11-28, before running)

Added after review; does not change any pre-specified verdict. For each INT8 variant, the 624
official test images are resampled with replacement (2,000 resamples, seed 42; the same resample
for all five folds), and the FP32-minus-INT8 differences in AUC, ECE and deployed specificity
are averaged over folds. Reported: 90% and 95% percentile CIs. **Equivalence (TOST, α = 0.05):**
the 90% CI lies entirely inside the §6 margins. The same bootstrap gives a CI for the
specificity difference between the two leading INT8 models of RQ2.

### Amendment F — explanation stability on all five folds (2026-11-28, before running)

Exploratory; extends Amendment D-1 from fold 0 to folds 0–4. INT8 artefacts for folds 1–4 are
built and saved: PTQ variants are rebuilt deterministically (same calibration sample) and checked
against the stored test logits; EfficientNet-B0 QAT is re-run with the §5.5 procedure into
`results/patient_split/ptq_rerun/` (the reported QAT results are not replaced), and each re-run's
test AUC is compared with the original run. Kermany in-domain FP32-vs-INT8 agreement (same 300
images, same occlusion settings) is then computed per fold and summarised by the median over
folds and the per-fold range. Interpretation rule unchanged from D-1, now required in each fold.

**F-2 (added 2026-11-28 after the Kermany fold runs, before running F-2).** The RQ3 RSNA analysis
(box energy, pointing hit, agreement; §5.7 settings unchanged) is likewise run on folds 1–4 with
each fold's own FP32 and INT8 models; a variant is excluded in a fold where its test AUC < 0.90.
Reported: median over folds of the per-fold values, the range, and for box-energy differences the
number of folds whose 95% bootstrap CI excludes zero.

**F-3 (added 2026-11-28, after results; sensitivity checks).** (a) EfficientNet-B0 PTQ-perchannel
is excluded in fold 3 by the collapse rule (test AUC 0.895); its Kermany agreement is computed
anyway and reported separately (`*_fold3_sensitivity.*`), not pooled. (b) A training-log check
found that EfficientNet-B0 fold 3 early-stopped at epoch 9, one epoch after the backbone unfreeze,
because the patience counter is not reset at the unfreeze (the only one of 15 models stopped
before fine-tuning ran). That fold was retrained with the counter reset
(`scripts/sensitivity_fold3_retrain.py`, `train.reset_patience_on_unfreeze`); the protocol runs
keep the original behaviour.

**Results of Amendment F.** All 12 rebuilt PTQ artefacts reproduce the stored test logits exactly
(max |diff| 0.0); the four EfficientNet-B0 QAT re-runs reproduce the original test AUCs to four
decimals (`results/patient_split/analysis/fold_artifacts.json`). The D-1 interpretation rule holds
in 9 of 9 fold-wise comparisons. Box-energy shifts keep their direction but are significant in
3/4 (EfficientNet-B0 PTQ-perchannel), 3/5 (QAT) and 4/5 folds (ResNet-18 both PTQ variants) only,
so the fold-0 statement "all paired differences significant" is withdrawn. F-3(a): ρ = 0.09.
F-3(b): with the reset, fine-tuning ran to epoch 14 but validation AUC never exceeded the epoch-2
value (0.9935 vs ≤ 0.9874), so the selection rule again chose epoch 2; the checkpoint and its
FP32/PTQ test logits are bit-identical to the protocol run, and QAT/explanations were not repeated
(`results/patient_split/sensitivity_f3/sensitivity_f3_summary.json`).

## 10. Known limitations (stated in advance)

Single backend (`qnnpack`, ARM CPU) — no x86/`fbgemm` or physical edge device; RSNA is
adult and NIH-derived (domain shift confounds absolute RQ3 values, so RQ3 compares FP32 vs
INT8 *paired*); occlusion maps are coarse (stride 16); normal-class patient IDs `IM-` and
`NORMAL2-IM-` are treated as separate namespaces (unverifiable); QAT on at most two
backbones.
