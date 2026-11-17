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

## 10. Known limitations (stated in advance)

Single backend (`qnnpack`, ARM CPU) — no x86/`fbgemm` or physical edge device; RSNA is
adult and NIH-derived (domain shift confounds absolute RQ3 values, so RQ3 compares FP32 vs
INT8 *paired*); occlusion maps are coarse (stride 16); normal-class patient IDs `IM-` and
`NORMAL2-IM-` are treated as separate namespaces (unverifiable); QAT on at most two
backbones.
