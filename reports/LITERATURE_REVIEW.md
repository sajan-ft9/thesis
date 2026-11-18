# Literature Review and Positioning

*Method.* Structured narrative review organised by theme: (1) integer quantization of CNNs,
(2) effects of compression beyond accuracy, (3) quantization in medical imaging,
(4) explanation evaluation and stability under quantization, (5) dataset integrity in chest
X-ray AI. For each theme, literature searches identified the foundational and most recent
works, the closest studies were read in full (including the released code of Ozdemir & Li,
2026), and every reference was verified on 2026-11-18 against Crossref (DOI) or the arXiv
API (identifier). It is not a PRISMA systematic review: no fixed search strings or
screening counts are reported.

---

## 1. Integer quantization of CNNs

- **Jacob et al. (2018)** introduced integer-arithmetic-only inference with a matching
  quantization-aware training (QAT) procedure, showing ~4× memory reduction and better
  latency–accuracy trade-offs on ARM CPUs, including for MobileNets.
- **Krishnamoorthi (2018)** found that 8-bit post-training quantization (PTQ) with
  *per-channel* weights and per-layer activations stays within ~2% of float accuracy across
  many CNNs, and recommended per-channel weight quantization.
- **Nagel et al. (2021)** (white paper) summarise current practice: PTQ is usually sufficient
  for 8-bit; QAT is needed for lower bit widths or difficult models.

**Known failure mode — depthwise-separable networks.**
- **Sheng et al. (2018)** reported MobileNetV1 collapsing under standard 8-bit quantization
  (70.5% → 1.8% top-1 on ImageNet) and traced it to BatchNorm and ReLU6 in the separable
  convolution blocks.
- **Nagel et al. (2019)** attributed MobileNet's PTQ difficulty to strongly differing
  per-channel weight ranges in depthwise-separable layers and proposed *cross-layer
  equalization* and *bias correction*, recovering near-float accuracy without data.

*Relevance.* Our MobileNetV3-Small PTQ collapse and EfficientNet-B0's need for per-channel
quantization are consistent with this established literature; the remedies of Nagel et al.
(2019) were not evaluated here.

## 2. What compression does beyond top-line accuracy

- **Hooker et al. (2019)** showed compressed models can match top-line accuracy while
  diverging on a narrow subset of examples, and urged caution before deploying compressed
  networks in sensitive domains (pruning affected models far more than quantization).
- **Xia et al. (2021)** (NeurIPS workshop) studied PTQ of CNNs and the interplay between
  confidence, calibration and robustness to quantization.
- **Guo et al. (2017)** established that modern networks are poorly calibrated and that
  temperature scaling is an effective post-hoc fix.
- **Kotla & Gomez (2026, preprint)** report architecture-dependent INT8 accuracy drops on
  general image classifiers, including a reversal of the FP32 order between two models, and
  propose FP32–INT8 agreement as a label-free check.

## 3. Quantization in medical imaging

- **Ozdemir & Li (2026, CHIL)** — the closest work: eight backbones, three medical datasets
  (including a 4-class COVID-19 radiography set), FP32/FP16/INT8-PTQ/INT8-QAT, ROC-AUC,
  AUPRC, ECE, Brier and latency. INT8-PTQ degraded discrimination and calibration in an
  architecture-dependent way; QAT largely recovered them. Their PTQ uses PyTorch default
  configurations; they do not measure memory, test post-hoc recalibration, or analyse
  explanations (listed as future work). Their paper states that the calibration table
  reports *fake-quantized* checkpoints, with qualitative trends confirmed after conversion.
- **Benmalek et al. (2025)** benchmarked lightweight CNNs for pediatric pneumonia and deployed
  the best on edge hardware (Jetson Nano), reporting accuracy/F1.
- **Saranyaraj et al. (2026)** proposed PneuNet, a lightweight CNN for pneumonia detection on
  the Kermany/Kaggle data.

## 4. Explanations: evaluation and stability under quantization

- **Zeiler & Fergus (2014)** introduced occlusion sensitivity (sliding grey patch).
- **Adebayo et al. (2018)** showed some saliency methods are insensitive to the model and
  data (sanity checks); Grad-CAM and plain gradients pass.
- **Arun et al. (2021)** evaluated eight saliency methods on the **RSNA Pneumonia** and
  SIIM-ACR datasets: all fail at least one trustworthiness criterion (localisation,
  sensitivity to randomisation, repeatability, reproducibility).
- **Saporta et al. (2022)** benchmarked seven saliency methods on chest X-rays: Grad-CAM
  localised best, but all performed significantly worse than human experts.
- **Rabbi et al. (2026, preprint)** found PTQ largely preserves accuracy but changes Grad-CAM
  and LIME explanations, architecture-dependently: ResNet-18 stable, **EfficientNet-B0 the
  most fragile** at INT8 (non-medical binary tasks).

*Relevance.* Near-chance localisation of FP32 occlusion maps on RSNA boxes agrees with Arun
et al. and Saporta et al.; the EfficientNet-fragile / ResNet-stable pattern under INT8
replicates Rabbi et al. in a medical setting.

## 5. Dataset integrity in chest X-ray AI

- **Kermany et al. (2018)** released the pediatric pneumonia dataset used here.
- **Zech et al. (2018)** showed pneumonia CNNs generalise variably across hospitals and can
  detect the source hospital almost perfectly — internal test performance can overstate
  real-world performance.
- **DeGrave et al. (2021)** showed COVID-19 chest X-ray models exploit shortcuts (source
  artefacts) rather than pathology.
- **Tampu et al. (2022)** showed that splitting images (rather than subjects/volumes) across
  train/test inflates accuracy by 5–30% (OCT).

## 6. Models and statistics (methods references)

He et al. (2016) ResNet; Tan & Le (2019) EfficientNet; Howard et al. (2019) MobileNetV3;
DeLong et al. (1988) correlated-AUC test.

---

## 7. What is already known, and where this thesis is positioned

| Claim | Already known? | Source(s) |
|---|---|---|
| INT8-PTQ degrades calibration in medical imaging, architecture-dependently | **Yes** | Ozdemir & Li 2026 |
| Depthwise-separable networks (MobileNet) are fragile under 8-bit PTQ | **Yes** | Sheng 2018; Nagel 2019 |
| Per-channel weight quantization is needed for accuracy | **Yes** | Krishnamoorthi 2018 |
| INT8 can reverse the FP32 order of models | **Yes (general vision)** | Kotla & Gomez 2026 |
| Quantization changes explanations; EfficientNet-B0 most fragile | **Yes (non-medical)** | Rabbi 2026 |
| Saliency maps localise CXR pathology poorly even in FP32 | **Yes** | Arun 2021; Saporta 2022 |
| Image-level splits inflate medical-imaging results | **Yes** | Tampu 2022 |
| Whether FP32-based *decisions* (model choice, operating point, calibration, explanation) **jointly** transfer to the deployed INT8 model in pediatric CXR | **Not found** | — |
| QAT restores predictions **but not explanations** | **Not found** | — |
| Simulated (fake-quant) QAT accuracy diverging from the deployed INT8 model in a medical task | **Not found** (general mismatch acknowledged in QAT surveys) | — |
| Explanation drift under INT8 measured against **radiologist-marked** pathology | **Not found** | — |
| Runtime peak RAM vs file size as a separate deployment criterion in this setting | **Not found** | — |

**Repositioned contribution.** The thesis does not claim to discover that quantization hurts
calibration, that MobileNets are hard to quantize, or that explanations drift — these are
established. Its contribution is a **pre-specified, deployment-faithful evaluation** in
pediatric chest X-ray (patient-grouped cross-validation; only real converted INT8 models
scored) showing that evidence gathered in FP32 does not reliably transfer to the deployed
model, with three findings not located in prior work: (i) QAT recovers EfficientNet-B0's
predictions and calibration but not its explanations; (ii) a QAT model that is healthy in
simulation fails after conversion (MobileNetV3-Small); (iii) explanation drift measured
against expert boxes, together with memory as a criterion distinct from file size.

---

## References

1. Jacob B, Kligys S, Chen B, et al. Quantization and training of neural networks for efficient integer-arithmetic-only inference. *CVPR* 2018:2704–2713. doi:10.1109/CVPR.2018.00286
2. Krishnamoorthi R. Quantizing deep convolutional networks for efficient inference: a whitepaper. arXiv:1806.08342, 2018.
3. Nagel M, Fournarakis M, Amjad RA, Bondarenko Y, van Baalen M, Blankevoort T. A white paper on neural network quantization. arXiv:2106.08295, 2021.
4. Sheng T, Feng C, Zhuo S, Zhang X, Shen L, Aleksic M. A quantization-friendly separable convolution for MobileNets. *EMC² Workshop (ASPLOS)* 2018. arXiv:1803.08607
5. Nagel M, van Baalen M, Blankevoort T, Welling M. Data-free quantization through weight equalization and bias correction. *ICCV* 2019:1325–1334. doi:10.1109/ICCV.2019.00141
6. Hooker S, Courville A, Clark G, Dauphin Y, Frome A. What do compressed deep neural networks forget? arXiv:1911.05248, 2019.
7. Xia G, Ha S, Azevedo T, Maji P. An underexplored dilemma between confidence and calibration in quantized neural networks. *NeurIPS Workshop (ICBINB)* 2021. arXiv:2111.08163
8. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. *ICML* 2017, PMLR 70:1321–1330. arXiv:1706.04599
9. Kotla A, Gomez JT. Detecting unreliable classifications from quantized models. arXiv:2610.18575, 2026 (preprint).
10. Ozdemir OB, Li R. Bridging the reliability gap: INT8 quantization effects on discrimination and calibration in medical imaging. *CHIL* 2026, PMLR 333:952–965.
11. Benmalek E, Rhalem W, Jbabi A, Jilbab A, et al. Edge-based real-time diagnosis of pediatric pneumonia using lightweight CNNs and chest X-rays. *Research on Biomedical Engineering* 2025;41:60. doi:10.1007/s42600-025-00437-z
12. Saranyaraj D, Shrinaath V, Nayak A, Vishal R. PneuNet: a lightweight convolutional neural network with multiscale feature fusion for automated pneumonia detection from chest X-rays. *Frontiers in Medicine* 2026. doi:10.3389/fmed.2025.1713587
13. Zeiler MD, Fergus R. Visualizing and understanding convolutional networks. *ECCV* 2014, LNCS 8689:818–833. arXiv:1311.2901
14. Adebayo J, Gilmer J, Muelly M, Goodfellow I, Hardt M, Kim B. Sanity checks for saliency maps. *NeurIPS* 2018. arXiv:1810.03292
15. Arun N, Gaw N, Singh P, et al. Assessing the trustworthiness of saliency maps for localizing abnormalities in medical imaging. *Radiology: Artificial Intelligence* 2021;3(6):e200267. doi:10.1148/ryai.2021200267
16. Saporta A, Gui X, Agrawal A, et al. Benchmarking saliency methods for chest X-ray interpretation. *Nature Machine Intelligence* 2022;4:867–878. doi:10.1038/s42256-022-00536-x
17. Rabbi KK, Farabe MZAZ, Rahman MS. Same predictions, different reasons: the effect of quantization on model explanations. arXiv:2607.22872, 2026 (preprint).
18. Kermany DS, Goldbaum M, Cai W, et al. Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell* 2018;172(5):1122–1131. doi:10.1016/j.cell.2018.02.010
19. Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. *PLOS Medicine* 2018;15(11):e1002683. doi:10.1371/journal.pmed.1002683
20. DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence* 2021;3:610–619. doi:10.1038/s42256-021-00338-7
21. Tampu IE, Eklund A, Haj-Hosseini N. Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images. *Scientific Data* 2022;9:580. doi:10.1038/s41597-022-01618-6
22. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR* 2016. doi:10.1109/CVPR.2016.90
23. Tan M, Le QV. EfficientNet: rethinking model scaling for convolutional neural networks. *ICML* 2019. arXiv:1905.11946
24. Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3. *ICCV* 2019. doi:10.1109/ICCV.2019.00140
25. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating characteristic curves. *Biometrics* 1988;44(3):837. doi:10.2307/2531595
