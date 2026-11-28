"""Generate every number and table used in thesis_v2/ from the committed results.

Writes:
  thesis_v2/numbers.tex   \\newcommand macros for every number quoted in the text
  thesis_v2/tables/*.tex  booktabs tables
No number in the thesis is typed by hand; re-run after any result changes.

Run:  python scripts/make_thesis_tables.py
"""

from __future__ import annotations

import collections
import csv
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_kfold_cv import build_folds  # noqa: E402

from src.config import load_config  # noqa: E402
from src.dataset import deduplicate_samples, patient_id, scan_split, stratified_split  # noqa: E402

R = ROOT / "results/patient_split"
OUT = ROOT / "thesis_v2"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)

MODELS = ["efficientnet_b0", "resnet18", "mobilenetv3_small"]
MNAME = {"efficientnet_b0": "EfficientNet-B0", "resnet18": "ResNet-18", "mobilenetv3_small": "MobileNetV3-Small"}
MKEY = {"efficientnet_b0": "Eff", "resnet18": "Res", "mobilenetv3_small": "Mnv"}
VARIANTS = ["FP32", "PTQ-default", "PTQ-perchannel", "QAT"]
VNAME = {"FP32": "FP32", "PTQ-default": "PTQ (default)", "PTQ-perchannel": "PTQ (per-channel)", "QAT": "QAT"}
VKEY = {"FP32": "Fp", "PTQ-default": "Ptqd", "PTQ-perchannel": "Ptqc", "QAT": "Qat"}

macros: list[tuple[str, str]] = []


def N(name: str, value) -> str:
    assert name.isalpha(), name
    macros.append((name, str(value)))
    return str(value)


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}".replace("-", "$-$")


def sgn(x: float, d: int = 3) -> str:
    return f"{x:+.{d}f}".replace("-", "$-$") if x < 0 else f"{x:+.{d}f}"


def pm(s: dict) -> str:
    return f"{s['mean']:.3f} $\\pm$ {s['sd']:.3f}"


def write(name: str, body: str) -> None:
    # Shrink a table to the text width only if it is wider (narrow tables keep their size).
    body = re.sub(r"(\\begin\{tabular\}\{[^\n]*\}\n)", r"\\begin{adjustbox}{max width=\\linewidth}\n\1", body, count=1)
    body = body.replace("\\end{tabular}\n", "\\end{tabular}\n\\end{adjustbox}\n", 1)
    (TAB / f"{name}.tex").write_text(body)


# --------------------------------------------------------------------------- data facts
def data_facts() -> None:
    cfg = load_config(str(ROOT / "configs/patient_split/efficientnet_b0.yaml"))
    root = ROOT / cfg.data.root
    raw_train = scan_split(root / cfg.data.train_dirname)
    test = scan_split(root / cfg.data.test_dirname)
    dedup, removed = deduplicate_samples(raw_train)
    per_patient = collections.Counter(patient_id(p) for p, _ in dedup)
    a, b = stratified_split(dedup, cfg.data.val_split, cfg.seed)          # image-level (what is avoided)
    pa = {patient_id(p) for p, _ in a}
    leak = sum(patient_id(p) in pa for p, _ in b)
    _, _, folds = build_folds(cfg, 5, cfg.seed)
    tr_sizes = [len(t) for t, _ in folds]
    va_sizes = [len(v) for _, v in folds]
    n_norm_tr = sum(1 for _, y in dedup if y == 0)
    N("TrainRaw", f"{len(raw_train):,}")
    N("TrainDups", len(removed))
    N("TrainPool", f"{len(dedup):,}")
    N("TrainPoolNormal", f"{n_norm_tr:,}")
    N("TrainPoolPneu", f"{len(dedup) - n_norm_tr:,}")
    N("Patients", f"{len(per_patient):,}")
    N("PatientsMulti", f"{sum(v > 1 for v in per_patient.values()):,}")
    N("PatientsMax", max(per_patient.values()))
    N("TestN", len(test))
    N("TestNormal", sum(1 for _, y in test if y == 0))
    N("TestPneu", sum(1 for _, y in test if y == 1))
    N("LeakVal", leak)
    N("LeakValN", f"{len(b):,}")
    N("LeakPct", f"{100 * leak / len(b):.0f}")
    N("FoldTrainMin", f"{min(tr_sizes):,}")
    N("FoldTrainMax", f"{max(tr_sizes):,}")
    N("FoldValMin", f"{min(va_sizes):,}")
    N("FoldValMax", f"{max(va_sizes):,}")
    # Evidence that bacteria/virus person numbers are separate namespaces (raw official splits).
    import re
    ids = collections.defaultdict(set)  # (split, type) -> person numbers
    for split, samples in (("train", raw_train), ("test", test)):
        for p, _ in samples:
            m = re.match(r"person(\d+)_(bacteria|virus)_", Path(p).name)
            if m:
                ids[(split, m.group(2))].add(int(m.group(1)))
    same = sum(len(ids[("train", t)] & ids[("test", t)]) for t in ("bacteria", "virus"))
    cross = (len(ids[("train", "bacteria")] & ids[("test", "virus")])
             + len(ids[("train", "virus")] & ids[("test", "bacteria")]))
    n_person = len(ids[("train", "bacteria")] | ids[("train", "virus")] | ids[("test", "bacteria")] | ids[("test", "virus")])
    N("PersonSameTypeOverlap", same)
    N("PersonCrossTypeOverlap", cross)
    N("PersonNumbers", f"{n_person:,}")
    with (R / "rsna_subset_rq1.csv").open() as fh:
        rs = list(csv.DictReader(fh))
    N("RsnaN", f"{len(rs):,}")
    N("RsnaPneu", f"{sum(r['label'] == '1' for r in rs):,}")
    with (R / "rsna_subset_rq3.csv").open() as fh:
        N("RqThreeN", len(list(csv.DictReader(fh))))
    write("tab_data", rf"""\begin{{table}}[htbp]
\centering
\caption{{Data used in this study.}}
\label{{tab:data}}
\small
\begin{{tabular}}{{@{{}}llrr@{{}}}}
\toprule
Role & Source & Images & Normal / Pneumonia \\
\midrule
Training pool (5-fold, patient-grouped) & Kermany 2018, original release & {len(dedup):,} & {n_norm_tr:,} / {len(dedup) - n_norm_tr:,} \\
Official test set & Kermany 2018, original release & {len(test)} & {sum(1 for _, y in test if y == 0)} / {sum(1 for _, y in test if y == 1)} \\
External test & RSNA Pneumonia Detection (adult) & {len(rs):,} & {len(rs) - sum(r['label'] == '1' for r in rs):,} / {sum(r['label'] == '1' for r in rs):,} \\
Explanation ground truth & RSNA Lung-Opacity boxes & 300 & -- / 300 \\
\bottomrule
\end{{tabular}}
\end{{table}}
""")


# --------------------------------------------------------------------------- RQ1 / RQ4
def rq_tables(an: dict) -> None:
    m_ = an["models"]
    # macros for every model x variant summary
    for m in MODELS:
        for v in VARIANTS:
            s = m_[m]["variants"].get(v)
            if not s:
                continue
            k = MKEY[m] + VKEY[v]
            t, r = s["test"], s["rsna"]
            N(k + "Auc", f3(t["auc"]["mean"]))
            N(k + "AucSd", f3(t["auc"]["sd"]))
            N(k + "Ece", f3(t["ece"]["mean"]))
            N(k + "Spec", f3(t["deployed_specificity"]["mean"]))
            N(k + "SpecSd", f3(t["deployed_specificity"]["sd"]))
            N(k + "Sens", f3(t["deployed_sensitivity"]["mean"]))
            N(k + "RsnaAuc", f3(r["auc"]["mean"]))
            N(k + "RsnaEce", f3(r["ece"]["mean"]))
            N(k + "RsnaSpec", f3(r["deployed_specificity"]["mean"]))
            if v != "FP32":
                d = s["delta_vs_fp32_test"]
                N(k + "dAuc", sgn(d["auc"]["mean"]))
                N(k + "dEce", sgn(d["ece"]["mean"]))
                N(k + "dSpec", sgn(d["spec"]["mean"]))
                dr = s["delta_vs_fp32_rsna"]
                N(k + "RsnadSpec", sgn(dr["spec"]["mean"]))
                q = s["rq4a_test"]
                N(k + "TsEce", f3(q["ece_temperature_scaled"]["mean"]))
                N(k + "ResSpec", f3(q["reselected_specificity"]["mean"]))
                N(k + "ResSens", f3(q["reselected_sensitivity"]["mean"]))
                pvals = d["delong_p_per_fold"]
                N(k + "DelongSig", sum(p < 0.05 for p in pvals))
                N(k + "EceWorseFolds", d["folds_ece_worse"])
        fold_specs = {v: [f["variants"][v]["test"]["deployed"]["specificity"] for f in an["per_fold"][m]]
                      for v in m_[m]["variants"]}
        for v, vals in fold_specs.items():
            N(MKEY[m] + VKEY[v] + "SpecMin", f3(min(vals)))
            N(MKEY[m] + VKEY[v] + "SpecMax", f3(max(vals)))
    sens_f4 = an["per_fold"]["resnet18"][4]["variants"]["PTQ-default"]["test"]["deployed"]["sensitivity"]
    N("ResPtqdFoldFourSens", f3(sens_f4))
    thr = [f["deployed_threshold_fp32"] for m in MODELS for f in an["per_fold"][m]]
    N("ThrMin", f2(min(thr)))
    N("ThrMax", f2(max(thr)))
    vauc = [f["variants"]["FP32"]["val"]["auc"] for m in MODELS for f in an["per_fold"][m]]
    N("ValAucMin", f3(min(vauc)))
    N("ValAucMax", f3(max(vauc)))

    rows = []
    for m in MODELS:
        first = True
        for v in VARIANTS:
            s = m_[m]["variants"].get(v)
            if not s:
                continue
            t = s["test"]
            rows.append(f"{MNAME[m] if first else ''} & {VNAME[v]} & {pm(t['auc'])} & {pm(t['ece'])} & "
                        f"{pm(t['deployed_specificity'])} & {pm(t['deployed_sensitivity'])} \\\\")
            first = False
        rows.append("\\addlinespace")
    write("tab_rq1_absolute", r"""\begin{table}[htbp]
\centering
\caption{Discrimination and calibration on the official test set ($n=624$), mean $\pm$ SD over the five folds. Specificity and sensitivity are at the deployed operating point (threshold chosen on FP32 validation for sensitivity $\geq 0.95$, carried over unchanged to every INT8 variant).}
\label{tab:rq1abs}
\small
\begin{tabular}{@{}llcccc@{}}
\toprule
Model & Variant & ROC-AUC & ECE & Specificity & Sensitivity \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

    rows = []
    for m in MODELS:
        first = True
        for v in VARIANTS[1:]:
            s = m_[m]["variants"].get(v)
            if not s:
                continue
            d = s["delta_vs_fp32_test"]
            verdict = "collapsed" if s["collapsed"] else ("yes" if s["reliability_equivalent"] else "no")
            rows.append(f"{MNAME[m] if first else ''} & {VNAME[v]} & {sgn(d['auc']['mean'])} & {sgn(d['ece']['mean'])} & "
                        f"{sgn(d['spec']['mean'])} & {d['folds_spec_drop']}/5 & {verdict} \\\\")
            first = False
        rows.append("\\addlinespace")
    write("tab_rq1_delta", r"""\begin{table}[htbp]
\centering
\caption{Change from FP32 on the official test set (INT8 minus FP32, mean over folds), and whether the mean change lies within the pre-specified margins ($\Delta$AUC $\geq -0.01$, $\Delta$ECE $\leq +0.02$, $\Delta$specificity $\geq -0.05$). ``Collapsed'': mean test AUC $<0.90$. The verdict uses fold means and is not a formal equivalence test.}
\label{tab:rq1delta}
\small
\begin{tabular}{@{}llccccc@{}}
\toprule
Model & Variant & $\Delta$AUC & $\Delta$ECE & $\Delta$Spec. & Folds with & Within \\
 & & & & & spec.\ drop & margins \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

    rows = []
    for m in MODELS:
        first = True
        for v in VARIANTS:
            s = m_[m]["variants"].get(v)
            if not s:
                continue
            r = s["rsna"]
            rows.append(f"{MNAME[m] if first else ''} & {VNAME[v]} & {pm(r['auc'])} & {pm(r['ece'])} & "
                        f"{pm(r['deployed_specificity'])} & {pm(r['deployed_sensitivity'])} \\\\")
            first = False
        rows.append("\\addlinespace")
    write("tab_rsna", r"""\begin{table}[htbp]
\centering
\caption{External test on the fixed RSNA subset ($n=2{,}000$; 1{,}000 normal, 1{,}000 lung opacity), mean $\pm$ SD over folds, at the operating point carried over from FP32 validation (no tuning on RSNA).}
\label{tab:rsna}
\small
\begin{tabular}{@{}llcccc@{}}
\toprule
Model & Variant & ROC-AUC & ECE & Specificity & Sensitivity \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

    rows = []
    for m in MODELS:
        first = True
        for v in VARIANTS[1:]:
            s = m_[m]["variants"].get(v)
            if not s:
                continue
            t, q = s["test"], s["rq4a_test"]
            rows.append(f"{MNAME[m] if first else ''} & {VNAME[v]} & {f3(t['ece']['mean'])} & {f3(q['ece_temperature_scaled']['mean'])} & "
                        f"{f3(t['deployed_specificity']['mean'])} & {f3(q['reselected_specificity']['mean'])} & "
                        f"{f3(q['reselected_sensitivity']['mean'])} \\\\")
            first = False
        rows.append("\\addlinespace")
    write("tab_rq4a", r"""\begin{table}[htbp]
\centering
\caption{Post-hoc recalibration of the INT8 models without retraining (fitted on each fold's validation outputs of the quantized model, applied unchanged to the test set). ``Carried'': FP32 threshold; ``re-selected'': threshold chosen on the quantized model's validation outputs. Mean over folds.}
\label{tab:rq4a}
\small
\begin{tabular}{@{}llccccc@{}}
\toprule
 & & \multicolumn{2}{c}{ECE} & \multicolumn{2}{c}{Specificity} & Sensitivity \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-7}
Model & Variant & quantized & $T$-scaled & carried & re-selected & re-selected \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

    rk = an["ranking"]
    rows = []
    for which, label in (("FP32", "FP32"), ("INT8", "INT8 (variant chosen on validation)")):
        for r in rk[which]:
            if r.get("variant") is None:
                rows.append(f"{label} & -- & {MNAME[r['model']]} & \\multicolumn{{3}}{{c}}{{no usable INT8 variant}} \\\\")
            else:
                rows.append(f"{label} & {r.get('rank', '--')} & {MNAME[r['model']]} ({VNAME[r['variant']]}) & "
                            f"{f3(r['specificity'])} & {f3(r['ece'])} & {f3(r['auc'])} \\\\")
            label = ""
        rows.append("\\addlinespace")
    write("tab_rq2_ranking", r"""\begin{table}[htbp]
\centering
\caption{Deployment ranking by the pre-specified rule (eligibility: AUC $\geq 0.90$, size $<50$~MB, peak RAM $<2$~GB; rank by mean deployed specificity, ties $<0.01$ broken by lower ECE). Values are fold means on the official test set.}
\label{tab:rq2}
\small
\begin{tabular}{@{}llp{5.2cm}ccc@{}}
\toprule
Precision & Rank & Model (variant) & Specificity & ECE & AUC \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# --------------------------------------------------------------------------- efficiency
def efficiency() -> None:
    eff = json.loads((R / "efficiency/efficiency.json").read_text())
    b1 = json.loads((R / "efficiency/memory_batch1.json").read_text())
    N("BOneLoadStart", f2(b1["load1_start"]))
    N("BOneLoadEnd", f2(b1["load1_end"]))
    rows = []
    for m in MODELS:
        first = True
        for v in VARIANTS:
            if v not in eff[m]:
                continue
            e, b = eff[m][v], b1["models"][m][v]
            k = MKEY[m] + VKEY[v]
            N(k + "Size", f2(e["size_mb"]))
            N(k + "RamBatch", f"{e['peak_ram_mb']:.0f}")
            N(k + "RamOne", f"{b['total_mb']:.1f}")
            N(k + "Lat", f"{e['latency_mean_ms']:.1f}")
            rows.append(f"{MNAME[m] if first else ''} & {VNAME[v]} & {e['size_mb']:.2f} & {b['total_mb']:.1f} & "
                        f"{e['peak_ram_mb']:.0f} & {e['latency_mean_ms']:.1f} & {e['latency_p95_ms']:.1f} \\\\")
            first = False
        rows.append("\\addlinespace")
    write("tab_efficiency", r"""\begin{table}[htbp]
\centering
\caption{Efficiency of the fold-0 deployable TorchScript artefacts on an Apple-silicon CPU (\texttt{qnnpack}), median of five isolated runs on an idle machine. Peak memory is the increase in the kernel's resident-set high-water mark: single image = model loading plus batch-1 inference over 100 test images; batch 32 = one pass over the test set after loading.}
\label{tab:efficiency}
\small
\begin{tabular}{@{}llccccc@{}}
\toprule
 & & File & \multicolumn{2}{c}{Peak memory increase (MB)} & \multicolumn{2}{c}{Latency, batch 1 (ms)} \\
\cmidrule(lr){4-5}\cmidrule(l){6-7}
Model & Variant & size (MB) & single image & batch 32 & mean & p95 \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# --------------------------------------------------------------------------- RQ3
def rq3() -> None:
    from run_occlusion import bootstrap_median_ci
    from scipy.stats import spearmanr

    rs = json.loads((R / "rq3/rq3_summary.json").read_text())["models"]
    ke = json.loads((R / "explanation_stability/explanation_stability_kermany.json").read_text())["models"]
    rows = []
    for m in ("efficientnet_b0", "resnet18", "mobilenetv3_small"):
        first = True
        for v in VARIANTS:
            s = rs[m]["variants"].get(v)
            if not s:
                if v in rs[m].get("excluded_variants", {}):
                    rows.append(f"{MNAME[m] if first else ''} & {VNAME[v]} & \\multicolumn{{5}}{{c}}{{excluded (collapsed)}} \\\\")
                    first = False
                continue
            k = MKEY[m] + VKEY[v]
            N(k + "BoxE", f3(s["box_energy_median"]))
            N(k + "Hit", f"{100 * s['pointing_hit_rate']:.0f}")
            if v == "FP32":
                rows.append(f"{MNAME[m] if first else ''} & {VNAME[v]} & {f3(s['box_energy_median'])} & -- & "
                            f"{100 * s['pointing_hit_rate']:.0f}\\% & -- & -- \\\\")
            else:
                d = np.load(R / f"rq3/{m}_grids.npz")
                g, gf = d[f"{v}__grid"], d["FP32__grid"]
                rhos = np.array([spearmanr(a.ravel(), b.ravel()).statistic for a, b in zip(g, gf)
                                 if np.ptp(a) > 0 and np.ptp(b) > 0])
                rci = bootstrap_median_ci(rhos)
                kk = ke[m]["variants"][v]
                ci = s["box_energy_median_diff_ci95"]
                N(k + "dBoxE", sgn(s["box_energy_median_diff_vs_fp32"]))
                N(k + "RhoRsna", f2(float(np.median(rhos))))
                N(k + "RhoKer", f2(kk["spearman_median"]))
                N(k + "RhoKerLo", f2(kk["spearman_ci95"][0]))
                N(k + "RhoKerHi", f2(kk["spearman_ci95"][1]))
                rows.append(f"{MNAME[m] if first else ''} & {VNAME[v]} & {f3(s['box_energy_median'])} & "
                            f"{sgn(s['box_energy_median_diff_vs_fp32'])} [{sgn(ci[0])}, {sgn(ci[1])}] & "
                            f"{100 * s['pointing_hit_rate']:.0f}\\% & "
                            f"{np.median(rhos):.2f} [{rci[0]:.2f}, {rci[1]:.2f}] & "
                            f"{kk['spearman_median']:.2f} [{kk['spearman_ci95'][0]:.2f}, {kk['spearman_ci95'][1]:.2f}] \\\\")
            first = False
        rows.append("\\addlinespace")
    N("ChanceBox", f3(rs["efficientnet_b0"]["variants"]["FP32"]["chance_box_area_median"]))
    ps = [v["wilcoxon_p"] for m in rs.values() for v in m["variants"].values() if "wilcoxon_p" in v]
    N("RqThreeMaxP", "< 0.001" if max(ps) < 0.001 else f"= {max(ps):.3f}")
    write("tab_rq3", r"""\begin{table}[htbp]
\centering
\caption{Explanations under INT8 (fold 0, occlusion maps). Box energy: median share of positive attribution inside the radiologist boxes (RSNA, $n=300$; chance $=$ median box-area fraction, """ + f3(rs["efficientnet_b0"]["variants"]["FP32"]["chance_box_area_median"]) + r"""). $\Delta$: median paired difference to FP32 with 95\% bootstrap CI. Agreement: median Spearman $\rho$ between the INT8 and FP32 occlusion grids of the same model, with 95\% bootstrap CI, on RSNA and in-domain on Kermany test images ($n=300$).}
\label{tab:rq3}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llccccc@{}}
\toprule
 & & \multicolumn{3}{c}{Localisation (RSNA)} & \multicolumn{2}{c}{Agreement with FP32 map} \\
\cmidrule(lr){3-5}\cmidrule(l){6-7}
Model & Variant & Box energy & $\Delta$ vs FP32 & Pointing hit & RSNA & Kermany \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# --------------------------------------------------------------------------- MobileNetV3 diagnostic
def diagnostics() -> None:
    d = json.loads((R / "diagnostics/mnv3_diagnostic.json").read_text())
    hs = json.loads((R / "diagnostics/hardswish_kernel.json").read_text())
    ly = json.loads((R / "diagnostics/mnv3_layers.json").read_text())
    st = json.loads((R / "diagnostics/block0_step.json").read_text())
    eq = json.loads((R / "diagnostics/eager_qat_conversion_check.json").read_text())
    N("DiagFpAuc", f3(d["FP32"]["test"]["auc"]))
    N("DiagFakeAuc", f3(d["D1"]["fake_quant_eval"]["test"]["auc"]))
    N("DiagFakeSpec", f3(d["D1"]["fake_quant_eval"]["test"]["specificity"]))
    N("DiagConvAuc", f3(d["D1"]["converted_int8"]["test"]["auc"]))
    N("DiagConvSpec", f3(d["D1"]["converted_int8"]["test"]["specificity"]))
    N("DiagMainQatAuc", f3(d["D1"]["reported_qat_test_from_main_run"]["auc"]))
    N("DiagPtqAuc", f3(d["D2"]["none (PTQ-perchannel)"]["test"]["auc"]))
    N("DiagSeAuc", f3(d["D2"]["SqueezeExcitation blocks in FP32"]["test"]["auc"]))
    N("DiagBlockZeroAuc", f3(d["D3"]["blocks 0..0 INT8"]["test"]["auc"]))
    N("HswishMaxLsb", f"{hs['model_first_hardswish']['max_lsb']:.0f}")
    N("BlockZeroSqnr", f"{ly['block0_conv_bn']['sqnr_db']:.1f}")
    N("OutputSqnr", f"{ly['network_logit']['sqnr_db']:.1f}")
    N("BlockZeroMax", f"{ly['block0_conv_bn']['fp32_range'][1]:.0f}")
    N("BlockZeroPOne", f2(ly["block0_conv_bn"]["fp32_p01_p99"][0]))
    N("BlockZeroPNineNine", f2(ly["block0_conv_bn"]["fp32_p01_p99"][1]))
    N("MnvStep", f2(st["mobilenetv3_small"]["block0_int8_step"]))
    N("EffStep", f2(st["efficientnet_b0"]["block0_int8_step"]))
    N("MnvStepRel", f"{100 * st['mobilenetv3_small']['step_relative_to_p01_p99_span']:.1f}")
    N("EffStepRel", f"{100 * st['efficientnet_b0']['step_relative_to_p01_p99_span']:.1f}")
    N("MnvOutPOne", f2(st["mobilenetv3_small"]["fp32_block0_p01_p99"][0]))
    N("MnvOutPNineNine", f2(st["mobilenetv3_small"]["fp32_block0_p01_p99"][1]))
    eff = json.loads((R / "efficiency/efficiency.json").read_text())
    for m in ("efficientnet_b0", "resnet18", "mobilenetv3_small"):
        best = {"efficientnet_b0": "QAT", "resnet18": "PTQ-perchannel", "mobilenetv3_small": "PTQ-perchannel"}[m]
        N(MKEY[m] + "SizeRatio", f"{eff[m]['FP32']['size_mb'] / eff[m][best]['size_mb']:.1f}")
    N("EagerFailed", sum("failed_at" in r for r in eq["results"].values()))
    N("EagerTotal", len(eq["results"]))


def qat_timing() -> None:
    secs = []
    for k in range(1, 5):  # fold 0 is excluded: its wall time includes a machine sleep
        info = json.loads((R / f"ptq/efficientnet_b0_kfold{k}.json").read_text())
        secs += [e["seconds"] for e in info["qat"]["epoch_log"]]
    N("QatEpochMin", f"{statistics.median(secs) / 60:.0f}")
    mn = []
    for k in range(5):
        info = json.loads((R / f"ptq/mobilenetv3_small_kfold{k}.json").read_text())
        mn += [e["seconds"] for e in info["qat"]["epoch_log"]]
    N("QatEpochMinMnv", f"{statistics.median(mn) / 60:.0f}")


def uncertainty() -> None:
    """Amendment E: pooled test-set bootstrap CIs and TOST equivalence."""
    u = json.loads((R / "analysis/uncertainty.json").read_text())
    rows = []
    for key, rec in u["variants"].items():
        m, v = key.split("/")
        k = MKEY[m] + VKEY[v]
        N(k + "Equiv", "yes" if rec["equivalent_tost"] else "no")
        for metric, mk in (("auc", "Auc"), ("ece", "Ece"), ("spec", "Spec")):
            lo, hi = rec[metric]["ci90"]
            N(k + "d" + mk + "Lo", sgn(lo))
            N(k + "d" + mk + "Hi", sgn(hi))
        rows.append(f"{MNAME[m]} & {VNAME[v]} & [{sgn(rec['auc']['ci90'][0])}, {sgn(rec['auc']['ci90'][1])}] & "
                    f"[{sgn(rec['ece']['ci90'][0])}, {sgn(rec['ece']['ci90'][1])}] & "
                    f"[{sgn(rec['spec']['ci90'][0])}, {sgn(rec['spec']['ci90'][1])}] & "
                    f"{'yes' if rec['equivalent_tost'] else 'no'} \\\\")
    d = u["rq2_spec_diff_resnet_ptqc_minus_effnet_qat"]["ci95"]
    N("RqTwoDiffLo", sgn(d[0]))
    N("RqTwoDiffHi", sgn(d[1]))
    write("tab_equivalence", r"""\begin{table}[htbp]
\centering
\caption{Test-set uncertainty of the INT8$-$FP32 differences (90\% bootstrap CIs over the 624 test images, same resample for all folds, differences averaged over folds) and equivalence by two one-sided tests ($\alpha=0.05$): equivalent if every 90\% CI lies inside the margins $\Delta$AUC $\geq -0.01$, $\Delta$ECE $\leq +0.02$, $\Delta$specificity $\geq -0.05$. Exploratory (Appendix~B).}
\label{tab:equiv}
\small
\begin{tabular}{@{}llcccc@{}}
\toprule
Model & Variant & $\Delta$AUC & $\Delta$ECE & $\Delta$Specificity & Equivalent \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def main() -> None:
    an = json.loads((R / "analysis/ptq_analysis.json").read_text())
    data_facts()
    rq_tables(an)
    efficiency()
    rq3()
    diagnostics()
    qat_timing()
    uncertainty()
    seen = set()
    lines = ["% Generated by scripts/make_thesis_tables.py -- do not edit by hand."]
    for name, val in macros:
        assert name not in seen, f"duplicate macro {name}"
        seen.add(name)
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    paper = ROOT / "paper"
    if paper.is_dir():  # the short paper quotes exactly the same numbers
        (paper / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(macros)} numbers, {len(list(TAB.glob('*.tex')))} tables")


if __name__ == "__main__":
    main()
