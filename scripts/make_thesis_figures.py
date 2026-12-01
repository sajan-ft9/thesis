"""Thesis figures (patient-split study). Reads only committed result files; writes
PDF + PNG + the plotted data as CSV to results/patient_split/figures_thesis/.

Colour encodes the precision variant in every figure (validated categorical slots 1-4,
light mode): FP32 blue, PTQ-default orange, PTQ-perchannel aqua, QAT yellow. Variants and
models are always named on the axes, so identity never depends on colour alone.

Run:  python scripts/make_thesis_figures.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_occlusion import PATCH, POSITIONS, SIZE, load_boxes  # noqa: E402

R = ROOT / "results/patient_split"
OUT = R / "figures_thesis"
OUT.mkdir(parents=True, exist_ok=True)

VARIANTS = ["FP32", "PTQ-default", "PTQ-perchannel", "QAT"]
VLABEL = {"FP32": "FP32", "PTQ-default": "PTQ\ndefault", "PTQ-perchannel": "PTQ\nper-channel", "QAT": "QAT"}
VCOLOR = {"FP32": "#2a78d6", "PTQ-default": "#eb6834", "PTQ-perchannel": "#1baf7a", "QAT": "#eda100"}
MODELS = ["efficientnet_b0", "resnet18", "mobilenetv3_small"]
MLABEL = {"efficientnet_b0": "EfficientNet-B0", "resnet18": "ResNet-18", "mobilenetv3_small": "MobileNetV3-Small"}
TICK = {"FP32": "FP32", "PTQ-default": "PTQ\ndefault", "PTQ-perchannel": "PTQ\nper-ch.", "QAT": "QAT"}
INK, INK2, GRID, RULE = "#0b0b0b", "#52514e", "#e8e7e3", "#bdbcb6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": RULE, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 300, "legend.frameon": False,
})


def save(fig, name: str, rows: list[dict]) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    if rows:
        with (OUT / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("wrote", name)


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


# ---------------------------------------------------------------- Fig 1: RQ1 per-fold metrics
def fig_rq1(analysis: dict) -> None:
    metrics = [("auc", "ROC-AUC", (0.2, 1.0)), ("ece", "ECE (lower is better)", (0, 0.4)),
               ("spec", "Specificity at\ndeployed threshold", (0, 1.0))]
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.4), sharey="row")
    rows = []
    rng = np.random.default_rng(0)
    for c, m in enumerate(MODELS):
        folds = analysis["per_fold"][m]
        for r, (key, label, lim) in enumerate(metrics):
            ax = axes[r, c]
            fp_mean = None
            for xi, v in enumerate(VARIANTS):
                if v not in folds[0]["variants"]:
                    ax.text(xi, lim[0] + 0.03 * (lim[1] - lim[0]), "not run", ha="center", va="bottom",
                            color=INK2, fontsize=7)
                    continue
                vals = []
                for f in folds:
                    t = f["variants"][v]["test"]
                    vals.append(t["auc"] if key == "auc" else t["ece"] if key == "ece"
                                else t["deployed"]["specificity"])
                vals = np.array(vals)
                if v == "FP32":
                    fp_mean = vals.mean()
                ax.scatter(xi + rng.uniform(-0.12, 0.12, len(vals)), vals, s=16, color=VCOLOR[v],
                           edgecolor="white", linewidth=0.8, zorder=3)
                ax.plot([xi - 0.25, xi + 0.25], [vals.mean()] * 2, color=INK, linewidth=1.6, zorder=4,
                        solid_capstyle="round")
                for k, val in enumerate(vals):
                    rows.append({"model": m, "variant": v, "metric": key, "fold": k, "value": round(float(val), 4)})
            if fp_mean is not None:
                ax.axhline(fp_mean, color=RULE, linewidth=0.8, zorder=1)
            ax.set_ylim(*lim)
            ax.set_xlim(-0.6, len(VARIANTS) - 0.4)
            ax.set_xticks(range(len(VARIANTS)))
            ax.set_xticklabels([TICK[v] for v in VARIANTS] if r == 2 else [], fontsize=7)
            ax.grid(axis="x", visible=False)
            if c == 0:
                ax.set_ylabel(label)
            if r == 0:
                ax.set_title(MLABEL[m])
    fig.text(0.5, -0.01, "Dots: the five cross-validation folds (official test set, n = 624). Black bar: mean. "
             "Grey line: FP32 mean.", ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig1_rq1_quantization_effects", rows)


# ---------------------------------------------------------------- Fig 2: reliability diagrams
def fig_reliability() -> None:
    show = {"efficientnet_b0": ["FP32", "PTQ-perchannel", "QAT"],
            "resnet18": ["FP32", "PTQ-default", "PTQ-perchannel"],
            "mobilenetv3_small": ["FP32", "PTQ-perchannel", "QAT"]}
    edges = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    rows = []
    for ax, m in zip(axes, MODELS):
        ax.plot([0, 1], [0, 1], color=RULE, linewidth=0.8, zorder=1)
        for v in show[m]:
            y, p = [], []
            for k in range(5):
                d = np.load(R / f"ptq/{m}_kfold{k}.npz")
                y.append(d["labels__test"])
                p.append(sig(d[f"{v}__test"]))
            y, p = np.concatenate(y), np.concatenate(p)
            xs, ys = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
                if mask.sum() >= 20:
                    xs.append(p[mask].mean())
                    ys.append(y[mask].mean())
                    rows.append({"model": m, "variant": v, "bin_lo": round(lo, 1), "n": int(mask.sum()),
                                 "mean_pred": round(float(p[mask].mean()), 4), "observed": round(float(y[mask].mean()), 4)})
            single = len(xs) == 1
            ax.plot(xs, ys, color=VCOLOR[v], linewidth=2, marker="o", markersize=9 if single and v != "QAT" else 4,
                    markerfacecolor="white" if single and v != "QAT" else VCOLOR[v],
                    markeredgecolor=VCOLOR[v] if single and v != "QAT" else "white",
                    markeredgewidth=1.6 if single and v != "QAT" else 0.8,
                    label=VLABEL[v].replace("\n", " "), zorder=2 if single and v != "QAT" else 3)
        ax.set_title(MLABEL[m])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted P(pneumonia)")
        ax.legend(loc="upper left", fontsize=7, handlelength=1.4)
    axes[0].set_ylabel("Observed frequency")
    fig.text(0.5, -0.10, "Test predictions of all five folds pooled (5 × 624); bins with ≥ 20 predictions. "
             "Grey diagonal: perfect calibration.\nMobileNetV3-Small INT8: almost all predictions fall in the top bin (> 0.9); the PTQ per-channel point (ring) coincides with QAT's.", ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig2_reliability", rows)


# ---------------------------------------------------------------- Fig 3: efficiency
def fig_efficiency() -> None:
    eff = json.loads((R / "efficiency/efficiency.json").read_text())
    b1 = json.loads((R / "efficiency/memory_batch1.json").read_text())["models"]
    configs = [("efficientnet_b0", "FP32"), ("efficientnet_b0", "QAT"), ("resnet18", "FP32"),
               ("resnet18", "PTQ-perchannel"), ("mobilenetv3_small", "FP32")]
    labels = [f"{MLABEL[m]}\n{VLABEL[v].replace(chr(10), ' ')}" for m, v in configs]
    panels = [("File size (MB)", lambda m, v: eff[m][v]["size_mb"]),
              ("Peak memory increase,\nsingle image (MB)", lambda m, v: b1[m][v]["total_mb"]),
              ("Latency, single image (ms)", lambda m, v: eff[m][v]["latency_mean_ms"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    rows = []
    ypos = np.arange(len(configs))[::-1]
    for ax, (title, get) in zip(axes, panels):
        vals = [get(m, v) for m, v in configs]
        ax.barh(ypos, vals, height=0.55, color=[VCOLOR[v] for _, v in configs], zorder=3)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.12)
        for (m, v), val in zip(configs, vals):
            rows.append({"model": m, "variant": v, "measure": title.replace("\n", " "), "value": val})
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    fig.text(0.5, -0.05, "Fold-0 deployable TorchScript artefacts, Apple-silicon CPU (qnnpack), median of 5 "
             "isolated runs on an idle machine. MobileNetV3-Small has no usable INT8 variant.",
             ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig3_efficiency", rows)


# ---------------------------------------------------------------- Fig 4: explanation agreement
def rsna_agreement(model: str, variant: str, fold: int = 0):
    d = np.load(R / (f"rq3/{model}_grids.npz" if fold == 0 else f"rq3/fold{fold}/{model}_grids.npz"))
    if f"{variant}__grid" not in d:
        return None
    g, gf = d[f"{variant}__grid"], d["FP32__grid"]
    rhos = np.array([spearmanr(a.ravel(), b.ravel()).statistic for a, b in zip(g, gf)
                     if np.ptp(a) > 0 and np.ptp(b) > 0])
    return float(np.median(rhos))


def kermany_agreement(model: str, variant: str, fold: int = 0):
    name = "explanation_stability_kermany.json" if fold == 0 else f"explanation_stability_kermany_fold{fold}.json"
    v = json.loads((R / "explanation_stability" / name).read_text())["models"][model]["variants"].get(variant)
    return v["spearman_median"] if v else None


def fig_agreement() -> None:
    """Amendment F: one dot per fold (median over 300 images); bar = median over folds."""
    configs = [("efficientnet_b0", "PTQ-perchannel"), ("efficientnet_b0", "QAT"),
               ("resnet18", "PTQ-default"), ("resnet18", "PTQ-perchannel")]
    labels = [f"{MLABEL[m]}  {VLABEL[v].replace(chr(10), ' ')}" for m, v in configs]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    rows = []
    ypos = np.arange(len(configs))[::-1]
    for ax, (title, getter) in zip(axes, [("In-domain: Kermany test (n = 300)", kermany_agreement),
                                          ("External: RSNA adult (n = 300)", rsna_agreement)]):
        for y, (m, v) in zip(ypos, configs):
            vals = [(k, getter(m, v, k)) for k in range(5)]
            vals = [(k, x) for k, x in vals if x is not None]
            xs = [x for _, x in vals]
            med = float(np.median(xs))
            ax.plot([min(xs), max(xs)], [y, y], color=VCOLOR[v], linewidth=1, alpha=0.6, zorder=1)
            ax.scatter(xs, [y] * len(xs), s=14, color=VCOLOR[v], alpha=0.75, edgecolor="none", zorder=2)
            ax.plot([med, med], [y - 0.28, y + 0.28], color=VCOLOR[v], linewidth=2.4, zorder=3)
            for k, x in vals:
                rows.append({"set": title.split(":")[0], "model": m, "variant": v, "fold": k,
                             "median_spearman": round(x, 4)})
        ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    fig.supxlabel("Agreement of INT8 occlusion map with the same model's FP32 map (median Spearman ρ)",
                  fontsize=8.5, y=0.02)
    fig.text(0.5, -0.08, "Occlusion maps; dot = one fold (median over images), bar = median over folds. "
             "Folds where a variant's test AUC < 0.90 are excluded.", ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig4_explanation_agreement", rows)


# ---------------------------------------------------------------- Fig 5: example maps
def grid_to_map(grid: np.ndarray) -> np.ndarray:
    acc, cnt = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    for d, (r, c) in zip(grid.ravel(), POSITIONS):
        acc[r:r + PATCH, c:c + PATCH] += d
        cnt[r:r + PATCH, c:c + PATCH] += 1
    return acc / np.maximum(cnt, 1)


def fig_examples() -> None:
    eff = np.load(R / "rq3/efficientnet_b0_grids.npz")
    res = np.load(R / "rq3/resnet18_grids.npz")
    assert list(eff["patient_ids"]) == list(res["patient_ids"])
    pids = list(eff["patient_ids"])
    rho = np.array([spearmanr(a.ravel(), b.ravel()).statistic if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan
                    for a, b in zip(eff["PTQ-perchannel__grid"], eff["FP32__grid"])])
    med = np.nanmedian(rho)
    pick = list(np.argsort(np.abs(np.nan_to_num(rho, nan=9) - med))[:3])  # rule: closest to the median
    boxes = load_boxes()
    cols = [("X-ray + radiologist boxes", None, None),
            ("EfficientNet-B0\nFP32", eff, "FP32"), ("EfficientNet-B0\nPTQ per-channel", eff, "PTQ-perchannel"),
            ("EfficientNet-B0\nQAT", eff, "QAT"), ("ResNet-18\nFP32", res, "FP32"),
            ("ResNet-18\nPTQ per-channel", res, "PTQ-perchannel")]
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#9ec5f4", "#2a78d6", "#104281"])
    fig, axes = plt.subplots(len(pick), len(cols), figsize=(7.2, 1.35 * len(pick) + 0.4))
    rows = []
    for r, i in enumerate(pick):
        pid = pids[i]
        img = np.asarray(Image.open(ROOT / f"data/processed/rsna_external/PNEUMONIA/{pid}.png").convert("L"))
        rows.append({"patientId": pid, "effnet_ptq_vs_fp32_spearman": round(float(rho[i]), 4),
                     "median_spearman": round(float(med), 4)})
        for c, (title, src, v) in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            if src is not None:
                amap = np.clip(grid_to_map(src[f"{v}__grid"][i]), 0, None)
                if amap.max() > 0:
                    amap = amap / amap.max()
                ax.imshow(amap, cmap=cmap, alpha=0.6, vmin=0, vmax=1)
            for x, y, w, h in boxes[pid]:
                ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#e34948", linewidth=1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=7.5)
    fig.text(0.5, -0.02, "RSNA Lung-Opacity cases closest to the median EfficientNet-B0 FP32–INT8 agreement "
             "(selection rule fixed in advance). Blue: positive occlusion attribution, normalised per map; "
             "red: radiologist boxes.", ha="center", color=INK2, fontsize=7)
    fig.tight_layout()
    save(fig, "fig5_explanation_examples", rows)


# ---------------------------------------------------------------- Fig 6: MobileNetV3 diagnostic
def fig_mnv3() -> None:
    d = json.loads((R / "diagnostics/mnv3_diagnostic.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.4]})
    bars = [("FP32", d["FP32"]["test"]["auc"], "FP32", False),
            ("QAT\nsimulated", d["D1"]["fake_quant_eval"]["test"]["auc"], "QAT", True),
            ("QAT\ndeployed", d["D1"]["converted_int8"]["test"]["auc"], "QAT", False),
            ("PTQ per-ch.\ndeployed", d["D2"]["none (PTQ-perchannel)"]["test"]["auc"], "PTQ-perchannel", False)]
    rows = []
    for x, (lab, val, v, hatch) in enumerate(bars):
        a.bar(x, val, width=0.55, color="white" if hatch else VCOLOR[v], edgecolor=VCOLOR[v],
              hatch="////" if hatch else None, linewidth=1.2, zorder=3)
        rows.append({"panel": "a", "label": lab.replace("\n", " "), "test_auc": round(val, 4)})
    a.axhline(0.5, color=RULE, linewidth=0.8)
    a.set_xticks(range(len(bars)))
    a.set_xticklabels([x[0] for x in bars], fontsize=7)
    a.set_ylim(0, 1)
    a.set_ylabel("Test ROC-AUC (fold 0)")
    a.set_title("(a) Simulated vs deployed INT8", fontsize=8.5)
    a.grid(axis="x", visible=False)
    ks = list(range(len(d["D3"])))
    aucs = [d["D3"][f"blocks 0..{k} INT8"]["test"]["auc"] for k in ks]
    b.axhline(d["FP32"]["test"]["auc"], color=VCOLOR["FP32"], linewidth=1.2)
    b.text(len(ks) - 1, d["FP32"]["test"]["auc"] - 0.03, "FP32", color=INK2, ha="right", va="top", fontsize=7.5)
    b.axhline(0.5, color=RULE, linewidth=0.8)
    b.text(len(ks) - 1, 0.52, "chance", color=INK2, ha="right", va="bottom", fontsize=7.5)
    b.plot(ks, aucs, color=VCOLOR["PTQ-perchannel"], linewidth=2, marker="o", markersize=4,
           markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    for k, v in zip(ks, aucs):
        rows.append({"panel": "b", "label": f"blocks 0..{k} INT8", "test_auc": round(v, 4)})
    b.set_xticks(ks)
    b.set_xlabel("Last feature block quantized (blocks 0..k INT8, rest FP32)")
    b.set_ylim(0, 1)
    b.set_title("(b) PTQ per-channel, quantized depth", fontsize=8.5)
    fig.text(0.5, -0.05, "MobileNetV3-Small, fold 0, official test set. Hatched: fake-quantized (simulated) "
             "model before conversion.", ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig6_mobilenetv3_diagnostic", rows)

# ================================================================ Thesis: one panel per image
# Drawn at the printed size (text width 6.1 in) with 10 pt text so nothing is shrunk; the
# combined figures above are kept for the paper.
BIG = {"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9.5,
       "ytick.labelsize": 9.5, "legend.fontsize": 9.5}


def _pooled(m: str, v: str):
    y, p = [], []
    for k in range(5):
        d = np.load(R / f"ptq/{m}_kfold{k}.npz")
        y.append(d["labels__test"])
        p.append(sig(d[f"{v}__test"]))
    return np.concatenate(y), np.concatenate(p)


def thesis_rq1(analysis: dict) -> None:
    metrics = [("auc", "ROC-AUC", (0.2, 1.0)), ("ece", "ECE (lower = better)", (0, 0.4)),
               ("spec", "Specificity", (0, 1.0))]
    short = {"FP32": "FP32", "PTQ-default": "PTQ\ndef.", "PTQ-perchannel": "PTQ\nper-ch.", "QAT": "QAT"}
    rng = np.random.default_rng(0)
    with plt.rc_context(BIG):
        for m in MODELS:
            folds = analysis["per_fold"][m]
            fig, axes = plt.subplots(1, 3, figsize=(6.1, 2.9))
            for ax, (key, label, lim) in zip(axes, metrics):
                fp_mean = None
                for xi, v in enumerate(VARIANTS):
                    if v not in folds[0]["variants"]:
                        ax.text(xi, lim[0] + 0.03 * (lim[1] - lim[0]), "not\nrun", ha="center", va="bottom",
                                color=INK2, fontsize=8.5)
                        continue
                    t = [f["variants"][v]["test"] for f in folds]
                    vals = np.array([x["auc"] if key == "auc" else x["ece"] if key == "ece"
                                     else x["deployed"]["specificity"] for x in t])
                    if v == "FP32":
                        fp_mean = vals.mean()
                    ax.scatter(xi + rng.uniform(-0.12, 0.12, len(vals)), vals, s=30, color=VCOLOR[v],
                               edgecolor="white", linewidth=0.8, zorder=3)
                    ax.plot([xi - 0.28, xi + 0.28], [vals.mean()] * 2, color=INK, linewidth=2, zorder=4)
                if fp_mean is not None:
                    ax.axhline(fp_mean, color=RULE, linewidth=1, zorder=1)
                ax.set_ylim(*lim)
                ax.set_xlim(-0.6, len(VARIANTS) - 0.4)
                ax.set_xticks(range(len(VARIANTS)))
                ax.set_xticklabels([short[v] for v in VARIANTS], fontsize=8.5)
                ax.grid(axis="x", visible=False)
                ax.set_title(label, fontsize=10)
            fig.tight_layout()
            save(fig, f"thesis_fig_rq1_{m}", [])


def thesis_reliability() -> None:
    show = {"efficientnet_b0": ["FP32", "PTQ-perchannel", "QAT"],
            "resnet18": ["FP32", "PTQ-default", "PTQ-perchannel"],
            "mobilenetv3_small": ["FP32", "PTQ-perchannel", "QAT"]}
    edges = np.linspace(0, 1, 11)
    with plt.rc_context(BIG):
        for m in MODELS:
            fig, ax = plt.subplots(figsize=(4.6, 4.2))
            ax.plot([0, 1], [0, 1], color=RULE, linewidth=1, zorder=1, label="Perfect calibration")
            for v in show[m]:
                y, p = _pooled(m, v)
                xs, ys = [], []
                for lo, hi in zip(edges[:-1], edges[1:]):
                    mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
                    if mask.sum() >= 20:
                        xs.append(p[mask].mean())
                        ys.append(y[mask].mean())
                single = len(xs) == 1 and v != "QAT"
                ax.plot(xs, ys, color=VCOLOR[v], linewidth=2.2, marker="o", markersize=11 if single else 5.5,
                        markerfacecolor="white" if single else VCOLOR[v],
                        markeredgecolor=VCOLOR[v] if single else "white", markeredgewidth=1.8 if single else 0.8,
                        label=VLABEL[v].replace("\n", " "), zorder=2 if single else 3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal")
            ax.set_xlabel("Predicted probability of pneumonia")
            ax.set_ylabel("Observed frequency of pneumonia")
            ax.legend(loc="upper left")
            fig.tight_layout()
            save(fig, f"thesis_fig_reliability_{m}", [])


def thesis_efficiency() -> None:
    eff = json.loads((R / "efficiency/efficiency.json").read_text())
    b1 = json.loads((R / "efficiency/memory_batch1.json").read_text())["models"]
    configs = [("efficientnet_b0", "FP32"), ("efficientnet_b0", "QAT"), ("resnet18", "FP32"),
               ("resnet18", "PTQ-perchannel"), ("mobilenetv3_small", "FP32")]
    labels = [f"{MLABEL[m]} {VLABEL[v].replace(chr(10), ' ')}" for m, v in configs]
    panels = [("size", "File size (MB)", lambda m, v: eff[m][v]["size_mb"]),
              ("memory", "Peak memory increase, single image (MB)", lambda m, v: b1[m][v]["total_mb"]),
              ("latency", "Latency, single image (ms)", lambda m, v: eff[m][v]["latency_mean_ms"])]
    ypos = np.arange(len(configs))[::-1]
    with plt.rc_context(BIG):
        for key, title, get in panels:
            fig, ax = plt.subplots(figsize=(6.1, 2.3))
            vals = [get(m, v) for m, v in configs]
            ax.barh(ypos, vals, height=0.6, color=[VCOLOR[v] for _, v in configs], zorder=3)
            for y, val in zip(ypos, vals):
                ax.text(val + max(vals) * 0.01, y, f"{val:.1f}", va="center", fontsize=9, color=INK)
            ax.set_yticks(ypos)
            ax.set_yticklabels(labels)
            ax.set_xlabel(title)
            ax.set_xlim(0, max(vals) * 1.15)
            ax.grid(axis="y", visible=False)
            fig.tight_layout()
            save(fig, f"thesis_fig_efficiency_{key}", [])


def thesis_agreement() -> None:
    configs = [("efficientnet_b0", "PTQ-perchannel"), ("efficientnet_b0", "QAT"),
               ("resnet18", "PTQ-default"), ("resnet18", "PTQ-perchannel")]
    labels = [f"{MLABEL[m]} {VLABEL[v].replace(chr(10), ' ')}" for m, v in configs]
    ypos = np.arange(len(configs))[::-1]
    with plt.rc_context(BIG):
        for key, getter in (("kermany", kermany_agreement), ("rsna", rsna_agreement)):
            fig, ax = plt.subplots(figsize=(6.1, 2.4))
            for y, (m, v) in zip(ypos, configs):
                xs = [x for x in (getter(m, v, k) for k in range(5)) if x is not None]
                med = float(np.median(xs))
                ax.plot([min(xs), max(xs)], [y, y], color=VCOLOR[v], linewidth=1.2, alpha=0.6, zorder=1)
                ax.scatter(xs, [y] * len(xs), s=30, color=VCOLOR[v], alpha=0.8, edgecolor="none", zorder=2)
                ax.plot([med, med], [y - 0.3, y + 0.3], color=VCOLOR[v], linewidth=3, zorder=3)
            ax.set_xlim(0, 1)
            ax.set_yticks(ypos)
            ax.set_yticklabels(labels)
            ax.set_xlabel("Median Spearman ρ between INT8 and FP32 occlusion maps")
            ax.grid(axis="y", visible=False)
            fig.tight_layout()
            save(fig, f"thesis_fig_agreement_{key}", [])


def thesis_examples() -> None:
    eff = np.load(R / "rq3/efficientnet_b0_grids.npz")
    res = np.load(R / "rq3/resnet18_grids.npz")
    pids = list(eff["patient_ids"])
    rho = np.array([spearmanr(a.ravel(), b.ravel()).statistic if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan
                    for a, b in zip(eff["PTQ-perchannel__grid"], eff["FP32__grid"])])
    med = np.nanmedian(rho)
    pick = list(np.argsort(np.abs(np.nan_to_num(rho, nan=9) - med))[:3])
    boxes = load_boxes()
    cols = [("X-ray and radiologist boxes", None, None),
            ("EfficientNet-B0 FP32", eff, "FP32"), ("EfficientNet-B0 PTQ per-channel", eff, "PTQ-perchannel"),
            ("EfficientNet-B0 QAT", eff, "QAT"), ("ResNet-18 FP32", res, "FP32"),
            ("ResNet-18 PTQ per-channel", res, "PTQ-perchannel")]
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#9ec5f4", "#2a78d6", "#104281"])
    with plt.rc_context(BIG):
        for n, i in enumerate(pick, 1):
            pid = pids[i]
            img = np.asarray(Image.open(ROOT / f"data/processed/rsna_external/PNEUMONIA/{pid}.png").convert("L"))
            fig, axes = plt.subplots(2, 3, figsize=(6.1, 4.4))
            for ax, (title, src, v) in zip(axes.ravel(), cols):
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
                if src is not None:
                    amap = np.clip(grid_to_map(src[f"{v}__grid"][i]), 0, None)
                    if amap.max() > 0:
                        amap = amap / amap.max()
                    ax.imshow(amap, cmap=cmap, alpha=0.6, vmin=0, vmax=1)
                for x, y, w, h in boxes[pid]:
                    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#e34948", linewidth=1.4))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.set_title(title, fontsize=9)
            fig.tight_layout()
            save(fig, f"thesis_fig_examples_case{n}", [])


def thesis_mnv3() -> None:
    d = json.loads((R / "diagnostics/mnv3_diagnostic.json").read_text())
    bars = [("FP32", d["FP32"]["test"]["auc"], "FP32", False),
            ("QAT\nsimulated", d["D1"]["fake_quant_eval"]["test"]["auc"], "QAT", True),
            ("QAT\ndeployed", d["D1"]["converted_int8"]["test"]["auc"], "QAT", False),
            ("PTQ per-channel\ndeployed", d["D2"]["none (PTQ-perchannel)"]["test"]["auc"], "PTQ-perchannel", False)]
    with plt.rc_context(BIG):
        fig, a = plt.subplots(figsize=(6.1, 2.8))
        for x, (lab, val, v, hatch) in enumerate(bars):
            a.bar(x, val, width=0.55, color="white" if hatch else VCOLOR[v], edgecolor=VCOLOR[v],
                  hatch="////" if hatch else None, linewidth=1.4, zorder=3)
            a.text(x, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        a.axhline(0.5, color=RULE, linewidth=1)
        a.set_xticks(range(len(bars)))
        a.set_xticklabels([x[0] for x in bars])
        a.set_ylim(0, 1.08)
        a.set_ylabel("Test ROC-AUC")
        a.grid(axis="x", visible=False)
        fig.tight_layout()
        save(fig, "thesis_fig_mnv3_simulated", [])

        ks = list(range(len(d["D3"])))
        aucs = [d["D3"][f"blocks 0..{k} INT8"]["test"]["auc"] for k in ks]
        fig, b = plt.subplots(figsize=(6.1, 2.8))
        b.axhline(d["FP32"]["test"]["auc"], color=VCOLOR["FP32"], linewidth=1.4)
        b.text(len(ks) - 1, d["FP32"]["test"]["auc"] - 0.03, "FP32", color=INK2, ha="right", va="top")
        b.axhline(0.5, color=RULE, linewidth=1)
        b.text(len(ks) - 1, 0.52, "chance", color=INK2, ha="right", va="bottom")
        b.plot(ks, aucs, color=VCOLOR["PTQ-perchannel"], linewidth=2.2, marker="o", markersize=6,
               markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        b.set_xticks(ks)
        b.set_xlabel("Last feature block quantized (blocks 0 to k in INT8, the rest in FP32)")
        b.set_ylabel("Test ROC-AUC")
        b.set_ylim(0, 1)
        fig.tight_layout()
        save(fig, "thesis_fig_mnv3_depth", [])


def main() -> None:
    analysis = json.loads((R / "analysis/ptq_analysis.json").read_text())
    fig_rq1(analysis)
    fig_reliability()
    fig_efficiency()
    fig_agreement()
    fig_examples()
    fig_mnv3()
    thesis_rq1(analysis)
    thesis_reliability()
    thesis_efficiency()
    thesis_agreement()
    thesis_examples()
    thesis_mnv3()


if __name__ == "__main__":
    main()
