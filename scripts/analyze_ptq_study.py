"""Analysis for RQ1, RQ2 and RQ4a of reports/RESEARCH_PROTOCOL.md.

Reads the raw logits written by ``scripts/run_ptq_study.py`` and applies the protocol's
pre-specified rules — nothing here is tuned on the test set:

* deployed threshold = highest FP32 validation threshold with sensitivity >= 0.95 (§5.3),
  carried over unchanged to INT8 variants;
* RQ4a recalibration fitted on the quantized model's validation outputs (§5.4);
* paired FP32-vs-INT8 comparisons: DeLong (AUC), paired bootstrap (ECE, specificity) (§7);
* reliability-equivalence margins and the RQ2 ranking rule (§6).

Run:
    python scripts/analyze_ptq_study.py            # all models with outputs present
Writes results/patient_split/analysis/ptq_analysis.json and ptq_summary.md.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.statistical_analysis import brier_score, delong_test, expected_calibration_error  # noqa: E402
from src.utils import ensure_dir, save_json  # noqa: E402

MODELS = ("efficientnet_b0", "resnet18", "mobilenetv3_small")
INT8 = ("PTQ-default", "PTQ-perchannel")
TARGET_SENS = 0.95
COLLAPSE_AUC = 0.90
MARGIN = {"auc": -0.01, "ece": 0.02, "spec": -0.05}  # §6 reliability-equivalence
N_BOOT = 2000
SEED = 42


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float = TARGET_SENS) -> float:
    """Highest threshold t with sensitivity(p >= t) >= target."""
    pos = np.sort(p[y == 1])[::-1]
    k = math.ceil(target * len(pos))
    return float(pos[k - 1])


def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> dict[str, float]:
    pred = p >= t
    tp = int((pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    sens = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": t,
        "sensitivity": sens,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "accuracy": (tp + tn) / len(y),
        "f1": 2 * prec * sens / (prec + sens) if prec + sens else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def scores(y: np.ndarray, p: np.ndarray, t: float) -> dict[str, object]:
    return {
        "auc": float(roc_auc_score(y, p)),
        "ece": expected_calibration_error(y, p),
        "brier": brier_score(y, p),
        "deployed": at_threshold(y, p, t),
        "at_0.5": at_threshold(y, p, 0.5),
    }


def fit_temperature(y: np.ndarray, z: np.ndarray) -> float:
    def nll(log_t: float) -> float:
        q = np.clip(sigmoid(z / math.exp(log_t)), 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))

    return float(math.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def paired_bootstrap(y, p_ref, p_new, t_ref, t_new) -> dict[str, list[float]]:
    """95% percentile CIs of (new - ref) for ECE and deployed specificity on identical resamples."""
    rng = np.random.default_rng(SEED)
    d_ece, d_spec = [], []
    n = len(y)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        d_ece.append(expected_calibration_error(yb, p_new[idx]) - expected_calibration_error(yb, p_ref[idx]))
        d_spec.append(at_threshold(yb, p_new[idx], t_new)["specificity"]
                      - at_threshold(yb, p_ref[idx], t_ref)["specificity"])
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"delta_ece_ci95": q(d_ece), "delta_spec_ci95": q(d_spec)}


def analyze_fold(npz_path: Path) -> dict[str, object]:
    d = np.load(npz_path, allow_pickle=False)
    y = {s: d[f"labels__{s}"].astype(int) for s in ("val", "test", "rsna")}
    variants = sorted({k.split("__")[0] for k in d.files if "__" in k} - {"labels", "paths"})
    prob = {v: {s: sigmoid(d[f"{v}__{s}"]) for s in y} for v in variants}
    logit = {v: {s: d[f"{v}__{s}"].astype(np.float64) for s in y} for v in variants}

    t_fp32 = threshold_for_sensitivity(y["val"], prob["FP32"]["val"])
    out: dict[str, object] = {"deployed_threshold_fp32": t_fp32, "variants": {}}
    for v in variants:
        rec: dict[str, object] = {s: scores(y[s], prob[v][s], t_fp32) for s in ("val", "test", "rsna")}
        if v != "FP32":
            for s in ("test", "rsna"):
                rec[f"vs_fp32_{s}"] = {
                    "delong": delong_test(y[s], prob[v][s], prob["FP32"][s]),
                    **paired_bootstrap(y[s], prob["FP32"][s], prob[v][s], t_fp32, t_fp32),
                }
            # RQ4a: post-hoc fixes fitted on this quantized model's validation outputs only.
            temp = fit_temperature(y["val"], logit[v]["val"])
            t_re = threshold_for_sensitivity(y["val"], prob[v]["val"])
            rec["rq4a"] = {
                "temperature": temp,
                "reselected_threshold": t_re,
                **{
                    s: {
                        "ece_temperature_scaled": expected_calibration_error(
                            y[s], sigmoid(logit[v][s] / temp)),
                        "brier_temperature_scaled": brier_score(y[s], sigmoid(logit[v][s] / temp)),
                        "reselected": at_threshold(y[s], prob[v][s], t_re),
                    }
                    for s in ("test", "rsna")
                },
            }
        out["variants"][v] = rec
    return out


def mean_sd(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0}


def summarize_model(folds: list[dict]) -> dict[str, object]:
    variants = sorted(set.intersection(*(set(f["variants"]) for f in folds)))
    summary: dict[str, object] = {"n_folds": len(folds), "variants": {}}
    for v in variants:
        recs = [f["variants"][v] for f in folds]
        s: dict[str, object] = {}
        for split in ("val", "test", "rsna"):
            s[split] = {
                "auc": mean_sd([r[split]["auc"] for r in recs]),
                "ece": mean_sd([r[split]["ece"] for r in recs]),
                "brier": mean_sd([r[split]["brier"] for r in recs]),
                "deployed_sensitivity": mean_sd([r[split]["deployed"]["sensitivity"] for r in recs]),
                "deployed_specificity": mean_sd([r[split]["deployed"]["specificity"] for r in recs]),
                "spec_at_0.5": mean_sd([r[split]["at_0.5"]["specificity"] for r in recs]),
            }
        if v != "FP32":
            base = [f["variants"]["FP32"] for f in folds]
            for split in ("test", "rsna"):
                d_auc = [r[split]["auc"] - b[split]["auc"] for r, b in zip(recs, base)]
                d_ece = [r[split]["ece"] - b[split]["ece"] for r, b in zip(recs, base)]
                d_spec = [r[split]["deployed"]["specificity"] - b[split]["deployed"]["specificity"]
                          for r, b in zip(recs, base)]
                s[f"delta_vs_fp32_{split}"] = {
                    "auc": mean_sd(d_auc), "ece": mean_sd(d_ece), "spec": mean_sd(d_spec),
                    "folds_auc_drop": sum(x < 0 for x in d_auc),
                    "folds_ece_worse": sum(x > 0 for x in d_ece),
                    "folds_spec_drop": sum(x < 0 for x in d_spec),
                    "delong_p_per_fold": [r[f"vs_fp32_{split}"]["delong"]["p_value"] for r in recs],
                }
            dt = s["delta_vs_fp32_test"]
            s["collapsed"] = s["test"]["auc"]["mean"] < COLLAPSE_AUC
            s["reliability_equivalent"] = (
                dt["auc"]["mean"] >= MARGIN["auc"] and dt["ece"]["mean"] <= MARGIN["ece"]
                and dt["spec"]["mean"] >= MARGIN["spec"]
            )
            s["rq4a_test"] = {
                "ece_temperature_scaled": mean_sd([r["rq4a"]["test"]["ece_temperature_scaled"] for r in recs]),
                "reselected_specificity": mean_sd([r["rq4a"]["test"]["reselected"]["specificity"] for r in recs]),
                "reselected_sensitivity": mean_sd([r["rq4a"]["test"]["reselected"]["sensitivity"] for r in recs]),
            }
        summary["variants"][v] = s

    eligible = [v for v in variants if v != "FP32" and summary["variants"][v]["val"]["auc"]["mean"] >= COLLAPSE_AUC]
    summary["best_int8_variant_by_validation"] = (
        max(eligible, key=lambda v: summary["variants"][v]["val"]["deployed_specificity"]["mean"])
        if eligible else None
    )
    return summary


def rank(models: dict[str, dict], efficiency: dict | None, which: str) -> list[dict]:
    """§6 ranking for FP32 ('FP32') or each model's validation-chosen INT8 variant ('INT8')."""
    rows = []
    for m, s in models.items():
        v = "FP32" if which == "FP32" else s["best_int8_variant_by_validation"]
        if v is None:
            rows.append({"model": m, "variant": None, "eligible": False, "reason": "no deployable INT8 variant"})
            continue
        t = s["variants"][v]["test"]
        row = {"model": m, "variant": v, "auc": t["auc"]["mean"],
               "specificity": t["deployed_specificity"]["mean"], "ece": t["ece"]["mean"]}
        eff = (efficiency or {}).get(m, {}).get(v)
        row["size_mb"] = eff.get("size_mb") if eff else None
        row["peak_ram_mb"] = eff.get("peak_ram_mb") if eff else None
        reasons = []
        if row["auc"] < COLLAPSE_AUC:
            reasons.append("AUC < 0.90")
        if row["size_mb"] is not None and row["size_mb"] >= 50:
            reasons.append("size >= 50 MB")
        if row["peak_ram_mb"] is not None and row["peak_ram_mb"] >= 2048:
            reasons.append("RAM >= 2 GB")
        row["eligible"] = not reasons
        row["reason"] = "; ".join(reasons) or ("efficiency pending" if eff is None else "")
        rows.append(row)
    ok = [r for r in rows if r["eligible"]]
    # Ties (< 0.01 specificity) broken by lower ECE: sort by rounded-down specificity bucket, then ECE.
    ok.sort(key=lambda r: (-r["specificity"], r["ece"]))
    for i in range(len(ok) - 1):
        a, b = ok[i], ok[i + 1]
        if a["specificity"] - b["specificity"] < 0.01 and b["ece"] < a["ece"]:
            ok[i], ok[i + 1] = b, a
    for i, r in enumerate(ok, 1):
        r["rank"] = i
    return ok + [r for r in rows if not r["eligible"]]


def markdown(result: dict) -> str:
    lines = ["# PTQ study — protocol RQ1/RQ2/RQ4a (generated; do not edit)", ""]
    for m, s in result["models"].items():
        lines += [f"## {m} ({s['n_folds']} folds)", "",
                  "| Variant | Test AUC | Test ECE | Spec @deployed | Sens @deployed | ΔAUC | ΔECE | ΔSpec | Equivalent | RQ4a ECE (T-scaled) | RQ4a Spec (re-selected) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for v, r in s["variants"].items():
            t = r["test"]
            f = lambda x: f"{x['mean']:.4f} ± {x['sd']:.4f}"  # noqa: E731
            if v == "FP32":
                lines.append(f"| {v} | {f(t['auc'])} | {f(t['ece'])} | {f(t['deployed_specificity'])} | "
                             f"{f(t['deployed_sensitivity'])} | — | — | — | — | — | — |")
            else:
                d = r["delta_vs_fp32_test"]
                q = r["rq4a_test"]
                lines.append(f"| {v} | {f(t['auc'])} | {f(t['ece'])} | {f(t['deployed_specificity'])} | "
                             f"{f(t['deployed_sensitivity'])} | {d['auc']['mean']:+.4f} | {d['ece']['mean']:+.4f} | "
                             f"{d['spec']['mean']:+.4f} | {'yes' if r['reliability_equivalent'] else 'no'}"
                             f"{' (collapsed)' if r['collapsed'] else ''} | {f(q['ece_temperature_scaled'])} | "
                             f"{f(q['reselected_specificity'])} |")
        lines += ["", f"Best INT8 variant by validation: **{s['best_int8_variant_by_validation']}**", ""]
    for which in ("FP32", "INT8"):
        lines += [f"## RQ2 ranking — {which}", "", "| Rank | Model | Variant | AUC | Spec | ECE | Size MB | RAM MB | Note |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in result["ranking"][which]:
            lines.append(f"| {r.get('rank', '—')} | {r['model']} | {r['variant']} | {r.get('auc', float('nan')):.4f} | "
                         f"{r.get('specificity', float('nan')):.4f} | {r.get('ece', float('nan')):.4f} | "
                         f"{r.get('size_mb')} | {r.get('peak_ram_mb')} | {r['reason']} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Protocol analysis for the PTQ study.")
    parser.add_argument("--in-dir", default="results/patient_split/ptq")
    parser.add_argument("--efficiency", default="results/patient_split/efficiency/efficiency.json")
    parser.add_argument("--out-dir", default="results/patient_split/analysis")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    models: dict[str, dict] = {}
    per_fold: dict[str, list] = {}
    for m in MODELS:
        files = sorted(in_dir.glob(f"{m}_kfold*.npz"))
        if not files:
            continue
        per_fold[m] = [analyze_fold(p) for p in files]
        models[m] = summarize_model(per_fold[m])
    if not models:
        raise SystemExit(f"No PTQ outputs found in {in_dir}")

    eff_path = Path(args.efficiency)
    efficiency = json.loads(eff_path.read_text()) if eff_path.exists() else None
    result = {
        "protocol": "reports/RESEARCH_PROTOCOL.md",
        "models": models,
        "ranking": {w: rank(models, efficiency, w) for w in ("FP32", "INT8")},
        "per_fold": per_fold,
    }
    out = ensure_dir(args.out_dir)
    save_json(result, out / "ptq_analysis.json")
    (out / "ptq_summary.md").write_text(markdown(result))
    print(markdown(result))


if __name__ == "__main__":
    main()
