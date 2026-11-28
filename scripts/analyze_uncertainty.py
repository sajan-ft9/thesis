"""Amendment E of reports/RESEARCH_PROTOCOL.md: test-set uncertainty and equivalence.

Resamples the 624 official test images (2,000 resamples, seed 42, identical for all folds),
averages the INT8-minus-FP32 differences in AUC, ECE and deployed specificity over the five
folds, and reports 90%/95% percentile CIs. Equivalence (TOST, alpha 0.05): the 90% CI lies
inside the protocol margins (dAUC >= -0.01, dECE <= +0.02, dSpec >= -0.05). Also gives a CI for
the specificity difference between the two leading INT8 models (RQ2).

Run:  python scripts/analyze_uncertainty.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_ptq_study import at_threshold, sigmoid, threshold_for_sensitivity  # noqa: E402

from src.statistical_analysis import expected_calibration_error  # noqa: E402

R = ROOT / "results/patient_split"
MODELS = {"efficientnet_b0": ["PTQ-default", "PTQ-perchannel", "QAT"],
          "resnet18": ["PTQ-default", "PTQ-perchannel"],
          "mobilenetv3_small": ["PTQ-default", "PTQ-perchannel", "QAT"]}
MARGIN = {"auc": -0.01, "ece": 0.02, "spec": -0.05}
B, SEED = 2000, 42


def load(model: str):
    folds = []
    for k in range(5):
        d = np.load(R / f"ptq/{model}_kfold{k}.npz")
        y_val = d["labels__val"].astype(int)
        thr = threshold_for_sensitivity(y_val, sigmoid(d["FP32__val"]))
        folds.append({"y": d["labels__test"].astype(int), "thr": thr,
                      "p": {v: sigmoid(d[f"{v}__test"]) for v in ["FP32", *MODELS[model]] if f"{v}__test" in d}})
    return folds


def metrics(y, p, thr):
    return roc_auc_score(y, p), expected_calibration_error(y, p), at_threshold(y, p, thr)["specificity"]


def ci(x, level):
    a = (1 - level) / 2 * 100
    return [float(np.percentile(x, a)), float(np.percentile(x, 100 - a))]


def main() -> None:
    rng = np.random.default_rng(SEED)
    n = 624
    idx = [rng.integers(0, n, n) for _ in range(B)]
    data = {m: load(m) for m in MODELS}
    out: dict = {"B": B, "seed": SEED, "margins": MARGIN, "variants": {}}
    spec_boot: dict = {}  # (model, variant) -> per-resample fold-mean specificity
    for m, variants in MODELS.items():
        for v in ["FP32", *variants]:
            spec_boot[(m, v)] = np.zeros(B)
        for v in variants:
            deltas = np.zeros((B, 3))
            for b, ii in enumerate(idx):
                acc = np.zeros(3)
                for f in data[m]:
                    y = f["y"][ii]
                    base = metrics(y, f["p"]["FP32"][ii], f["thr"])
                    q = metrics(y, f["p"][v][ii], f["thr"])
                    acc += np.subtract(q, base)
                    spec_boot[(m, v)][b] += q[2] / 5
                    if v == variants[0]:
                        spec_boot[(m, "FP32")][b] += base[2] / 5
                deltas[b] = acc / 5
            rec = {}
            for j, key in enumerate(["auc", "ece", "spec"]):
                rec[key] = {"ci90": ci(deltas[:, j], 0.90), "ci95": ci(deltas[:, j], 0.95)}
            rec["equivalent_tost"] = bool(rec["auc"]["ci90"][0] >= MARGIN["auc"]
                                          and rec["ece"]["ci90"][1] <= MARGIN["ece"]
                                          and rec["spec"]["ci90"][0] >= MARGIN["spec"])
            out["variants"][f"{m}/{v}"] = rec
            print(m, v, {k: [round(x, 3) for x in rec[k]["ci90"]] for k in ("auc", "ece", "spec")},
                  "equivalent:", rec["equivalent_tost"], flush=True)
    diff = spec_boot[("resnet18", "PTQ-perchannel")] - spec_boot[("efficientnet_b0", "QAT")]
    out["rq2_spec_diff_resnet_ptqc_minus_effnet_qat"] = {"ci95": ci(diff, 0.95), "frac_positive": float((diff > 0).mean())}
    print("RQ2 spec diff (ResNet PTQ-pc - EffNet QAT) 95% CI:", [round(x, 3) for x in ci(diff, 0.95)])
    (R / "analysis/uncertainty.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
