"""Addendum C.2 (D6) of reports/RESEARCH_PROTOCOL.md: is FP32 MobileNetV3-Small itself
hypersensitive to 8-bit-sized errors in its first block? (No quantization involved.)

Fold-0 FP32 model; a forward hook on the output of block 0 (net.features.0, i.e. after its
conv, BN and Hardswish) perturbs the activation by
  (a) Gaussian noise, sd = 0.68 / sqrt(12) (8-bit rounding noise at the observed INT8 step),
  (b) clipping to the observed INT8 range [-90.05, 83.91],
  (c) both.
Same perturbations are applied for comparison to EfficientNet-B0's block 0 (its own observed
step is not used: the identical absolute noise is applied, as a sensitivity contrast).
Scored on the official test set: AUC, ECE, specificity/sensitivity at the carried-over FP32
threshold. Noise results are averaged over 5 seeds.

Run:  python scripts/diagnose_mnv3_sensitivity.py
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_ptq_study import sigmoid, threshold_for_sensitivity  # noqa: E402
from diagnose_mnv3_quant import score  # noqa: E402
from run_kfold_cv import build_folds  # noqa: E402
from run_ptq_study import loader, logits  # noqa: E402

from src.config import load_config  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.utils import ensure_dir, get_logger, save_json  # noqa: E402

logger = get_logger("diag_sens")
STEP = 0.6822325587272644          # observed INT8 step of MobileNetV3 block-0 output (D4/D5)
CLIP = (-90.05469512939453, 83.91460418701172)
SD = STEP / math.sqrt(12)


def run_model(cfg_file: str, ckpt: str) -> dict:
    cfg = load_config(cfg_file)
    all_train, test, splits = build_folds(cfg, 5, cfg.seed)
    val = [all_train[i] for i in splits[0][1]]
    model, _ = load_checkpoint(ckpt, torch.device("cpu"))
    model.eval()
    dl_val, dl_test = loader(val, cfg), loader(test, cfg)
    y_val = np.array([s[1] for s in val])
    y_test = np.array([s[1] for s in test])
    t = threshold_for_sensitivity(y_val, sigmoid(logits(model, dl_val).astype(np.float64)))
    block0 = model.net.features[0]
    state = {"mode": None, "gen": None}

    def hook(_m, _i, o):
        if state["mode"] is None:
            return o
        o = o.clone()
        if state["mode"] in ("noise", "both"):
            o = o + torch.randn(o.shape, generator=state["gen"]) * SD
        if state["mode"] in ("clip", "both"):
            o = o.clamp(*CLIP)
        return o

    block0.register_forward_hook(hook)
    res = {"threshold": t, "clean": score(y_test, logits(model, dl_test).astype(np.float64), t)}
    state["mode"] = "clip"
    res["clip_to_int8_range"] = score(y_test, logits(model, dl_test).astype(np.float64), t)
    for mode in ("noise", "both"):
        runs = []
        for seed in range(5):
            state.update(mode=mode, gen=torch.Generator().manual_seed(seed))
            runs.append(score(y_test, logits(model, dl_test).astype(np.float64), t))
        res[f"{mode}_8bit_sd"] = {k: statistics.mean(r[k] for r in runs) for k in runs[0]}
        res[f"{mode}_8bit_sd"]["auc_per_seed"] = [r["auc"] for r in runs]
    return res


def main() -> None:
    out = {"noise_sd": SD, "clip": CLIP,
           "mobilenetv3_small": run_model("configs/patient_split/mobilenetv3.yaml",
                                          "models/patient_split/mobilenetv3_small_kfold0_best.pth"),
           "efficientnet_b0_contrast": run_model("configs/patient_split/efficientnet_b0.yaml",
                                                 "models/patient_split/efficientnet_b0_kfold0_best.pth")}
    for m in ("mobilenetv3_small", "efficientnet_b0_contrast"):
        for k, v in out[m].items():
            if k != "threshold":
                logger.info("%-24s %-20s AUC %.4f spec %.3f sens %.3f", m, k, v["auc"], v["specificity"],
                            v["sensitivity"])
    save_json(out, ensure_dir("results/patient_split/diagnostics") / "mnv3_sensitivity.json")


if __name__ == "__main__":
    main()
