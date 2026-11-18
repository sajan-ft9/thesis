"""Addendum C.2 (D6b) of reports/RESEARCH_PROTOCOL.md: fair contrast of block-0 INT8
resolution between MobileNetV3-Small and EfficientNet-B0 (fold 0).

For each model: build its PTQ-perchannel model (same calibration images as the study),
read the INT8 step (scale) of block 0's quantized conv output, measure the FP32 block-0
output distribution (1st/99th percentile, extremes) on 64 validation images, and repeat the
D6 noise test with the model's *own* step (sd = step/sqrt(12), 5 seeds, FP32 model, test set).

Run:  python scripts/diagnose_block0_step.py
"""

from __future__ import annotations

import math
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_ptq_study import sigmoid, threshold_for_sensitivity  # noqa: E402
from diagnose_mnv3_quant import ptq_excluding, score  # noqa: E402
from run_kfold_cv import build_folds  # noqa: E402
from run_ptq_study import CALIB_IMAGES, CALIB_SEED, loader, logits  # noqa: E402

from src.config import load_config  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.utils import ensure_dir, get_logger, save_json  # noqa: E402

logger = get_logger("diag_step")
MODELS = {"mobilenetv3_small": "mobilenetv3", "efficientnet_b0": "efficientnet_b0"}


def analyse(name: str, cfg_file: str) -> dict:
    cfg = load_config(f"configs/patient_split/{cfg_file}.yaml")
    all_train, test, splits = build_folds(cfg, 5, cfg.seed)
    val = [all_train[i] for i in splits[0][1]]
    fp32, _ = load_checkpoint(f"models/patient_split/{name}_kfold0_best.pth", torch.device("cpu"))
    fp32.eval()

    q = ptq_excluding(fp32, loader(random.Random(CALIB_SEED).sample(val, CALIB_IMAGES), cfg), [])
    captured = {}
    dict(q.named_modules())["net.features.0.0"].register_forward_hook(
        lambda m, i, o: captured.__setitem__("q", o))
    fp_out = {}
    hook = fp32.net.features[0].register_forward_hook(lambda m, i, o: fp_out.__setitem__("o", o.detach().clone()))
    x, _ = next(iter(loader(random.Random(7).sample(val, 64), cfg)))
    with torch.no_grad():
        q(x)
        fp32(x)
    hook.remove()
    step = float(captured["q"].q_scale())
    flat = fp_out["o"].flatten()[:2_000_000]
    p01, p99 = (float(torch.quantile(flat, v)) for v in (0.01, 0.99))
    res = {"block0_int8_step": step, "fp32_block0_p01_p99": [p01, p99],
           "fp32_block0_extremes": [float(fp_out["o"].min()), float(fp_out["o"].max())],
           "step_relative_to_p01_p99_span": step / (p99 - p01)}

    dl_val, dl_test = loader(val, cfg), loader(test, cfg)
    y_val = np.array([s[1] for s in val])
    y_test = np.array([s[1] for s in test])
    t = threshold_for_sensitivity(y_val, sigmoid(logits(fp32, dl_val).astype(np.float64)))
    sd = step / math.sqrt(12)
    state = {"gen": None}
    fp32.net.features[0].register_forward_hook(
        lambda m, i, o: o + torch.randn(o.shape, generator=state["gen"]) * sd if state["gen"] else o)
    res["clean"] = score(y_test, logits(fp32, dl_test).astype(np.float64), t)
    runs = []
    for seed in range(5):
        state["gen"] = torch.Generator().manual_seed(seed)
        runs.append(score(y_test, logits(fp32, dl_test).astype(np.float64), t))
    res["noise_own_step"] = {k: statistics.mean(r[k] for r in runs) for k in runs[0]}
    res["noise_own_step"]["auc_per_seed"] = [r["auc"] for r in runs]
    logger.info("%s step %.4f p01..p99 %.2f..%.2f rel %.3f | clean AUC %.4f | own-step noise AUC %.4f",
                name, step, p01, p99, res["step_relative_to_p01_p99_span"], res["clean"]["auc"],
                res["noise_own_step"]["auc"])
    return res


def main() -> None:
    torch.backends.quantized.engine = "qnnpack"
    out = {m: analyse(m, c) for m, c in MODELS.items()}
    save_json(out, ensure_dir("results/patient_split/diagnostics") / "block0_step.json")


if __name__ == "__main__":
    main()
