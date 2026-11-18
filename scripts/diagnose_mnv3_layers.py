"""Addendum C.2 (D5) of reports/RESEARCH_PROTOCOL.md: where does the converted INT8
MobileNetV3-Small first diverge from FP32?

Model: fold-0 FP32 checkpoint, PTQ-perchannel with only feature block 0 quantized (the
smallest configuration that already collapses, D3). On 64 validation images, compare
FP32 vs converted outputs at block 0's conv (+BN) and Hardswish, and at the network output.
SQNR = 10·log10(‖fp32‖² / ‖fp32 − int8‖²); >~20 dB is a healthy 8-bit layer.

Run:  python scripts/diagnose_mnv3_layers.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_mnv3_quant import ptq_excluding  # noqa: E402
from run_kfold_cv import build_folds  # noqa: E402
from run_ptq_study import loader  # noqa: E402

from src.config import load_config  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.utils import ensure_dir, get_logger, save_json  # noqa: E402

logger = get_logger("diag_layers")


def stats(ref: torch.Tensor, test: torch.Tensor) -> dict:
    ref, test = ref.float(), test.float()
    noise = (ref - test).pow(2).sum()
    return {"sqnr_db": float(10 * torch.log10(ref.pow(2).sum() / noise)) if noise > 0 else float("inf"),
            "fp32_range": [float(ref.min()), float(ref.max())],
            "int8_range": [float(test.min()), float(test.max())],
            "fp32_p01_p99": [float(torch.quantile(ref.flatten()[:1_000_000], q)) for q in (0.01, 0.99)],
            "mean_abs_diff": float((ref - test).abs().mean())}


def capture(model, names):
    store = {}
    mods = dict(model.named_modules())
    for n in names:
        mods[n].register_forward_hook(lambda m, i, o, n=n: store.__setitem__(
            n, o.dequantize() if getattr(o, "is_quantized", False) else o.detach().clone()))  # clone: torchvision applies Hardswish in place
    return store


def main() -> None:
    torch.backends.quantized.engine = "qnnpack"
    cfg = load_config("configs/patient_split/mobilenetv3.yaml")
    all_train, _, splits = build_folds(cfg, 5, cfg.seed)
    val = [all_train[i] for i in splits[0][1]]
    fp32, _ = load_checkpoint("models/patient_split/mobilenetv3_small_kfold0_best.pth", torch.device("cpu"))
    fp32.eval()
    n_blocks = len(fp32.net.features)
    keep = [("name", f"net.features.{j}") for j in range(1, n_blocks)] + [("name", "net.classifier")]
    q = ptq_excluding(fp32, loader(random.Random(42).sample(val, 512), cfg), keep)

    qmods = dict(q.named_modules())
    logger.info("converted block-0 modules: %s", {n: type(m).__module__ + "." + type(m).__name__
                                                  for n, m in qmods.items() if n.startswith("net.features.0")})
    # FP32: conv output *after BN* is features.0.1; converted model fuses conv+BN into features.0.0.
    f_store = capture(fp32, ["net.features.0.1", "net.features.0.2"])
    q_store = capture(q, ["net.features.0.0", "net.features.0.2"])
    x, _ = next(iter(loader(random.Random(7).sample(val, 64), cfg)))
    with torch.no_grad():
        f_out, q_out = fp32(x), q(x)
    out = {
        "block0_conv_bn": stats(f_store["net.features.0.1"], q_store["net.features.0.0"]),
        "block0_hardswish": stats(f_store["net.features.0.2"], q_store["net.features.0.2"]),
        "network_logit": stats(f_out, q_out),
    }
    for k, v in out.items():
        logger.info("%-17s %s", k, v)
    save_json(out, ensure_dir("results/patient_split/diagnostics") / "mnv3_layers.json")


if __name__ == "__main__":
    main()
