"""Addendum C.2 (D4) of reports/RESEARCH_PROTOCOL.md: is the quantized Hardswish kernel correct
on this backend?

Compares quantized ops with their float definitions on identical quantized inputs, in units
of the output quantization step (LSB). A correct INT8 kernel is within ~1 LSB of the float
result re-quantized to the same output grid.

(1) Synthetic: inputs spanning [-6, 6]; quantized Hardswish vs float hardswish; control: ReLU.
(2) Model: MobileNetV3-Small fold-0 PTQ-perchannel model; the first quantized Hardswish
    (net.features.0.2) vs float hardswish applied to its actual quantized input (the
    output of net.features.0.0) on 64 validation images.

Run:  python scripts/diagnose_hardswish_kernel.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_mnv3_quant import ptq_excluding  # noqa: E402
from run_kfold_cv import build_folds  # noqa: E402
from run_ptq_study import loader  # noqa: E402

from src.config import load_config  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.utils import ensure_dir, get_logger, save_json  # noqa: E402

logger = get_logger("diag_hswish")


def lsb_error(q_out: torch.Tensor, float_ref: torch.Tensor) -> dict:
    """Error of a quantized output vs the float reference re-quantized to the same grid."""
    s, zp = q_out.q_scale(), q_out.q_zero_point()
    ref_q = torch.quantize_per_tensor(float_ref, s, zp, q_out.dtype).dequantize()
    err = (q_out.dequantize() - ref_q).abs() / s
    return {"mean_lsb": float(err.mean()), "max_lsb": float(err.max()),
            "frac_off_by_more_than_1_lsb": float((err > 1.0001).float().mean()),
            "out_scale": s, "out_zero_point": zp}


def synthetic() -> dict:
    from torch.ao.nn.quantized import Hardswish as QHardswish

    x = torch.linspace(-6, 6, 20001)
    q_in = torch.quantize_per_tensor(x, 12 / 255, 128, torch.quint8)
    xd = q_in.dequantize()
    out_scale = 6.375 / 255
    out_zp = round(0.375 / out_scale)
    res = {"hardswish": lsb_error(QHardswish(out_scale, out_zp)(q_in), F.hardswish(xd)),
           "relu_control": lsb_error(torch.relu(q_in), F.relu(xd))}
    # Where is the error? Report the worst input values for hardswish.
    q_out = QHardswish(out_scale, out_zp)(q_in).dequantize()
    ref = torch.quantize_per_tensor(F.hardswish(xd), out_scale, out_zp, torch.quint8).dequantize()
    worst = torch.topk((q_out - ref).abs(), 5).indices
    res["hardswish_worst_inputs"] = [{"x": float(xd[i]), "int8_out": float(q_out[i]), "float_out": float(ref[i])}
                                     for i in worst]
    return res


def model_based() -> dict:
    cfg = load_config("configs/patient_split/mobilenetv3.yaml")
    all_train, _, splits = build_folds(cfg, 5, cfg.seed)
    val = [all_train[i] for i in splits[0][1]]
    fp32, _ = load_checkpoint("models/patient_split/mobilenetv3_small_kfold0_best.pth", torch.device("cpu"))
    calib = loader(random.Random(42).sample(val, 512), cfg)
    q = ptq_excluding(fp32.eval(), calib, [])
    mods = dict(q.named_modules())
    conv, hsw = mods["net.features.0.0"], mods["net.features.0.2"]
    captured: dict = {}
    conv.register_forward_hook(lambda m, i, o: captured.__setitem__("conv_out", o))
    hsw.register_forward_hook(lambda m, i, o: captured.__setitem__("hsw_out", o))
    x, _ = next(iter(loader(random.Random(7).sample(val, 64), cfg)))
    with torch.no_grad():
        q(x)
    conv_out, hsw_out = captured["conv_out"], captured["hsw_out"]
    if not (conv_out.is_quantized and hsw_out.is_quantized):
        return {"status": "first block not quantized as expected",
                "types": [type(conv).__name__, type(hsw).__name__]}
    res = lsb_error(hsw_out, F.hardswish(conv_out.dequantize()))
    res.update({"module_types": [type(conv).__module__ + "." + type(conv).__name__,
                                 type(hsw).__module__ + "." + type(hsw).__name__],
                "input_scale": conv_out.q_scale(), "input_zero_point": conv_out.q_zero_point(),
                "input_range": [float(conv_out.dequantize().min()), float(conv_out.dequantize().max())],
                "n_values": conv_out.numel()})
    return res


def main() -> None:
    torch.backends.quantized.engine = "qnnpack"
    out = {"engine": torch.backends.quantized.engine, "torch": torch.__version__,
           "synthetic": synthetic(), "model_first_hardswish": model_based()}
    logger.info("synthetic hardswish %s", out["synthetic"]["hardswish"])
    logger.info("synthetic relu      %s", out["synthetic"]["relu_control"])
    logger.info("worst hardswish inputs %s", out["synthetic"]["hardswish_worst_inputs"])
    logger.info("model first hardswish %s", out["model_first_hardswish"])
    save_json(out, ensure_dir("results/patient_split/diagnostics") / "hardswish_kernel.json")


if __name__ == "__main__":
    main()
