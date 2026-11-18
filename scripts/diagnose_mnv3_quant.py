"""Amendment C of reports/RESEARCH_PROTOCOL.md: why does MobileNetV3-Small fail in INT8?

Exploratory diagnostic on fold 0 (changes no reported number):

D2 — PTQ-perchannel with one component group kept in FP32 at a time (Hardswish,
     Hardsigmoid SE gates, whole SqueezeExcitation blocks, first conv block, classifier
     head, and Hardswish+Hardsigmoid together). Same qconfig and the same seeded 512
     validation calibration images as the main study.
D1 — QAT re-run with exactly the main study's procedure (scripts/run_qat.py functions);
     the fake-quantized model (eval mode) and the converted INT8 model are both scored.

Scores on fold 0's validation set and the official test set: AUC, ECE, and specificity /
sensitivity at the carried-over FP32 threshold (protocol §5.3).

Run:  python scripts/diagnose_mnv3_quant.py [--skip-d1]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_ptq_study import at_threshold, sigmoid, threshold_for_sensitivity  # noqa: E402
from run_kfold_cv import build_folds  # noqa: E402
from run_ptq_study import CALIB_IMAGES, CALIB_SEED, loader, logits  # noqa: E402
from run_qat import BACKEND, calibrate_activations, fine_tune, qat_qconfig  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.config import load_config  # noqa: E402
from src.dataset import build_dataloaders_from_samples  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.statistical_analysis import expected_calibration_error  # noqa: E402
from src.utils import ensure_dir, get_logger, save_json, seed_everything  # noqa: E402

logger = get_logger("diag_mnv3")
FOLD = 0
OUT = Path("results/patient_split/diagnostics")


def perchannel_qconfig():
    """Identical to the PTQ-perchannel configuration in src/quantize.py."""
    from torch.ao.quantization import QConfig
    from torch.ao.quantization.observer import HistogramObserver, PerChannelMinMaxObserver

    return QConfig(
        activation=HistogramObserver.with_args(reduce_range=False),
        weight=PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric),
    )


def score(y: np.ndarray, z: np.ndarray, t: float) -> dict:
    p = sigmoid(z)
    d = at_threshold(y, p, t)
    return {"auc": float(roc_auc_score(y, p)), "ece": expected_calibration_error(y, p),
            "specificity": d["specificity"], "sensitivity": d["sensitivity"]}


def ptq_excluding(model: nn.Module, calib, exclude) -> nn.Module:
    from torch.ao.quantization import QConfigMapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    mapping = QConfigMapping().set_global(perchannel_qconfig())
    for kind, target in exclude:
        if kind == "type":
            mapping = mapping.set_object_type(target, None)
        else:
            mapping = mapping.set_module_name(target, None)
    m = copy.deepcopy(model).cpu().eval()
    prepared = prepare_fx(m, mapping, (torch.randn(1, 3, 224, 224),))
    with torch.no_grad():
        for x, _ in calib:
            prepared(x)
    return convert_fx(prepared)


def main() -> None:
    parser = argparse.ArgumentParser(description="MobileNetV3-Small INT8 failure diagnostic (Amendment C).")
    parser.add_argument("--skip-d1", action="store_true")
    parser.add_argument("--only", choices=("d2", "d3"), default=None,
                        help="run only D2 or D3 and merge into the existing JSON (keeps D1)")
    args = parser.parse_args()
    if args.only:
        args.skip_d1 = True

    cfg = load_config("configs/patient_split/mobilenetv3.yaml")
    torch.backends.quantized.engine = BACKEND
    all_train, test_samples, splits = build_folds(cfg, 5, cfg.seed)
    train_idx, val_idx = splits[FOLD]
    train_samples = [all_train[i] for i in train_idx]
    val_samples = [all_train[i] for i in val_idx]
    calib_samples = random.Random(CALIB_SEED).sample(val_samples, min(CALIB_IMAGES, len(val_samples)))
    calib = loader(calib_samples, cfg)
    dl = {"val": loader(val_samples, cfg), "test": loader(test_samples, cfg)}
    y = {"val": np.array([s[1] for s in val_samples]), "test": np.array([s[1] for s in test_samples])}

    name = f"{cfg.experiment_name}_kfold{FOLD}"
    fp32, _ = load_checkpoint(Path(cfg.paths.models_dir) / f"{name}_best.pth", torch.device("cpu"))
    fp32.eval()
    z_fp = {s: logits(fp32, d).astype(np.float64) for s, d in dl.items()}
    t_fp32 = threshold_for_sensitivity(y["val"], sigmoid(z_fp["val"]))
    json_path = ensure_dir(OUT) / "mnv3_diagnostic.json"
    out: dict = json.loads(json_path.read_text()) if (args.only and json_path.exists()) else {}
    out.update({"fold": FOLD, "backend": BACKEND, "deployed_threshold_fp32": t_fp32,
                "FP32": {s: score(y[s], z_fp[s], t_fp32) for s in dl}})
    logger.info("FP32: %s", out["FP32"]["test"])

    se_blocks = [n for n, m in fp32.named_modules() if type(m).__name__ == "SqueezeExcitation"]
    hswish = [n for n, m in fp32.named_modules() if isinstance(m, nn.Hardswish)]
    # Addendum C.1: Hardswish must be excluded by module name (object-type exclusion had no
    # effect); Hardsigmoid is never quantized by FX, so excluding it is a no-op (kept as a record).
    groups = {
        "none (PTQ-perchannel)": [],
        "Hardswish in FP32 (by name)": [("name", n) for n in hswish],
        "SqueezeExcitation blocks in FP32": [("name", n) for n in se_blocks],
        "first conv block in FP32": [("name", "net.features.0")],
        "classifier head in FP32": [("name", "net.classifier")],
    }
    run_groups = args.only in (None, "d2")
    if args.only == "d3":
        groups = {}
    if run_groups:
        out["D2_notes"] = {
            "Hardsigmoid": "never quantized by FX (fixed-qparams op, qconfig ignored); SE gates are FP32 in every run",
            "Hardswish by object type": "first run's type-based exclusion had no effect (18/18 stayed INT8); "
                                        "superseded by name-based exclusion",
        }
        out["D2"] = {}
    for label, exclude in groups.items():
        t0 = time.time()
        try:
            q = ptq_excluding(fp32, calib, exclude)
            res = {s: score(y[s], logits(q, d).astype(np.float64), t_fp32) for s, d in dl.items()}
            res["status"] = "ok"
        except Exception as exc:  # noqa: BLE001 - report, don't substitute numbers
            res = {"status": f"failed: {exc!r}"}
        res["seconds"] = round(time.time() - t0, 1)
        out["D2"][label] = res
        logger.info("D2 %-34s %s", label, res.get("test", res["status"]))
        save_json(out, json_path)

    if args.only in (None, "d3"):
        n_blocks = len(fp32.net.features)
        out["D3"] = {}
        for k in range(n_blocks):
            keep_fp32 = [("name", f"net.features.{j}") for j in range(k + 1, n_blocks)] + [("name", "net.classifier")]
            q = ptq_excluding(fp32, calib, keep_fp32)
            res = {s: score(y[s], logits(q, d).astype(np.float64), t_fp32) for s, d in dl.items()}
            out["D3"][f"blocks 0..{k} INT8"] = res
            logger.info("D3 blocks 0..%-2d INT8: test AUC %.4f spec %.3f", k, res["test"]["auc"],
                        res["test"]["specificity"])
            save_json(out, json_path)

    if not args.skip_d1:
        from torch.ao.quantization import QConfigMapping
        from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx

        fold_seed = cfg.seed + FOLD
        seed_everything(fold_seed)
        data = build_dataloaders_from_samples(cfg, train_samples, val_samples, test_samples, seed=fold_seed)
        model = copy.deepcopy(fp32).cpu().train()
        for p in model.parameters():
            p.requires_grad_(True)
        qat = prepare_qat_fx(model, QConfigMapping().set_global(qat_qconfig()), (torch.randn(1, 3, 224, 224),))
        calibrate_activations(qat, calib)
        t0 = time.time()
        epoch_log = fine_tune(qat, data.train_loader, cfg.train.label_smoothing, f"{name}[diag]")
        qat.eval()
        fake = {s: score(y[s], logits(qat, d).astype(np.float64), t_fp32) for s, d in dl.items()}
        int8 = convert_fx(qat)
        conv = {s: score(y[s], logits(int8, d).astype(np.float64), t_fp32) for s, d in dl.items()}
        stored = np.load(f"results/patient_split/ptq/{name}.npz")
        reported = score(y["test"], stored["QAT__test"].astype(np.float64), t_fp32)
        out["D1"] = {"epoch_log": epoch_log, "seconds": round(time.time() - t0, 1),
                     "fake_quant_eval": fake, "converted_int8": conv,
                     "reported_qat_test_from_main_run": reported}
        logger.info("D1 fake-quant test %s | converted test %s | main-run QAT test %s",
                    fake["test"], conv["test"], reported)
        save_json(out, OUT / "mnv3_diagnostic.json")


if __name__ == "__main__":
    main()
