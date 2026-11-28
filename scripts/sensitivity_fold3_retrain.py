"""Amendment F sensitivity analysis: EfficientNet-B0 fold 3 retrained.

In the protocol run, EfficientNet-B0 fold 3 early-stopped at epoch 9, one epoch after the
backbone was unfrozen (epoch 8), because the patience counter was not reset at the unfreeze;
its checkpoint is from epoch 2 (frozen backbone). It is the only one of the 15 FP32 models
stopped before fine-tuning could run. This script retrains that fold with the counter reset at
the unfreeze (everything else unchanged: same split, seed, recipe and checkpoint-selection rule)
and repeats PTQ, QAT, the pre-specified analysis and the Kermany explanation agreement.

All outputs go to separate locations; the reported (protocol) results are not replaced:
    models/patient_split/sensitivity_f3/
    results/patient_split/sensitivity_f3/

Run:  python scripts/sensitivity_fold3_retrain.py
"""

from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_ptq_study import analyze_fold  # noqa: E402
from run_explanation_stability import sample_test  # noqa: E402
from run_kfold_cv import build_folds  # noqa: E402
from run_occlusion import bootstrap_median_ci, occlusion  # noqa: E402
from run_ptq_study import CALIB_IMAGES, CALIB_SEED, loader, rsna_subset, save_int8  # noqa: E402
from run_ptq_study import run_fold as ptq_run_fold  # noqa: E402
from run_qat import run_fold as qat_run_fold  # noqa: E402

from src.config import load_config  # noqa: E402
from src.dataset import build_dataloaders_from_samples  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.quantize import static_quantize  # noqa: E402
from src.train import train  # noqa: E402
from src.transforms import build_eval_transform  # noqa: E402
from src.utils import ensure_dir, get_logger, save_json  # noqa: E402

logger = get_logger("sens_f3")
FOLD = 3
MODELS_DIR = "models/patient_split/sensitivity_f3"
OUT = ROOT / "results/patient_split/sensitivity_f3"


def main() -> None:
    cfg = load_config("configs/patient_split/efficientnet_b0.yaml")
    cfg.paths.models_dir = MODELS_DIR
    cfg.paths.results_dir = str(OUT)
    cfg.train.reset_patience_on_unfreeze = True
    out = ensure_dir(OUT)
    all_train, test, splits = build_folds(cfg, 5, cfg.seed)
    train_idx, val_idx = splits[FOLD]
    train_s = [all_train[i] for i in train_idx]
    val_s = [all_train[i] for i in val_idx]

    # 1. FP32 training (as scripts/run_kfold_cv.py, fold 3).
    cf = copy.deepcopy(cfg)
    cf.experiment_name = f"{cfg.experiment_name}_kfold{FOLD}"
    cf.seed = cfg.seed + FOLD
    data = build_dataloaders_from_samples(cf, train_s, val_s, test, seed=cf.seed)
    summary = train(cf, data=data)
    logger.info("retrained fold %d: best epoch %d", FOLD, summary["best_epoch"])

    # 2. PTQ (same calibration sample) and 3. QAT (same procedure), outputs in OUT.
    torch.backends.quantized.engine = "qnnpack"
    rsna = rsna_subset()
    ptq_run_fold(cfg, FOLD, all_train, test, splits[FOLD], rsna, out, "qnnpack")
    fp32, _ = load_checkpoint(Path(MODELS_DIR) / f"{cf.experiment_name}_best.pth", torch.device("cpu"))
    fp32.eval()
    calib = loader(random.Random(CALIB_SEED).sample(val_s, min(CALIB_IMAGES, len(val_s))), cfg)
    save_int8(static_quantize(fp32, calib, "qnnpack", cfg.data.img_size, len(calib)),
              ensure_dir(Path(MODELS_DIR) / "ptq") / f"{cf.experiment_name}_PTQ-perchannel.pt")
    qat_run_fold(cfg, FOLD, all_train, test, splits[FOLD], rsna, out, save_artifact=True)

    # 4. Pre-specified per-fold analysis (same rules as scripts/analyze_ptq_study.py).
    fold_result = analyze_fold(out / f"{cf.experiment_name}.npz")

    # 5. Kermany explanation agreement (same images and settings as Amendment D-1).
    mcfg = load_config("configs/patient_split/efficientnet_b0.yaml")
    tf = build_eval_transform(mcfg)
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    fp32_dev, _ = load_checkpoint(Path(MODELS_DIR) / f"{cf.experiment_name}_best.pth", dev)
    fp32_dev.eval()
    ints = {v: torch.jit.load(str(Path(MODELS_DIR) / "ptq" / f"{cf.experiment_name}_{v}.pt")).eval()
            for v in ("PTQ-perchannel", "QAT")}
    grids = {v: [] for v in ["FP32", *ints]}
    for path, _ in sample_test(mcfg):
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0)
        grids["FP32"].append(occlusion(fp32_dev, x, dev)[1])
        for v, m in ints.items():
            grids[v].append(occlusion(m, x, torch.device("cpu"))[1])
    agree = {}
    for v in ints:
        rhos = np.array([spearmanr(g.ravel(), f.ravel()).statistic for g, f in zip(grids[v], grids["FP32"])
                         if np.ptp(g) > 0 and np.ptp(f) > 0])
        agree[v] = {"spearman_median": float(np.median(rhos)), "spearman_ci95": bootstrap_median_ci(rhos),
                    "spearman_n": int(len(rhos))}
        logger.info("Kermany agreement %s rho %.3f", v, agree[v]["spearman_median"])

    save_json({"fold": FOLD, "reset_patience_on_unfreeze": True, "best_epoch": summary["best_epoch"],
               "analysis": fold_result, "kermany_agreement": agree}, out / "sensitivity_f3_summary.json")
    print(json.dumps({"best_epoch": summary["best_epoch"], "agreement": agree}, indent=1, default=str))


if __name__ == "__main__":
    main()
