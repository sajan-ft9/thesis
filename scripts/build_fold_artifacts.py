"""Amendment F: build and save INT8 artefacts for folds 1-4 (fold 0 already exists).

* PTQ (EfficientNet-B0 per-channel; ResNet-18 default and per-channel): rebuilt with the same
  seeded calibration sample as the main study, saved as TorchScript, and checked against the
  stored test logits in results/patient_split/ptq/ (max absolute difference reported).
* EfficientNet-B0 QAT: re-run with the protocol procedure (scripts/run_qat.py) into
  results/patient_split/ptq_rerun/ so the reported QAT results are not replaced; the model is
  saved and its test AUC is compared with the original run.

Run:  python scripts/build_fold_artifacts.py
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_kfold_cv import build_folds  # noqa: E402
from run_ptq_study import (  # noqa: E402
    CALIB_IMAGES,
    CALIB_SEED,
    loader,
    logits,
    ptq_default,
    rsna_subset,
    save_int8,
)
from run_qat import run_fold as qat_run_fold  # noqa: E402

from src.config import load_config  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.quantize import static_quantize  # noqa: E402

R = ROOT / "results/patient_split"
ART = ROOT / "models/patient_split/ptq"
RERUN = R / "ptq_rerun"
PTQ = {"efficientnet_b0": ["PTQ-perchannel"], "resnet18": ["PTQ-default", "PTQ-perchannel"]}
CFG = {"efficientnet_b0": "efficientnet_b0", "resnet18": "resnet18"}


def sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=np.float64)))


def main() -> None:
    torch.backends.quantized.engine = "qnnpack"
    report: dict = {"ptq": {}, "qat": {}}
    for model, variants in PTQ.items():
        cfg = load_config(f"configs/patient_split/{CFG[model]}.yaml")
        all_train, test, splits = build_folds(cfg, 5, cfg.seed)
        test_dl = loader(test, cfg)
        for k in range(1, 5):
            val = [all_train[i] for i in splits[k][1]]
            calib = loader(random.Random(CALIB_SEED).sample(val, min(CALIB_IMAGES, len(val))), cfg)
            fp32, _ = load_checkpoint(f"models/patient_split/{model}_kfold{k}_best.pth", torch.device("cpu"))
            fp32.eval()
            stored = np.load(R / f"ptq/{model}_kfold{k}.npz")
            for v in variants:
                q = ptq_default(fp32, calib, "qnnpack") if v == "PTQ-default" else \
                    static_quantize(fp32, calib, "qnnpack", cfg.data.img_size, len(calib))
                z = logits(q, test_dl)
                diff = float(np.abs(z - stored[f"{v}__test"]).max())
                save_int8(q, ART / f"{model}_kfold{k}_{v}.pt")
                report["ptq"][f"{model}/fold{k}/{v}"] = {"max_abs_logit_diff_vs_stored": diff}
                print(f"PTQ {model} fold {k} {v}: max |logit diff| vs stored = {diff:.2e}", flush=True)

    cfg = load_config("configs/patient_split/efficientnet_b0.yaml")
    all_train, test, splits = build_folds(cfg, 5, cfg.seed)
    rsna = rsna_subset()
    RERUN.mkdir(parents=True, exist_ok=True)
    for k in range(1, 5):
        name = f"efficientnet_b0_kfold{k}"
        shutil.copy(R / f"ptq/{name}.npz", RERUN / f"{name}.npz")  # rerun writes QAT keys into the copy
        qat_run_fold(cfg, k, all_train, test, splits[k], rsna, RERUN, save_artifact=True)
        orig = np.load(R / f"ptq/{name}.npz")
        new = np.load(RERUN / f"{name}.npz")
        y = orig["labels__test"].astype(int)
        a0, a1 = roc_auc_score(y, sig(orig["QAT__test"])), roc_auc_score(y, sig(new["QAT__test"]))
        report["qat"][name] = {"auc_original": a0, "auc_rerun": a1}
        print(f"QAT {name}: test AUC original {a0:.4f} | rerun {a1:.4f}", flush=True)
        (R / "analysis/fold_artifacts.json").write_text(json.dumps(report, indent=2))
    (R / "analysis/fold_artifacts.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
