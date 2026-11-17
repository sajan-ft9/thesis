"""Step 2 of RESEARCH_PROTOCOL.md: produce FP32 / PTQ-default / PTQ-perchannel outputs.

For every patient-split k-fold checkpoint of one model this script:

1. rebuilds that fold's patient-clean validation set exactly as in training
   (``run_kfold_cv.build_folds``),
2. builds two static INT8 PTQ variants (protocol §5.2), calibrated on a seeded random
   sample of 512 validation images (§5.2, amendment A),
3. stores raw logits of every variant on the fold's validation set, the official test
   set and the fixed RSNA subset (§4) in ``<out>/<model>_kfold<k>.npz``.

No metric, threshold or statistic is computed here — that is done by
``scripts/analyze_ptq_study.py`` so every decision rule lives in one place.
Fold-0 INT8 models are also saved (TorchScript) for the efficiency and occlusion steps.

Run:
    python scripts/run_ptq_study.py --config configs/patient_split/efficientnet_b0.yaml
"""

from __future__ import annotations

import argparse
import copy
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_kfold_cv import build_folds  # noqa: E402

from src.config import add_config_cli_args, config_from_cli  # noqa: E402
from src.dataset import ChestXRayDataset, Sample, scan_split  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.quantize import pick_backend, static_quantize  # noqa: E402
from src.transforms import build_eval_transform  # noqa: E402
from src.utils import ensure_dir, get_logger, save_json  # noqa: E402

logger = get_logger("ptq_study")

RSNA_DIR = Path("data/processed/rsna_external")
RSNA_SUBSET_CSV = Path("results/patient_split/rsna_subset_rq1.csv")
RSNA_PER_CLASS = 1000
SUBSET_SEED = 42
CALIB_IMAGES = 512
CALIB_SEED = 42
BATCH = 32
VARIANTS = ("FP32", "PTQ-default", "PTQ-perchannel")


def rsna_subset() -> list[Sample]:
    """Fixed RQ1/RQ2 external subset: 1,000 NORMAL + 1,000 PNEUMONIA patients, seed 42.

    Written once; later runs re-read the CSV so every model/fold sees identical images.
    """
    if RSNA_SUBSET_CSV.exists():
        with RSNA_SUBSET_CSV.open() as fh:
            return [(row["path"], int(row["label"])) for row in csv.DictReader(fh)]
    pool = scan_split(RSNA_DIR)
    rng = random.Random(SUBSET_SEED)
    chosen: list[Sample] = []
    for label in (0, 1):
        cls = sorted(s for s in pool if s[1] == label)
        chosen += rng.sample(cls, RSNA_PER_CLASS)
    chosen.sort()
    ensure_dir(RSNA_SUBSET_CSV.parent)
    with RSNA_SUBSET_CSV.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "label"])
        writer.writerows(chosen)
    logger.info("Wrote RSNA subset (%d images) to %s", len(chosen), RSNA_SUBSET_CSV)
    return chosen


def loader(samples: list[Sample], cfg) -> DataLoader:
    ds = ChestXRayDataset(samples, build_eval_transform(cfg))
    return DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=cfg.data.num_workers)


@torch.no_grad()
def logits(model: torch.nn.Module, dl: DataLoader) -> np.ndarray:
    model.eval()
    out = [model(x).reshape(-1).float().cpu() for x, _ in dl]
    return torch.cat(out).numpy().astype(np.float32)


def ptq_default(model: torch.nn.Module, calib: DataLoader, backend: str) -> torch.nn.Module:
    """FX static PTQ with PyTorch's default qconfig mapping (as in Ozdemir & Li, 2026)."""
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    torch.backends.quantized.engine = backend
    m = copy.deepcopy(model).cpu().eval()
    prepared = prepare_fx(m, get_default_qconfig_mapping(backend), (torch.randn(1, 3, 224, 224),))
    with torch.no_grad():
        for x, _ in calib:
            prepared(x)
    return convert_fx(prepared)


def save_int8(model: torch.nn.Module, path: Path) -> str:
    try:
        torch.jit.save(torch.jit.script(model), str(path))
    except Exception:  # noqa: BLE001 - scripting is best effort; trace as fallback
        torch.jit.save(torch.jit.trace(model, torch.randn(1, 3, 224, 224)), str(path))
    return str(path)


def run_fold(cfg, fold: int, all_train, test_samples, split, rsna, out_dir: Path, backend: str) -> dict:
    name = f"{cfg.experiment_name}_kfold{fold}"
    ckpt = Path(cfg.paths.models_dir) / f"{name}_best.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint {ckpt} (has training finished?)")
    t0 = time.time()
    _, val_idx = split
    val_samples = [all_train[i] for i in val_idx]

    calib_samples = random.Random(CALIB_SEED).sample(val_samples, min(CALIB_IMAGES, len(val_samples)))
    calib = loader(calib_samples, cfg)
    sets = {"val": val_samples, "test": test_samples, "rsna": rsna}
    loaders = {k: loader(v, cfg) for k, v in sets.items()}

    model, _ = load_checkpoint(ckpt, torch.device("cpu"))
    model.eval()
    variants: dict[str, torch.nn.Module] = {"FP32": model}
    status: dict[str, str] = {"FP32": "ok"}
    for vname, build in (
        ("PTQ-default", lambda: ptq_default(model, calib, backend)),
        ("PTQ-perchannel", lambda: static_quantize(model, calib, backend, cfg.data.img_size, len(calib))),
    ):
        try:
            variants[vname] = build()
            status[vname] = "ok"
        except Exception as exc:  # noqa: BLE001 - record the failure honestly, never substitute numbers
            status[vname] = f"failed: {exc!r}"
            logger.warning("%s %s failed: %s", name, vname, exc)

    arrays: dict[str, np.ndarray] = {}
    for split_name, samples in sets.items():
        arrays[f"labels__{split_name}"] = np.array([s[1] for s in samples], dtype=np.int8)
        arrays[f"paths__{split_name}"] = np.array([s[0] for s in samples])
    for vname, m in variants.items():
        for split_name, dl in loaders.items():
            arrays[f"{vname}__{split_name}"] = logits(m, dl)
    np.savez_compressed(out_dir / f"{name}.npz", **arrays)

    saved = {}
    if fold == 0:
        art_dir = ensure_dir(Path(cfg.paths.models_dir) / "ptq")
        for vname, m in variants.items():
            if vname != "FP32":
                saved[vname] = save_int8(m, art_dir / f"{name}_{vname}.pt")

    info = {
        "model": cfg.experiment_name,
        "fold": fold,
        "checkpoint": str(ckpt),
        "backend": backend,
        "calibration_images": len(calib_samples),
        "n": {k: len(v) for k, v in sets.items()},
        "variant_status": status,
        "saved_int8_artifacts": saved,
        "seconds": round(time.time() - t0, 1),
        "torch": torch.__version__,
    }
    save_json(info, out_dir / f"{name}.json")
    logger.info("%s done in %.0fs: %s", name, info["seconds"], status)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="PTQ study (protocol step 2): raw outputs per fold.")
    add_config_cli_args(parser)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--only-fold", type=int, default=None)
    parser.add_argument("--out", default="results/patient_split/ptq")
    args = parser.parse_args()
    cfg = config_from_cli(args)
    if not cfg.data.group_by_patient:
        raise SystemExit("Refusing to run: protocol requires a patient-split config (configs/patient_split/*).")

    torch.manual_seed(0)
    backend = pick_backend(cfg.quantize.backend)
    out_dir = ensure_dir(args.out)
    all_train, test_samples, splits = build_folds(cfg, args.folds, cfg.seed)
    rsna = rsna_subset()
    folds = [args.only_fold] if args.only_fold is not None else range(args.folds)
    for fold in folds:
        run_fold(cfg, fold, all_train, test_samples, splits[fold], rsna, out_dir, backend)


if __name__ == "__main__":
    main()
