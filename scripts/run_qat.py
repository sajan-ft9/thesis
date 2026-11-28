"""Step 3 of reports/RESEARCH_PROTOCOL.md (RQ4b): quantization-aware training.

Per fold (§5.5): start from that fold's FP32 checkpoint, insert fake quantization
(per-channel symmetric INT8 weights, histogram activation observers — the PTQ-perchannel
configuration). Activation ranges are first calibrated, with fake quantization off, on the
same seeded 512 validation images as PTQ, then kept fixed (a histogram observer per training
step is impractically slow, and moving-average min/max ranges set from one augmented batch
gave a broken start: train loss 2.73 vs 0.20 FP32 in a smoke test). Then fine-tune 3 epochs
with the training loss and augmentation (AdamW, lr 1e-5, weight decay 1e-4, grad clip 1.0);
BatchNorm statistics frozen after epoch 1, weight observers frozen after epoch 2; convert to
a real INT8 model on ``qnnpack``. QAT therefore starts exactly where PTQ-perchannel ends, so
any change is due to the training. Only the *converted* model is evaluated.

Outputs are appended as variant ``QAT`` to the fold's existing
``results/patient_split/ptq/<model>_kfold<k>.npz`` (same val/test/RSNA images, checked),
so ``scripts/analyze_ptq_study.py`` picks QAT up with the same pre-specified rules.
Fold 0 also saves ``models/patient_split/ptq/<model>_kfold0_QAT.pt`` for the efficiency
and occlusion steps. Fake quantization is not implemented on Apple MPS, so this runs on CPU.

Run (timing gate first, protocol §5.5):
    python scripts/run_qat.py --config configs/patient_split/efficientnet_b0.yaml --only-fold 0
"""

from __future__ import annotations

import argparse
import copy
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

from run_kfold_cv import build_folds  # noqa: E402
from run_ptq_study import CALIB_IMAGES, CALIB_SEED, loader, logits, rsna_subset, save_int8  # noqa: E402

from src.config import add_config_cli_args, config_from_cli  # noqa: E402
from src.dataset import build_dataloaders_from_samples  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.train import SmoothBCELoss  # noqa: E402
from src.utils import ensure_dir, get_logger, load_json, save_json, seed_everything  # noqa: E402

logger = get_logger("qat")

EPOCHS = 3
LR = 1e-5
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
FREEZE_BN_AFTER = 1   # epochs completed
FREEZE_OBS_AFTER = 2  # epochs completed
BACKEND = "qnnpack"


def qat_qconfig():
    from torch.ao.quantization import FakeQuantize, QConfig
    from torch.ao.quantization.observer import HistogramObserver, MovingAveragePerChannelMinMaxObserver

    return QConfig(
        activation=FakeQuantize.with_args(
            observer=HistogramObserver, quant_min=0, quant_max=255,
            dtype=torch.quint8, reduce_range=False),
        weight=FakeQuantize.with_args(
            observer=MovingAveragePerChannelMinMaxObserver, quant_min=-128, quant_max=127,
            dtype=torch.qint8, qscheme=torch.per_channel_symmetric, ch_axis=0),
    )


def calibrate_activations(qat: nn.Module, calib) -> int:
    """Fit activation ranges (fake-quant off, eval-mode BN), then freeze them.

    Weight observers stay enabled so weight ranges follow the fine-tuning until §5.5's
    freeze point. Returns the number of activation fake-quant modules frozen.
    """
    from torch.ao.quantization import FakeQuantizeBase, disable_fake_quant, enable_fake_quant, enable_observer

    qat.eval()
    qat.apply(enable_observer)
    qat.apply(disable_fake_quant)
    with torch.no_grad():
        for imgs, _ in calib:
            qat(imgs)
    qat.apply(enable_fake_quant)
    frozen = 0
    for name, mod in qat.named_modules():
        if isinstance(mod, FakeQuantizeBase) and not name.endswith("weight_fake_quant"):
            mod.disable_observer()
            frozen += 1
    qat.train()
    return frozen


def fine_tune(qat: nn.Module, train_loader, label_smoothing: float, name: str) -> list[dict]:
    """The §5.5 QAT fine-tuning loop (shared with scripts/diagnose_mnv3_quant.py)."""
    from torch.ao.nn.intrinsic.qat import freeze_bn_stats
    from torch.ao.quantization import disable_observer

    criterion = SmoothBCELoss(label_smoothing)
    optimizer = torch.optim.AdamW(qat.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    epoch_log = []
    for epoch in range(EPOCHS):
        if epoch >= FREEZE_BN_AFTER:
            qat.apply(freeze_bn_stats)
        if epoch >= FREEZE_OBS_AFTER:
            qat.apply(disable_observer)
        t0, total, n = time.time(), 0.0, 0
        for imgs, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(qat(imgs).reshape(-1), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(qat.parameters(), GRAD_CLIP)
            optimizer.step()
            total += loss.item() * imgs.size(0)
            n += imgs.size(0)
        epoch_log.append({"epoch": epoch + 1, "train_loss": total / n, "seconds": round(time.time() - t0, 1),
                          "bn_frozen": epoch >= FREEZE_BN_AFTER, "observers_frozen": epoch >= FREEZE_OBS_AFTER})
        logger.info("%s QAT epoch %d/%d loss %.4f (%.0fs)", name, epoch + 1, EPOCHS, total / n, time.time() - t0)
    return epoch_log


def run_fold(cfg, fold: int, all_train, test_samples, split, rsna, out_dir: Path,
             save_artifact: bool | None = None) -> dict:
    from torch.ao.quantization import QConfigMapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx

    name = f"{cfg.experiment_name}_kfold{fold}"
    npz_path = out_dir / f"{name}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"{npz_path} missing — run scripts/run_ptq_study.py first")
    ckpt = Path(cfg.paths.models_dir) / f"{name}_best.pth"
    t_start = time.time()
    fold_seed = cfg.seed + fold
    seed_everything(fold_seed)

    train_idx, val_idx = split
    train_samples = [all_train[i] for i in train_idx]
    val_samples = [all_train[i] for i in val_idx]
    data = build_dataloaders_from_samples(cfg, train_samples, val_samples, test_samples, seed=fold_seed)

    torch.backends.quantized.engine = BACKEND
    fp32, _ = load_checkpoint(ckpt, torch.device("cpu"))
    model = copy.deepcopy(fp32).cpu().train()
    for p in model.parameters():
        p.requires_grad_(True)
    qat = prepare_qat_fx(model, QConfigMapping().set_global(qat_qconfig()), (torch.randn(1, 3, 224, 224),))
    calib_samples = random.Random(CALIB_SEED).sample(val_samples, min(CALIB_IMAGES, len(val_samples)))
    n_frozen = calibrate_activations(qat, loader(calib_samples, cfg))
    logger.info("%s: calibrated and froze %d activation quantizers on %d validation images",
                name, n_frozen, len(calib_samples))

    epoch_log = fine_tune(qat, data.train_loader, cfg.train.label_smoothing, name)

    qat.eval()
    int8 = convert_fx(qat)
    train_seconds = time.time() - t_start

    stored = dict(np.load(npz_path, allow_pickle=False))
    sets = {"val": val_samples, "test": test_samples, "rsna": rsna}
    for split_name, samples in sets.items():
        if list(stored[f"paths__{split_name}"]) != [s[0] for s in samples]:
            raise RuntimeError(f"{split_name} images differ from the PTQ run for {name} — refusing to mix")
        stored[f"QAT__{split_name}"] = logits(int8, loader(samples, cfg))
    np.savez_compressed(npz_path, **stored)

    saved = None
    if (fold == 0) if save_artifact is None else save_artifact:
        saved = save_int8(int8, ensure_dir(Path(cfg.paths.models_dir) / "ptq") / f"{name}_QAT.pt")

    info_path = out_dir / f"{name}.json"
    info = load_json(info_path) if info_path.exists() else {}
    info.setdefault("variant_status", {})["QAT"] = "ok"
    info["qat"] = {
        "epochs": EPOCHS, "lr": LR, "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP,
        "activation_calibration_images": len(calib_samples), "activation_quantizers_frozen": n_frozen,
        "freeze_bn_after_epoch": FREEZE_BN_AFTER, "freeze_observers_after_epoch": FREEZE_OBS_AFTER,
        "backend": BACKEND, "device": "cpu", "threads": torch.get_num_threads(),
        "epoch_log": epoch_log, "train_plus_convert_seconds": round(train_seconds, 1),
        "total_seconds": round(time.time() - t_start, 1), "saved_artifact": saved,
    }
    save_json(info, info_path)
    logger.info("%s QAT done: %.0f s total (gate: <= 3600 s)", name, info["qat"]["total_seconds"])
    return info["qat"]


def main() -> None:
    parser = argparse.ArgumentParser(description="QAT (protocol step 3).")
    add_config_cli_args(parser)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--only-fold", type=int, default=None)
    parser.add_argument("--out", default="results/patient_split/ptq")
    args = parser.parse_args()
    cfg = config_from_cli(args)
    if not cfg.data.group_by_patient:
        raise SystemExit("Refusing to run: protocol requires a patient-split config (configs/patient_split/*).")

    all_train, test_samples, splits = build_folds(cfg, args.folds, cfg.seed)
    rsna = rsna_subset()
    folds = [args.only_fold] if args.only_fold is not None else range(args.folds)
    for fold in folds:
        run_fold(cfg, fold, all_train, test_samples, splits[fold], rsna, Path(args.out))


if __name__ == "__main__":
    main()
