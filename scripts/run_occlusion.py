"""RQ3 of reports/RESEARCH_PROTOCOL.md: does INT8 quantization move the explanation away
from radiologist-marked lung opacity?

Occlusion sensitivity (gradient-free, so it runs on the *real* INT8 model):
a 32x32 patch set to the dataset-mean grey (0 after normalisation) slides with stride 16
over the 224x224 input (13x13 = 169 positions); the attribution of a pixel is the mean drop
in the pneumonia logit over all patches covering it. Identical procedure for FP32 and INT8.

Ground truth: RSNA "Lung Opacity" boxes (radiologist-drawn on 1024x1024 DICOMs; the PNGs
were resized directly to 224x224, so boxes scale by 224/1024).

Per image: box energy (share of positive attribution inside the union of boxes), pointing
hit (map maximum inside a box), box-area fraction (chance level), and FP32-vs-INT8 agreement
(Spearman over the 13x13 occlusion grid; IoU of the top-10% pixels).
Variants whose fold-0 test AUC < 0.90 are "collapsed" and excluded (§5.7).

Run (after scripts/analyze_ptq_study.py):
    python scripts/run_occlusion.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.transforms import build_eval_transform  # noqa: E402
from src.utils import ensure_dir, save_json  # noqa: E402

LABELS_CSV = Path("data/raw/rsna/stage_2_train_labels.csv")
PNG_DIR = Path("data/processed/rsna_external/PNEUMONIA")
SUBSET_CSV = Path("results/patient_split/rsna_subset_rq3.csv")
N_IMAGES, SEED = 300, 42
SCALE = 224 / 1024
PATCH, STRIDE, SIZE = 32, 16, 224
COLLAPSE_AUC = 0.90
MODELS = {"efficientnet_b0": "efficientnet_b0", "resnet18": "resnet18", "mobilenetv3_small": "mobilenetv3"}


def load_boxes() -> dict[str, list[tuple[float, float, float, float]]]:
    boxes: dict[str, list] = {}
    with LABELS_CSV.open() as fh:
        for row in csv.DictReader(fh):
            if row["Target"] == "1":
                boxes.setdefault(row["patientId"], []).append(
                    tuple(float(row[k]) * SCALE for k in ("x", "y", "width", "height")))
    return boxes


def rq3_subset(boxes: dict) -> list[str]:
    """300 Lung-Opacity patients (seed 42) that have a 224px PNG; written once, then re-read."""
    if SUBSET_CSV.exists():
        with SUBSET_CSV.open() as fh:
            return [r["patientId"] for r in csv.DictReader(fh)]
    available = sorted(pid for pid in boxes if (PNG_DIR / f"{pid}.png").exists())
    chosen = sorted(random.Random(SEED).sample(available, N_IMAGES))
    ensure_dir(SUBSET_CSV.parent)
    with SUBSET_CSV.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["patientId", "n_boxes"])
        w.writerows((pid, len(boxes[pid])) for pid in chosen)
    return chosen


def box_mask(bxs) -> np.ndarray:
    m = np.zeros((SIZE, SIZE), dtype=bool)
    for x, y, w, h in bxs:
        x0, y0 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
        x1, y1 = min(SIZE, int(np.ceil(x + w))), min(SIZE, int(np.ceil(y + h)))
        m[y0:y1, x0:x1] = True
    return m


POSITIONS = [(r, c) for r in range(0, SIZE - PATCH + 1, STRIDE) for c in range(0, SIZE - PATCH + 1, STRIDE)]
GRID = int(np.sqrt(len(POSITIONS)))


@torch.no_grad()
def occlusion(model, x: torch.Tensor, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (pixel attribution map 224x224, 13x13 grid of logit drops, base logit)."""
    base = float(model(x.to(device)).reshape(-1)[0])
    batch = x.repeat(len(POSITIONS), 1, 1, 1)
    for i, (r, c) in enumerate(POSITIONS):
        batch[i, :, r:r + PATCH, c:c + PATCH] = 0.0
    drops = []
    for chunk in torch.split(batch, 64):
        drops.append(base - model(chunk.to(device)).reshape(-1).float().cpu())
    drops = torch.cat(drops).numpy()
    acc = np.zeros((SIZE, SIZE))
    cnt = np.zeros((SIZE, SIZE))
    for d, (r, c) in zip(drops, POSITIONS):
        acc[r:r + PATCH, c:c + PATCH] += d
        cnt[r:r + PATCH, c:c + PATCH] += 1
    return acc / np.maximum(cnt, 1), drops.reshape(GRID, GRID), base


def image_metrics(amap: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    pos = np.clip(amap, 0, None)
    total = pos.sum()
    r, c = np.unravel_index(np.argmax(amap), amap.shape)
    return {
        "box_energy": float(pos[mask].sum() / total) if total > 0 else float("nan"),
        "pointing_hit": bool(mask[r, c]),
        "box_area_fraction": float(mask.mean()),
    }


def top_iou(a: np.ndarray, b: np.ndarray, q: float = 0.9) -> float:
    ta, tb = a >= np.quantile(a, q), b >= np.quantile(b, q)
    return float((ta & tb).sum() / max((ta | tb).sum(), 1))


def bootstrap_median_ci(v: np.ndarray, n: int = 2000) -> list[float]:
    rng = np.random.default_rng(SEED)
    meds = [np.median(rng.choice(v, len(v))) for _ in range(n)]
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ3 occlusion study.")
    parser.add_argument("--analysis", default="results/patient_split/analysis/ptq_analysis.json")
    parser.add_argument("--out", default="results/patient_split/rq3")
    parser.add_argument("--fold", type=int, default=0, help="Amendment F: folds 1-4 write to <out>/fold<k>/")
    parser.add_argument("--limit", type=int, default=None, help="debug: first N images only")
    args = parser.parse_args()

    analysis = json.loads(Path(args.analysis).read_text())
    boxes = load_boxes()
    pids = rq3_subset(boxes)[: args.limit]
    fold = args.fold
    out_dir = ensure_dir(Path(args.out) if fold == 0 else Path(args.out) / f"fold{fold}")
    fp32_device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"

    from PIL import Image

    report: dict[str, dict] = {"fold": fold, "n_images": len(pids), "patch": PATCH, "stride": STRIDE, "models": {}}
    for model_name, cfg_file in MODELS.items():
        ckpt = Path(f"models/patient_split/{model_name}_kfold{fold}_best.pth")
        if not ckpt.exists() or model_name not in analysis["per_fold"]:
            continue
        cfg = load_config(f"configs/patient_split/{cfg_file}.yaml")
        tf = build_eval_transform(cfg)
        fold0 = analysis["per_fold"][model_name][fold]["variants"]
        fp32, _ = load_checkpoint(ckpt, fp32_device)
        fp32.eval()
        variants = {"FP32": (fp32, fp32_device)}
        excluded = {}
        for v in ("PTQ-default", "PTQ-perchannel", "QAT"):
            art = Path(f"models/patient_split/ptq/{model_name}_kfold{fold}_{v}.pt")
            if not art.exists() or v not in fold0:
                continue
            auc = fold0[v]["test"]["auc"]
            if auc < COLLAPSE_AUC:
                excluded[v] = f"collapsed (fold-{fold} test AUC {auc:.4f})"
                continue
            variants[v] = (torch.jit.load(str(art)).eval(), torch.device("cpu"))

        maps: dict[str, list] = {v: [] for v in variants}
        grids: dict[str, list] = {v: [] for v in variants}
        rows = []
        for pid in pids:
            x = tf(Image.open(PNG_DIR / f"{pid}.png").convert("RGB")).unsqueeze(0)
            mask = box_mask(boxes[pid])
            row = {"patientId": pid}
            for v, (m, dev) in variants.items():
                amap, grid, base = occlusion(m, x, dev)
                maps[v].append(amap)
                grids[v].append(grid)
                row[v] = {"base_logit": base, **image_metrics(amap, mask)}
            rows.append(row)

        summary: dict[str, dict] = {"excluded_variants": excluded, "variants": {}}
        e_fp = np.array([r["FP32"]["box_energy"] for r in rows])
        for v in variants:
            e = np.array([r[v]["box_energy"] for r in rows])
            s = {
                "box_energy_median": float(np.nanmedian(e)),
                "box_energy_mean": float(np.nanmean(e)),
                "pointing_hit_rate": float(np.mean([r[v]["pointing_hit"] for r in rows])),
                "chance_box_area_median": float(np.median([r[v]["box_area_fraction"] for r in rows])),
            }
            if v != "FP32":
                ok = ~(np.isnan(e) | np.isnan(e_fp))
                diff = e[ok] - e_fp[ok]
                s["paired_n"] = int(ok.sum())
                s["box_energy_median_diff_vs_fp32"] = float(np.median(diff))
                s["box_energy_median_diff_ci95"] = bootstrap_median_ci(diff)
                s["wilcoxon_p"] = float(wilcoxon(e[ok], e_fp[ok]).pvalue)
                # Spearman is undefined when either 13x13 grid is constant (the model's output
                # did not change under any occlusion); count those images instead of hiding them.
                rhos = []
                n_const = 0
                for g, gf in zip(grids[v], grids["FP32"]):
                    if np.ptp(g) == 0 or np.ptp(gf) == 0:
                        n_const += 1
                        continue
                    rhos.append(spearmanr(g.ravel(), gf.ravel()).statistic)
                s["agreement_spearman_median"] = float(np.median(rhos)) if rhos else float("nan")
                s["agreement_spearman_n"] = len(rhos)
                s["n_constant_occlusion_grid"] = n_const
                s["n_no_positive_attribution"] = int(np.isnan(e).sum())
                s["agreement_top10_iou_median"] = float(np.median(
                    [top_iou(a, b) for a, b in zip(maps[v], maps["FP32"])]))
            summary["variants"][v] = s
        report["models"][model_name] = summary
        save_json(rows, out_dir / f"{model_name}_per_image.json")
        np.savez_compressed(
            out_dir / f"{model_name}_grids.npz",
            patient_ids=np.array(pids),
            **{f"{v}__grid": np.stack(grids[v]) for v in variants},
        )
        print(model_name, json.dumps(summary, indent=1))
    save_json(report, out_dir / "rq3_summary.json")


if __name__ == "__main__":
    main()
