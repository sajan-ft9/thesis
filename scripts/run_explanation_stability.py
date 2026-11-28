"""Amendment D-1 of reports/RESEARCH_PROTOCOL.md: in-domain explanation stability.

FP32-vs-INT8 occlusion-map agreement on the official Kermany test set (seeded stratified
sample of 300 images, 150 per class, seed 42), fold 0, every non-collapsed INT8 variant.
Occlusion settings and agreement metrics are identical to RQ3 (scripts/run_occlusion.py):
Spearman correlation over the 13x13 occlusion grid (images where either grid is constant
are excluded and counted) and IoU of the top-10% pixels. Medians with 95% bootstrap CIs.

Run (after scripts/analyze_ptq_study.py):
    python scripts/run_explanation_stability.py
"""

from __future__ import annotations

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

from run_occlusion import COLLAPSE_AUC, MODELS, bootstrap_median_ci, occlusion, top_iou  # noqa: E402

from src.config import load_config  # noqa: E402
from src.dataset import scan_split  # noqa: E402
from src.inference import load_checkpoint  # noqa: E402
from src.transforms import build_eval_transform  # noqa: E402
from src.utils import ensure_dir, get_logger, save_json  # noqa: E402

logger = get_logger("expl_stability")
N_PER_CLASS, SEED = 150, 42
OUT = Path("results/patient_split/explanation_stability")


def sample_test(cfg) -> list[tuple[str, int]]:
    test = scan_split(Path(cfg.data.root) / cfg.data.test_dirname)
    rng = random.Random(SEED)
    chosen = []
    for label in (0, 1):
        chosen += rng.sample(sorted(s for s in test if s[1] == label), N_PER_CLASS)
    return sorted(chosen)


def main() -> None:
    analysis = json.loads(Path("results/patient_split/analysis/ptq_analysis.json").read_text())
    fp32_device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    out_dir = ensure_dir(OUT)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--only", default=None, help="model/variant, e.g. efficientnet_b0/PTQ-perchannel")
    ap.add_argument("--ignore-collapse", action="store_true",
                    help="sensitivity analysis only: include variants below COLLAPSE_AUC (separate output file)")
    args = ap.parse_args()
    fold = args.fold
    only_m, only_v = args.only.split("/") if args.only else (None, None)
    report: dict = {"n_images": 2 * N_PER_CLASS, "seed": SEED, "fold": fold, "models": {}}

    for model_name, cfg_file in MODELS.items():
        if only_m and model_name != only_m:
            continue
        cfg = load_config(f"configs/patient_split/{cfg_file}.yaml")
        samples = sample_test(cfg)
        tf = build_eval_transform(cfg)
        fold0 = analysis["per_fold"][model_name][fold]["variants"]
        fp32, _ = load_checkpoint(Path(f"models/patient_split/{model_name}_kfold{fold}_best.pth"), fp32_device)
        fp32.eval()
        variants, excluded = {}, {}
        for v in ("PTQ-default", "PTQ-perchannel", "QAT"):
            art = Path(f"models/patient_split/ptq/{model_name}_kfold{fold}_{v}.pt")
            if not art.exists() or v not in fold0 or (only_v and v != only_v):
                continue
            if fold0[v]["test"]["auc"] < COLLAPSE_AUC and not args.ignore_collapse:
                excluded[v] = f"collapsed (fold-{fold} test AUC {fold0[v]['test']['auc']:.4f})"
                continue
            variants[v] = torch.jit.load(str(art)).eval()
        if not variants:
            report["models"][model_name] = {"excluded_variants": excluded, "variants": {}}
            continue

        grids = {v: [] for v in ["FP32", *variants]}
        maps = {v: [] for v in ["FP32", *variants]}
        for path, _ in samples:
            x = tf(Image.open(path).convert("RGB")).unsqueeze(0)
            amap, grid, _ = occlusion(fp32, x, fp32_device)
            maps["FP32"].append(amap)
            grids["FP32"].append(grid)
            for v, m in variants.items():
                amap, grid, _ = occlusion(m, x, torch.device("cpu"))
                maps[v].append(amap)
                grids[v].append(grid)

        summary = {"excluded_variants": excluded, "variants": {}}
        for v in variants:
            rhos, n_const = [], 0
            for g, gf in zip(grids[v], grids["FP32"]):
                if np.ptp(g) == 0 or np.ptp(gf) == 0:
                    n_const += 1
                    continue
                rhos.append(spearmanr(g.ravel(), gf.ravel()).statistic)
            ious = np.array([top_iou(a, b) for a, b in zip(maps[v], maps["FP32"])])
            rhos = np.array(rhos)
            summary["variants"][v] = {
                "spearman_median": float(np.median(rhos)), "spearman_ci95": bootstrap_median_ci(rhos),
                "spearman_n": int(len(rhos)), "n_constant_grid": n_const,
                "top10_iou_median": float(np.median(ious)), "top10_iou_ci95": bootstrap_median_ci(ious),
            }
            logger.info("%s %s rho %.3f %s IoU %.3f", model_name, v, summary["variants"][v]["spearman_median"],
                        [round(c, 3) for c in summary["variants"][v]["spearman_ci95"]],
                        summary["variants"][v]["top10_iou_median"])
        report["models"][model_name] = summary
        tag = "" if fold == 0 else f"_fold{fold}"
        if args.ignore_collapse:
            tag += "_sensitivity"
        np.savez_compressed(out_dir / f"{model_name}_grids{tag}.npz", paths=np.array([p for p, _ in samples]),
                            **{f"{v}__grid": np.stack(grids[v]) for v in grids})
        save_json(report, out_dir / f"explanation_stability_kermany{tag}.json")


if __name__ == "__main__":
    main()
