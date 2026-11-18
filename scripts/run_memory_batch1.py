"""Amendment D-2 of reports/RESEARCH_PROTOCOL.md: single-image (batch-1) memory.

For every fold-0 deployable artefact (TorchScript FP32 / PTQ-default / PTQ-perchannel / QAT,
as written by run_ptq_study.py, run_qat.py and run_efficiency.py), in a fresh process:
  (a) model memory  = peak-RSS increase caused by loading the model;
  (b) inference     = further peak-RSS increase during batch-1 inference over 100 test images.
Peak RSS is the kernel high-water mark (ru_maxrss). 5 repeats per artefact in separate
processes; median and range. The 1-minute load average is recorded before and after.

Run:  python scripts/run_memory_batch1.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ART_DIR = Path("models/patient_split/ptq")
OUT = Path("results/patient_split/efficiency/memory_batch1.json")
CONFIGS = {"efficientnet_b0": "efficientnet_b0", "resnet18": "resnet18", "mobilenetv3_small": "mobilenetv3"}
N_IMAGES = 100


def worker(artifact: str, config: str) -> dict:
    import torch
    from PIL import Image

    from src.benchmarking import peak_rss_mb
    from src.config import load_config
    from src.dataset import scan_split
    from src.transforms import build_eval_transform

    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    cfg = load_config(config)
    tf = build_eval_transform(cfg)
    paths = [p for p, _ in scan_split(Path(cfg.data.root) / cfg.data.test_dirname)][:N_IMAGES]
    images = [tf(Image.open(p).convert("RGB")).unsqueeze(0) for p in paths]  # decoded before baseline
    base = peak_rss_mb()
    model = torch.jit.load(artifact).eval()
    after_load = peak_rss_mb()
    with torch.no_grad():
        for x in images:
            model(x)
    after_inf = peak_rss_mb()
    return {"model_load_mb": round(after_load - base, 1), "batch1_inference_mb": round(after_inf - after_load, 1),
            "total_mb": round(after_inf - base, 1)}


def load1() -> float:
    return float(os.getloadavg()[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-1 memory (Amendment D-2).")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker)))
        return

    out = {"n_images": N_IMAGES, "repeats": args.repeats, "load1_start": load1(), "models": {}}
    for model_name, cfg_file in CONFIGS.items():
        out["models"][model_name] = {}
        for art in sorted(ART_DIR.glob(f"{model_name}_kfold0_*.pt")):
            variant = art.stem.split("_kfold0_", 1)[1]
            runs = []
            for _ in range(args.repeats):
                res = subprocess.run([sys.executable, __file__, "--worker", str(art),
                                      f"configs/patient_split/{cfg_file}.yaml"],
                                     capture_output=True, text=True, check=True, cwd=ROOT)
                runs.append(json.loads(res.stdout.strip().splitlines()[-1]))
            entry = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
            entry.update({f"{k}_range": [min(r[k] for r in runs), max(r[k] for r in runs)] for k in runs[0]})
            entry["file_size_mb"] = round(art.stat().st_size / 2**20, 3)
            out["models"][model_name][variant] = entry
            print(model_name, variant, {k: entry[k] for k in ("file_size_mb", "model_load_mb",
                                                               "batch1_inference_mb", "total_mb")}, flush=True)
    out["load1_end"] = load1()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
