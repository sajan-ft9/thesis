"""Efficiency measurements for RQ2 (reports/RESEARCH_PROTOCOL.md §5.6).

Measures, for every model's fold-0 artefacts (FP32, PTQ-default, PTQ-perchannel; QAT when
present), the *exact deployable files* produced by ``scripts/run_ptq_study.py``:

* on-disk size of the TorchScript artefact;
* peak inference memory = kernel high-water-mark (``ru_maxrss``) increase over one full
  pass of the official test set, measured after the model is loaded;
* CPU latency at batch size 1 (10 warm-up, 100 timed runs): mean and p95.

Each measurement runs in its own fresh Python process (no allocator carry-over between
variants); ``--repeats`` processes per variant, summarised by median and range.

Run:
    python scripts/run_efficiency.py              # all models whose fold-0 artefacts exist
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = {"efficientnet_b0": "efficientnet_b0", "resnet18": "resnet18", "mobilenetv3_small": "mobilenetv3"}
ART_DIR = Path("models/patient_split/ptq")
CKPT_DIR = Path("models/patient_split")
OUT = Path("results/patient_split/efficiency/efficiency.json")


def fp32_artifact(model_name: str) -> Path:
    """TorchScript FP32 artefact from the fold-0 checkpoint (same format as the INT8 files)."""
    path = ART_DIR / f"{model_name}_kfold0_FP32.pt"
    if not path.exists():
        from src.inference import load_checkpoint

        model, _ = load_checkpoint(CKPT_DIR / f"{model_name}_kfold0_best.pth", torch.device("cpu"))
        model.eval()
        try:
            torch.jit.save(torch.jit.script(model), str(path))
        except Exception:  # noqa: BLE001 - fall back to tracing
            torch.jit.save(torch.jit.trace(model, torch.randn(1, 3, 224, 224)), str(path))
    return path


def worker(artifact: str, config: str) -> dict:
    """One isolated measurement (runs inside a fresh subprocess)."""
    from torch.utils.data import DataLoader

    from src.benchmarking import measure_rss_delta
    from src.config import load_config
    from src.dataset import ChestXRayDataset, scan_split
    from src.transforms import build_eval_transform

    if "qnnpack" in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"
    cfg = load_config(config)
    test = scan_split(Path(cfg.data.root) / cfg.data.test_dirname)
    dl = DataLoader(ChestXRayDataset(test, build_eval_transform(cfg)), batch_size=32, num_workers=0)
    model = torch.jit.load(artifact).eval()

    def full_pass() -> int:
        with torch.no_grad():
            return sum(model(x).shape[0] for x, _ in dl)

    _, rss = measure_rss_delta(full_pass)

    x = torch.randn(1, 3, 224, 224)
    times = []
    with torch.no_grad():
        for _ in range(10):
            model(x)
        for _ in range(100):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000)
    return {
        "peak_ram_mb": round(rss, 1),
        "latency_mean_ms": round(float(np.mean(times)), 3),
        "latency_p95_ms": round(float(np.percentile(times, 95)), 3),
        "threads": torch.get_num_threads(),
    }


def summarise(runs: list[dict], key: str) -> dict:
    vals = [r[key] for r in runs]
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ2 efficiency measurements (isolated processes).")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", nargs=2, metavar=("ARTIFACT", "CONFIG"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        print(json.dumps(worker(*args.worker)))
        return

    result: dict[str, dict] = json.loads(OUT.read_text()) if OUT.exists() else {}
    for model_name, cfg_file in MODELS.items():
        if not (CKPT_DIR / f"{model_name}_kfold0_best.pth").exists():
            continue
        config = f"configs/patient_split/{cfg_file}.yaml"
        artefacts = {"FP32": fp32_artifact(model_name)}
        for p in sorted(ART_DIR.glob(f"{model_name}_kfold0_*.pt")):
            variant = p.stem.split("_kfold0_", 1)[1]
            if variant != "FP32":
                artefacts[variant] = p
        result.setdefault(model_name, {})
        for variant, path in artefacts.items():
            runs = []
            for _ in range(args.repeats):
                out = subprocess.run(
                    [sys.executable, __file__, "--worker", str(path), config],
                    capture_output=True, text=True, check=True, cwd=ROOT,
                )
                runs.append(json.loads(out.stdout.strip().splitlines()[-1]))
            result[model_name][variant] = {
                "artifact": str(path),
                "size_mb": round(path.stat().st_size / 2**20, 3),
                "peak_ram_mb": summarise(runs, "peak_ram_mb")["median"],
                "peak_ram_mb_range": [summarise(runs, "peak_ram_mb")["min"], summarise(runs, "peak_ram_mb")["max"]],
                "latency_mean_ms": summarise(runs, "latency_mean_ms")["median"],
                "latency_p95_ms": summarise(runs, "latency_p95_ms")["median"],
                "repeats": args.repeats,
                "runs": runs,
                "torch": torch.__version__,
            }
            print(model_name, variant, {k: result[model_name][variant][k]
                                        for k in ("size_mb", "peak_ram_mb", "latency_mean_ms", "latency_p95_ms")})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
