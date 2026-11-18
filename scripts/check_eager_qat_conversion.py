"""Can an eager-mode QAT pipeline of the kind used by Ozdemir & Li (CHIL 2026) produce a
runnable real-INT8 model for standard timm CNN backbones?

Re-implemented from reading their released code (Cedars-CIG/Quantization,
scripts/run_qat_experiment.py) — none of their code is executed:
  * the timm model is wrapped with a QuantStub at the input and a DeQuantStub at the output
    (their ``QuantizableModelWrapper``);
  * ``qconfig = get_default_qat_qconfig(backend)``, ``prepare_qat`` (eager mode);
  * ``convert`` (eager mode), then a real INT8 forward pass on CPU.
Their Conv+BN(+ReLU) fusion step is omitted: fusion does not change whether functional
operations (e.g. residual additions) can run on quantized tensors, which is what this tests.
Weights are random (``pretrained=False``): only the ability to convert and run is tested.
Backend: ``qnnpack`` (``fbgemm``, their default, is not available on this ARM machine).

Their script catches conversion/INT8 failures and keeps only the fake-quant metrics.

Run:  python scripts/check_eager_qat_conversion.py
"""

from __future__ import annotations

import json
from pathlib import Path

import timm
import torch
from torch import nn
from torch.ao import quantization as quant

MODELS = ["resnet18", "resnet50", "efficientnet_b0", "mobilenetv2_100", "densenet121", "convnext_tiny"]
BACKEND = "qnnpack"


class StubWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.quant = quant.QuantStub()
        self.model = model
        self.dequant = quant.DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dequant(self.model(self.quant(x)))


def check(name: str) -> dict:
    torch.backends.quantized.engine = BACKEND
    stage = "prepare"
    try:
        w = StubWrapper(timm.create_model(name, pretrained=False, num_classes=4)).train()
        w.qconfig = quant.get_default_qat_qconfig(BACKEND)
        q = quant.prepare_qat(w, inplace=False)
        stage = "fake-quant forward"
        q(torch.randn(4, 3, 224, 224))
        q.eval()
        q(torch.randn(2, 3, 224, 224))
        stage = "convert"
        i8 = quant.convert(q.cpu(), inplace=False)
        stage = "INT8 forward"
        with torch.no_grad():
            i8(torch.randn(2, 3, 224, 224))
        return {"fake_quant": "ok", "convert": "ok", "int8_forward": "ok"}
    except Exception as exc:  # noqa: BLE001 - recording the failure is the purpose
        return {"failed_at": stage, "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"}


def main() -> None:
    out = {"backend": BACKEND, "torch": torch.__version__, "timm": timm.__version__,
           "results": {m: check(m) for m in MODELS}}
    for m, r in out["results"].items():
        print(f"{m:16s} {r}")
    path = Path("results/patient_split/diagnostics/eager_qat_conversion_check.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
