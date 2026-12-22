"""Build ``tests/fixtures/stub_model.onnx``: a stand-in for tests.

The stub is a linear model with all-zero weights: ``log_mbps = x @ 0 + log(42)``.
Whatever it's given, it predicts 42 Mbps, so API tests can check the whole
request → ONNX Runtime → response path without a trained model.

- input ``x``: float32 ``(batch, 57)``, the same shape the served model takes: the
  ``aggregate`` vector from ``pathtrack.features.encode``
- output ``log_mbps``: float32 ``(batch, 1)``, natural log of the predicted Mbps,
  the same target scale the real model uses (spec §5.1)

Needs the ``train`` group (``onnx``); the API only needs ``onnxruntime``. Run from
the repo root, then commit the file:

    uv run --group train python tests/fixtures/make_stub_model.py

The output is byte-for-byte deterministic; ``tests/test_api.py`` rebuilds it and
compares it with the committed file.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from pathtrack.features import AGGREGATE_NUMERIC_NAMES, N_COUNTRIES

STUB_MBPS = 42.0
N_INPUTS = len(AGGREGATE_NUMERIC_NAMES) + N_COUNTRIES + 1  # 57, with country_other
OPSET = 17
IR_VERSION = 8  # read by any onnxruntime from 1.10 on
OUT = Path(__file__).resolve().parent / "stub_model.onnx"


def build() -> onnx.ModelProto:
    """The stub ONNX model (see the module docstring)."""
    weights = numpy_helper.from_array(np.zeros((N_INPUTS, 1), np.float32), name="w")
    bias = numpy_helper.from_array(
        np.array([math.log(STUB_MBPS)], np.float32), name="b"
    )
    graph = helper.make_graph(
        nodes=[
            helper.make_node("MatMul", ["x", "w"], ["xw"]),
            helper.make_node("Add", ["xw", "b"], ["log_mbps"]),
        ],
        name="pathtrack_stub",
        inputs=[
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", N_INPUTS])
        ],
        outputs=[
            helper.make_tensor_value_info("log_mbps", TensorProto.FLOAT, ["batch", 1])
        ],
        initializer=[weights, bias],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="pathtrack-stub",
        ir_version=IR_VERSION,
    )
    model.doc_string = f"PathTrack stub: always predicts {STUB_MBPS} Mbps"
    onnx.checker.check_model(model)
    return model


def main() -> None:
    OUT.write_bytes(build().SerializeToString())
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
