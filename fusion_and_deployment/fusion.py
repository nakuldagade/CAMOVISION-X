"""Fusion and ONNX Export.

    fused = 0.70 x detection confidence + 0.30 x segmentation confidence
    fused >= 0.50  -> Confirmed      fused < 0.50 -> Uncertain
Weapons are not fused; they keep their own detection confidence.

The fusion is a tiny ONNX graph (MatMul -> Add -> Identity, opset 13, bias 0) that runs on CPU with
ONNX Runtime. `python fusion_and_deployment/fusion.py` re-exports it and checks it against NumPy.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CAMO_HUMAN  # noqa: E402

W_DET, W_SEG, BIAS = 0.70, 0.30, 0.0
THRESHOLD = 0.50
ONNX_PATH = Path(__file__).resolve().parent / "fusion.onnx"


def fuse_numpy(det, seg, w_det=W_DET, w_seg=W_SEG, bias=BIAS):
    """Reference implementation (plain NumPy)."""
    return w_det * np.asarray(det, np.float32) + w_seg * np.asarray(seg, np.float32) + bias


def export_onnx(path=ONNX_PATH, w_det=W_DET, w_seg=W_SEG, bias=BIAS):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    weights = numpy_helper.from_array(np.array([[w_det], [w_seg]], np.float32), name="W")
    b = numpy_helper.from_array(np.array([bias], np.float32), name="B")
    nodes = [helper.make_node("MatMul", ["scores", "W"], ["z0"]),
             helper.make_node("Add", ["z0", "B"], ["z1"]),
             helper.make_node("Identity", ["z1"], ["fused"])]   # swap for "Sigmoid" if weights are ever learned
    graph = helper.make_graph(
        nodes, "camovisionx_fusion",
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["N", 2])],   # columns: det_conf, seg_conf
        [helper.make_tensor_value_info("fused", TensorProto.FLOAT, ["N", 1])],
        initializer=[weights, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def load_session(path=ONNX_PATH):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def fuse_onnx(session, det, seg):
    x = np.stack([np.asarray(det, np.float32), np.asarray(seg, np.float32)], axis=1)
    return session.run(["fused"], {"scores": x})[0][:, 0]


def verify(path=ONNX_PATH):
    """50 random score pairs (seed 0): ONNX Runtime vs NumPy. The report got 5.96e-08."""
    rng = np.random.default_rng(0)
    det, seg = rng.random(50), rng.random(50)
    diff = float(np.abs(fuse_onnx(load_session(path), det, seg) - fuse_numpy(det, seg)).max())
    print(f"max |ONNX - NumPy| over 50 random pairs: {diff:.2e}")
    return diff < 1e-5


def apply_fusion(dets, session):
    """Adds `fused` and `status` to every detection (in place).
    status: confirmed / uncertain for people, weapon for weapons."""
    people = [d for d in dets if d["cls"] == CAMO_HUMAN and d["seg_conf"] is not None]
    if people:
        fused = fuse_onnx(session, [d["det_conf"] for d in people], [d["seg_conf"] for d in people])
        for d, f in zip(people, fused):
            d["fused"] = float(f)
            d["status"] = "confirmed" if f >= THRESHOLD else "uncertain"
    for d in dets:
        if d["cls"] != CAMO_HUMAN:
            d["fused"], d["status"] = d["det_conf"], "weapon"
        elif "status" not in d:               # person without a mask (empty crop): keep it, mark uncertain
            d["fused"], d["status"] = d["det_conf"], "uncertain"
    return dets


def counts(dets):
    return {s: sum(d["status"] == s for d in dets) for s in ("confirmed", "uncertain", "weapon")}


if __name__ == "__main__":
    print("wrote", export_onnx())
    print("verified:", verify())
