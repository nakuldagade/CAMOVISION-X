"""
CamoVisionX — Phase 6: Fusion layer + ONNX export
=================================================
Combines the detector and segmentation scores for every camouflaged_human
detection into one final score, then decides confirmed / uncertain.

Two-branch fusion:

    fused = w_det * det_conf + w_seg * seg_conf + bias        (optionally -> sigmoid)

  - det_conf : YOLOv8m detection confidence          (Phase 3)
  - seg_conf : SINet-V2 segmentation confidence       (Phase 5)

Weapon boxes (Phase 1 model) have no segmentation score and pass straight
through with their detection confidence.

The fusion layer is saved as a tiny ONNX graph (MatMul + Add [+ Sigmoid]) and
the pipeline scores boxes through onnxruntime, so the deployed path is the
exported one.

Setup:
    pip install onnx onnxruntime        (plus what Phase 5 already needs)

Usage:
    python phase6_fusion.py                        # run on the test folder, export ONNX, save visuals
    python phase6_fusion.py --export-only          # just write fusion.onnx and verify it
    python phase6_fusion.py --fit-csv scores.csv   # fit weights from labelled data (see fit_fusion_weights)

Default weights (0.70 / 0.30) are a starting guess, NOT tuned. Fit them on
labelled validation data when you have it (--fit-csv).
"""

import argparse
import csv
import importlib.util
import os

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = "/Users/nakuldagade/Desktop/IPDCodes/Phase6"

# The Phase 5 script that already runs on your Mac (change if you renamed it).
PHASE5_FILE = "/Users/nakuldagade/Desktop/IPDCodes/Phase5/phase5_segmentation_refinement_converage.py"

OUTPUT_DIR = f"{BASE_DIR}/phase6_outputs"
ONNX_PATH = f"{OUTPUT_DIR}/fusion.onnx"

# Fusion parameters. Defaults = plain weighted sum.
# After fitting with --fit-csv, paste the fitted values here and set USE_SIGMOID = True.
W_DET = 0.70
W_SEG = 0.30
BIAS = 0.0
USE_SIGMOID = False

HUMAN_THRESH = 0.50   # fused score >= this -> "confirmed", otherwise "uncertain"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------------
# Fusion math (numpy) — reference implementation
# ---------------------------------------------------------------------------
def fuse_scores(det, seg, w_det=None, w_seg=None, bias=None, use_sigmoid=None):
    w_det = W_DET if w_det is None else w_det
    w_seg = W_SEG if w_seg is None else w_seg
    bias = BIAS if bias is None else bias
    use_sigmoid = USE_SIGMOID if use_sigmoid is None else use_sigmoid
    z = w_det * np.asarray(det, dtype=np.float32) + w_seg * np.asarray(seg, dtype=np.float32) + bias
    return 1.0 / (1.0 + np.exp(-z)) if use_sigmoid else z


def fit_fusion_weights(det, seg, correct, lr=0.5, steps=5000, l2=1e-3):
    """Logistic regression (plain numpy) on labelled detections.

    det, seg : arrays of detection / segmentation confidences
    correct  : 1 if the box matched a ground-truth person (IoU >= 0.5), else 0
    Returns (w_det, w_seg, bias). Use with USE_SIGMOID = True.
    """
    X = np.stack([np.asarray(det, float), np.asarray(seg, float)], axis=1)
    y = np.asarray(correct, float)
    if y.min() == y.max():
        raise ValueError("Need both correct and incorrect boxes to fit weights.")
    w, b = np.zeros(2), 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return float(w[0]), float(w[1]), float(b)


# ---------------------------------------------------------------------------
# ONNX export + verification
# ---------------------------------------------------------------------------
def export_fusion_onnx(path=ONNX_PATH, w_det=None, w_seg=None, bias=None, use_sigmoid=None):
    """Writes the fusion layer as an ONNX graph: scores[N,2] -> fused[N,1]."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w_det = W_DET if w_det is None else w_det
    w_seg = W_SEG if w_seg is None else w_seg
    bias = BIAS if bias is None else bias
    use_sigmoid = USE_SIGMOID if use_sigmoid is None else use_sigmoid

    W = numpy_helper.from_array(np.array([[w_det], [w_seg]], dtype=np.float32), name="W")
    B = numpy_helper.from_array(np.array([bias], dtype=np.float32), name="B")
    nodes = [
        helper.make_node("MatMul", ["scores", "W"], ["z0"]),
        helper.make_node("Add", ["z0", "B"], ["z1"]),
        helper.make_node("Sigmoid" if use_sigmoid else "Identity", ["z1"], ["fused"]),
    ]
    graph = helper.make_graph(
        nodes, "camovisionx_fusion",
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["N", 2])],
        [helper.make_tensor_value_info("fused", TensorProto.FLOAT, ["N", 1])],
        initializer=[W, B],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    onnx.save(model, path)
    return path


def load_fusion_session(path=ONNX_PATH):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def fuse_with_onnx(session, det, seg):
    x = np.stack([np.asarray(det, np.float32), np.asarray(seg, np.float32)], axis=1)
    return session.run(["fused"], {"scores": x})[0][:, 0]


def verify_onnx(path=ONNX_PATH):
    """Checks that the exported graph reproduces the numpy fusion."""
    session = load_fusion_session(path)
    rng = np.random.default_rng(0)
    det, seg = rng.random(50), rng.random(50)
    diff = np.abs(fuse_with_onnx(session, det, seg) - fuse_scores(det, seg)).max()
    print(f"ONNX vs numpy max difference: {diff:.2e}")
    return diff < 1e-5


# ---------------------------------------------------------------------------
# Fuse a list of Phase 5 detections
# ---------------------------------------------------------------------------
def fuse_detections(dets, session=None):
    """Adds 'fused' and 'status' to each detection dict (in place) and returns the list.

    camouflaged_human (cls 1): fused score from det_conf + seg_conf -> confirmed / uncertain
    weapon (cls 0): fused = det_conf, status = 'weapon'
    """
    human = [d for d in dets if d["cls"] == 1 and d.get("seg_conf") is not None]
    if human:
        det = [d["det_conf"] for d in human]
        seg = [d["seg_conf"] for d in human]
        fused = fuse_with_onnx(session, det, seg) if session is not None else fuse_scores(det, seg)
        for d, f in zip(human, fused):
            d["fused"] = float(f)
            d["status"] = "confirmed" if f >= HUMAN_THRESH else "uncertain"
    for d in dets:
        if d["cls"] != 1:
            d["fused"] = d["det_conf"]
            d["status"] = "weapon"
    return dets


# ---------------------------------------------------------------------------
# Visualization — final result
# ---------------------------------------------------------------------------
def visualize_final(image_path, dets, save_path):
    img = cv2.imread(image_path)
    overlay = img.copy()
    for d in dets:
        if d["status"] in ("confirmed", "uncertain") and d.get("mask") is not None:
            overlay[d["mask"] > 0.5] = (0, 0, 255)
    img = cv2.addWeighted(overlay, 0.40, img, 0.60, 0)

    colors = {"confirmed": (0, 200, 0), "uncertain": (0, 140, 255), "weapon": (0, 255, 255)}
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        color = colors[d["status"]]
        name = "weapon" if d["status"] == "weapon" else f"person-{d['status']}"
        label = f"{name} {d['fused']:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, max(15, y1 - 8 - (i % 3) * 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.imwrite(save_path, img)
    return img


def summarize(dets):
    conf = sum(d["status"] == "confirmed" for d in dets)
    unc = sum(d["status"] == "uncertain" for d in dets)
    wpn = sum(d["status"] == "weapon" for d in dets)
    return conf, unc, wpn


# ---------------------------------------------------------------------------
# Full pipeline (Phase 3 + Phase 1 weapons + Phase 5 + Phase 6) on a folder
# ---------------------------------------------------------------------------
def load_phase5(path=PHASE5_FILE):
    spec = importlib.util.spec_from_file_location("phase5", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_pipeline(phase5_path, folder=None, out_dir=OUTPUT_DIR):
    p5 = load_phase5(phase5_path)
    folder = folder or p5.TEST_FOLDER
    os.makedirs(out_dir, exist_ok=True)

    export_fusion_onnx(ONNX_PATH)
    assert verify_onnx(ONNX_PATH), "ONNX output does not match numpy fusion"
    session = load_fusion_session(ONNX_PATH)

    yolo = p5.load_yolo()
    sinet = p5.load_sinet()
    weapon_model = p5.load_yolo(p5.PHASE1_WEIGHTS) if p5.USE_PHASE1_FOR_WEAPONS else None

    files = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith("."))
    totals = [0, 0, 0]
    for fname in files:
        path = os.path.join(folder, fname)
        try:
            dets = p5.refine_detections(path, yolo, sinet, weapon_model=weapon_model)
        except Exception as e:
            print(f"[SKIPPED] {fname}: {e}")
            continue
        fuse_detections(dets, session)
        save = os.path.join(out_dir, f"{os.path.splitext(fname)[0]}_final.png")
        visualize_final(path, dets, save)
        c, u, w = summarize(dets)
        totals = [totals[0] + c, totals[1] + u, totals[2] + w]
        print(f"{fname}: persons confirmed={c} uncertain={u} | weapons={w}  -> {save}")

    print(f"\nTotal over {len(files)} images: persons confirmed={totals[0]}, "
          f"uncertain={totals[1]}, weapons={totals[2]}")
    print(f"Fusion model: {ONNX_PATH}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def fit_from_csv(path):
    det, seg, ok = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            det.append(float(row["det_conf"]))
            seg.append(float(row["seg_conf"]))
            ok.append(int(row["is_correct"]))
    w_det, w_seg, bias = fit_fusion_weights(det, seg, ok)
    print(f"Fitted on {len(ok)} boxes ({sum(ok)} correct):")
    print(f"  W_DET = {w_det:.4f}\n  W_SEG = {w_seg:.4f}\n  BIAS = {bias:.4f}\n  USE_SIGMOID = True")
    print("Paste these into the config block, keep HUMAN_THRESH = 0.50 (a probability now).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase5", default=PHASE5_FILE, help="path to your Phase 5 script")
    ap.add_argument("--folder", default=None, help="image folder (default: Phase 5 TEST_FOLDER)")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--fit-csv", default=None, help="CSV with columns det_conf,seg_conf,is_correct")
    args = ap.parse_args()

    if args.fit_csv:
        fit_from_csv(args.fit_csv)
    elif args.export_only:
        print("Wrote", export_fusion_onnx(ONNX_PATH))
        print("Verified:", verify_onnx(ONNX_PATH))
    else:
        run_pipeline(args.phase5, args.folder)
