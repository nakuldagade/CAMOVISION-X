"""Unified Detection: one pass finds weapons (yellow) and camouflaged humans (green).

    python unified_detection/infer.py --source unified_detection/sample_input --out unified_detection/sample_output
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CAMO_HUMAN, UNIFIED_WEIGHTS, list_images, pick_device, require  # noqa: E402

COLORS = {0: (0, 255, 255), 1: (0, 200, 0)}  # BGR: weapon yellow, camouflaged_human green
NAMES = {0: "weapon", 1: "camouflaged_human"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="unified_detection/sample_output")
    ap.add_argument("--weights", default=str(UNIFIED_WEIGHTS))
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(require(a.weights, "Download it first: see weights/README.md"))
    device = pick_device()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for path in list_images(a.source):
        res = model.predict(str(path), conf=a.conf, imgsz=640, device=device, verbose=False)[0]
        img = cv2.imread(str(path))
        dets = []
        for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                          res.boxes.cls.cpu().numpy().astype(int)):
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[k], 2)
            cv2.putText(img, f"{NAMES[k]} {c:.2f}", (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[k], 2)
            dets.append({"class": NAMES[k], "box": [x1, y1, x2, y2], "confidence": round(float(c), 3)})
        cv2.imwrite(str(out / f"{path.stem}_detected.jpg"), img)
        summary[path.name] = dets
        n_h = sum(d["class"] == NAMES[CAMO_HUMAN] for d in dets)
        print(f"{path.name}: {n_h} camouflaged human(s), {len(dets) - n_h} weapon(s)")
    (out / "detections.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
