"""Weapon Detection: run the weapon model on an image or a folder and save annotated copies.

    python weapon_detection/infer.py --source weapon_detection/sample_input --out weapon_detection/sample_output
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import WEAPON_WEIGHTS, list_images, pick_device, require  # noqa: E402

YELLOW = (0, 255, 255)  # BGR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="image file or folder")
    ap.add_argument("--out", default="weapon_detection/sample_output")
    ap.add_argument("--weights", default=str(WEAPON_WEIGHTS))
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
        boxes = []
        for (x1, y1, x2, y2), c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            cv2.rectangle(img, (x1, y1), (x2, y2), YELLOW, 2)
            cv2.putText(img, f"weapon {c:.2f}", (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)
            boxes.append({"box": [x1, y1, x2, y2], "confidence": round(float(c), 3)})
        cv2.imwrite(str(out / f"{path.stem}_weapons.jpg"), img)
        summary[path.name] = boxes
        print(f"{path.name}: {len(boxes)} weapon(s)")
    (out / "detections.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
