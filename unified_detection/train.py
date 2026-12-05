"""Unified Detection: train one YOLOv8m with TWO classes (0 weapon, 1 camouflaged_human).

Data: made by `datasets/build_unified_dataset.py` (33,317 images).

    python unified_detection/train.py --data datasets/built/unified/data.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import pick_device  # noqa: E402

# ----------------------------- config (edit here or use flags) -----------------------------
DEFAULTS = dict(
    weights="yolov8m.pt",  # COCO-pretrained
    epochs=100,
    imgsz=640,
    batch=64,
    patience=30,
    lr0=0.01,
    optimizer="SGD",       # set explicitly so lr0 is really used (see Weapon Detection README)
    copy_paste=0.3,
    close_mosaic=10,
    save_period=25,
    workers=0,
)
# --------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--project", default="runs/unified_detection")
    ap.add_argument("--name", default="train")
    a = ap.parse_args()

    from ultralytics import YOLO
    device = 0 if pick_device() == "cuda" else pick_device()
    YOLO(a.weights).train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=a.patience,
        lr0=a.lr0, optimizer=a.optimizer, cos_lr=True, mosaic=1.0, close_mosaic=a.close_mosaic,
        copy_paste=a.copy_paste, save_period=a.save_period, workers=a.workers, cache=True,
        amp=True, device=device, project=a.project, name=a.name,
    )


if __name__ == "__main__":
    main()
