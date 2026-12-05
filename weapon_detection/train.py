"""Weapon Detection: train YOLOv8m with ONE class ("weapon").

Data: the merged weapon set made by `datasets/build_unified_dataset.py` (21,750 images).

Example:
    python weapon_detection/train.py --data datasets/built/weapon/data.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import pick_device  # noqa: E402

# ----------------------------- config (edit here or use flags) -----------------------------
DEFAULTS = dict(
    weights="yolov8m.pt",   # starting weights. The run in the report started from an earlier weapon model.
    epochs=150,             # early stopping (patience 30) ended the reported run at epoch 110
    imgsz=640,
    batch=64,
    patience=30,
    lr0=0.01,
    optimizer="auto",       # CAUTION: "auto" ignores lr0 (it picked AdamW, lr 0.002 in the reported run)
    close_mosaic=10,        # mosaic is switched off for the last 10 epochs
    save_period=25,
    workers=0,              # 0 = safest on shared clusters with small /dev/shm
)
# --------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to data.yaml (nc=1, names=[weapon])")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    ap.add_argument("--project", default="runs/weapon_detection")
    ap.add_argument("--name", default="train")
    a = ap.parse_args()

    from ultralytics import YOLO
    device = 0 if pick_device() == "cuda" else pick_device()
    model = YOLO(a.weights)
    # One uninterrupted run: restarting mid-way resets the optimizer, LR schedule and BatchNorm statistics.
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=a.patience,
        lr0=a.lr0, optimizer=a.optimizer, cos_lr=True, mosaic=1.0, close_mosaic=a.close_mosaic,
        save_period=a.save_period, workers=a.workers, cache=True, amp=True, device=device,
        project=a.project, name=a.name,
    )


if __name__ == "__main__":
    main()
