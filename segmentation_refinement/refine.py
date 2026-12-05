"""Segmentation Refinement: turn each camouflaged-human box into a pixel-level mask.

For every camouflaged_human box from the Unified Detection model (conf 0.25):
  1. pad the box 15% per side and crop
  2. resize to 352x352 and run the fine-tuned SINet-V2
  3. sigmoid on the finest map, paste the probabilities back into a full-size mask
  4. segmentation confidence = mean probability of the pixels above 0.5
Weapons come from the Weapon Detection model (conf 0.25) and are NOT segmented.

    python segmentation_refinement/refine.py --source segmentation_refinement/sample_input \
                                              --out segmentation_refinement/sample_output
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camouflage_segmentation.infer import load_sinet, probability_map  # noqa: E402
from common import (CAMO_HUMAN, SINET_WEIGHTS, UNIFIED_WEIGHTS, WEAPON, WEAPON_WEIGHTS,  # noqa: E402
                    list_images, pick_device, require)

CONF = 0.25          # detection threshold, both detectors
PAD = 0.15           # box padding per side before cropping
MASK_THRESHOLD = 0.5


def pad_box(box, w, h, pad=PAD):
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return max(0, int(x1 - px)), max(0, int(y1 - py)), min(w, int(x2 + px)), min(h, int(y2 + py))


def load_models(device, unified=UNIFIED_WEIGHTS, weapon=WEAPON_WEIGHTS, sinet=SINET_WEIGHTS):
    from ultralytics import YOLO
    hint = "Download it first: see weights/README.md"
    return (YOLO(require(unified, hint)), YOLO(require(weapon, hint)), load_sinet(sinet, device))


def refine_image(img, unified, weapon, sinet, device, conf=CONF, with_weapons=True):
    """Returns a list of detections. Each is a dict:
       cls (0 weapon / 1 camouflaged human), box, det_conf, and for humans also
       mask (float32 H x W probabilities), seg_conf, coverage, box_prob."""
    h, w = img.shape[:2]
    dets = []

    res = unified.predict(img, conf=conf, imgsz=640, device=device, verbose=False)[0]
    for box, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                         res.boxes.cls.cpu().numpy().astype(int)):
        if k != CAMO_HUMAN:
            continue                                   # weapons come from the specialist model below
        d = {"cls": CAMO_HUMAN, "box": box.tolist(), "det_conf": float(c),
             "mask": None, "seg_conf": None, "coverage": None, "box_prob": None}
        x1, y1, x2, y2 = pad_box(box, w, h)
        crop = img[y1:y2, x1:x2]
        if crop.size:
            prob = probability_map(sinet, crop, device)            # crop-sized probabilities
            full = np.zeros((h, w), np.float32)
            full[y1:y2, x1:x2] = prob
            on = prob > MASK_THRESHOLD
            bx1, by1, bx2, by2 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
            inside = full[by1:by2, bx1:bx2]
            d.update(mask=full,
                     seg_conf=float(prob[on].mean()) if on.any() else 0.0,
                     coverage=float((inside > MASK_THRESHOLD).mean()) if inside.size else 0.0,
                     box_prob=float(inside.mean()) if inside.size else 0.0)
        dets.append(d)

    if not with_weapons:
        return dets
    wres = weapon.predict(img, conf=conf, imgsz=640, device=device, verbose=False)[0]
    for box, c in zip(wres.boxes.xyxy.cpu().numpy(), wres.boxes.conf.cpu().numpy()):
        dets.append({"cls": WEAPON, "box": box.tolist(), "det_conf": float(c),
                     "mask": None, "seg_conf": None, "coverage": None, "box_prob": None})
    return dets


def draw_refined(img, dets, alpha=0.45):
    """Green box + red mask for people, yellow box for weapons."""
    over = img.copy()
    for d in dets:
        if d["mask"] is not None:
            over[d["mask"] > MASK_THRESHOLD] = (0, 0, 255)
    out = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        human = d["cls"] == CAMO_HUMAN
        color = (0, 200, 0) if human else (0, 255, 255)
        label = f"person det {d['det_conf']:.2f} seg {d['seg_conf']:.2f}" if human and d["seg_conf"] is not None \
            else ("person" if human else f"weapon {d['det_conf']:.2f}")
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="segmentation_refinement/sample_output")
    ap.add_argument("--conf", type=float, default=CONF)
    a = ap.parse_args()

    device = pick_device()
    unified, weapon, sinet = load_models(device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in list_images(a.source):
        img = cv2.imread(str(path))
        dets = refine_image(img, unified, weapon, sinet, device, a.conf)
        cv2.imwrite(str(out / f"{path.stem}_refined.jpg"), draw_refined(img, dets))
        people = [d for d in dets if d["cls"] == CAMO_HUMAN]
        print(f"{path.name}: {len(people)} person(s), {len(dets) - len(people)} weapon(s)")


if __name__ == "__main__":
    main()
