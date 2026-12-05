"""Rebuild the merged datasets from the raw downloads (datasets/raw/ -> datasets/built/).

Makes three YOLO datasets:
  built/weapon/               Weapon Detection      1 class  (weapon)                         21,750 images
  built/camouflaged_human/    human part only       1 class  (camouflaged_human)              11,567 images
  built/unified/              Unified Detection     2 classes (0 weapon, 1 camouflaged_human) 33,317 images

How the labels are made
  * Weapon sets (Roboflow v16 + EDI): every label is remapped to class 0. Their own train/valid
    splits are kept. EDI's `test` split is not used.
  * Mask sets (MoCH, Military Personnel, ACD1K): the ground-truth mask is binarised, outer contours
    are found with cv2.findContours, contours under 50 px of area are dropped, and each remaining
    contour's bounding rectangle becomes a class-1 box.
  * Box sets: camo_people (every class -> 1) and Military Assets (keep `camouflage_soldier` and
    `soldier`, remap to 1, drop images with neither).
  * Each human source is split 85 / 15 with seed 42, so every source appears in train and val.
The exact train/val membership of the original run cannot be recovered (file order was not saved),
so the counts match but the individual images in val may differ.

    python datasets/build_unified_dataset.py            # copies files
    python datasets/build_unified_dataset.py --link     # symlinks instead (saves disk space)
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
EXPECTED = {"weapon": (18364, 3386), "human": (9834, 1733)}   # (train, val) from the report


def place(src, dst, link):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link:
        dst.unlink(missing_ok=True)
        dst.symlink_to(Path(src).resolve())
    else:
        shutil.copyfile(src, dst)


def find_dir(root, name, must_contain=None):
    for p in sorted(Path(root).rglob(name)):
        if p.is_dir() and (must_contain is None or must_contain.lower() in str(p).lower()):
            return p
    raise FileNotFoundError(f"No folder named '{name}' under {root}. Did download_datasets.py finish?")


# ------------------------------------------------------------------ weapons
def build_weapon(raw, out, link):
    counts = {"train": 0, "val": 0}
    for source, prefix in (("roboflow_weapon_v16", "old"), ("edi_weapon", "edi")):
        for split_in, split_out in (("train", "train"), ("valid", "val")):
            img_dir = find_dir(raw / source, "images", must_contain=f"/{split_in}/")
            lbl_dir = img_dir.parent / "labels"
            for img in sorted(p for p in img_dir.iterdir() if p.is_file() and not p.name.startswith(".")):
                lbl = lbl_dir / f"{img.stem}.txt"
                if not lbl.exists():
                    continue
                place(img, out / "images" / split_out / f"{prefix}_{img.name}", link)
                rows = [l.split() for l in lbl.read_text().splitlines() if l.split()]
                for r in rows:
                    r[0] = "0"                                  # every weapon type -> class 0
                (out / "labels" / split_out).mkdir(parents=True, exist_ok=True)
                (out / "labels" / split_out / f"{prefix}_{img.stem}.txt").write_text(
                    "".join(" ".join(r) + "\n" for r in rows))
                counts[split_out] += 1
    return counts


# ------------------------------------------------------------------ humans
def mask_to_boxes(mask, min_area=50, class_id=1):
    """Binary mask -> YOLO box lines (one per outer contour with area >= min_area)."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        lines.append(f"{class_id} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    return lines


def binarise(path, source):
    m = np.array(Image.open(path).convert("L"))
    return (m > 0) if source == "milpers" else (m > 127)       # Military Personnel masks are already 0/1


def human_pairs(raw):
    """Yields (source, name, image_path, label_lines_or_path)."""
    pairs = {"moch": [], "milpers": [], "acd1k": [], "camopeople": [], "miltassets": []}

    moch_root = raw / "moch"
    data = moch_root / "data" if (moch_root / "data").is_dir() else moch_root
    for split in ("Train", "Validation"):
        for seq in sorted(p for p in (data / split).iterdir() if p.is_dir()):
            for img in sorted((seq / "images").glob("*.[pP][nN][gG]")):
                gt = seq / "gts" / img.name
                if gt.exists():
                    pairs["moch"].append((f"moch_{seq.name}_{img.stem}", img, ("mask", gt, "moch")))

    mp = find_dir(raw / "military_personnel", "CamouflageData")
    for img in sorted((mp / "img").iterdir()):
        gt = mp / "gt" / f"{img.stem}.png"
        if gt.exists():
            pairs["milpers"].append((f"milpers_{img.stem}", img, ("mask", gt, "milpers")))

    acd = find_dir(raw / "acd1k", "Training", must_contain="acd1k")
    gts = {p.stem: p for p in (acd / "GT").iterdir()}
    for img in sorted((acd / "images").iterdir()):
        if img.stem in gts:
            pairs["acd1k"].append((f"acd1k_{img.stem}", img, ("mask", gts[img.stem], "acd1k")))

    for split in ("train", "valid", "test"):                   # camo_people: all three splits are merged
        d = raw / "camo_people" / split
        if not d.is_dir():
            continue
        for img in sorted((d / "images").iterdir()):
            lbl = d / "labels" / f"{img.stem}.txt"
            if lbl.exists():
                rows = [l.split() for l in lbl.read_text().splitlines() if l.split()]
                for r in rows:
                    r[0] = "1"
                pairs["camopeople"].append((f"camopeople_{split}_{img.stem}", img, ("lines", [" ".join(r) for r in rows])))

    ma = find_dir(raw / "military_assets", "train").parent      # only the train split was used
    names = yaml.safe_load(next(ma.glob("*.yaml")).read_text())["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    keep = {int(k) for k, v in names.items() if v in ("camouflage_soldier", "soldier")} or {0, 6}
    for lbl in sorted((ma / "train" / "labels").glob("*.txt")):
        rows = [l.split() for l in lbl.read_text().splitlines() if l.split() and int(l.split()[0]) in keep]
        imgs = [p for p in (ma / "train" / "images").iterdir() if p.stem == lbl.stem]
        if rows and imgs:
            for r in rows:
                r[0] = "1"
            pairs["miltassets"].append((f"miltassets_{lbl.stem}", imgs[0], ("lines", [" ".join(r) for r in rows])))
    return pairs


def build_human(raw, out, link):
    rng = random.Random(42)
    counts = {"train": 0, "val": 0}
    per_source = {}
    for source, items in human_pairs(raw).items():
        labelled = []
        for name, img, spec in items:
            lines = (mask_to_boxes(binarise(spec[1], spec[2])) if spec[0] == "mask" else spec[1])
            if lines:                                           # images with no usable box are skipped
                labelled.append((name, img, lines))
        rng.shuffle(labelled)
        n_val = int(len(labelled) * 0.15)
        per_source[source] = (len(labelled) - n_val, n_val)
        for i, (name, img, lines) in enumerate(labelled):
            split = "val" if i < n_val else "train"
            place(img, out / "images" / split / f"{name}{img.suffix.lower()}", link)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
            counts[split] += 1
    for s, (tr, va) in per_source.items():
        print(f"  {s:<11} {tr:>5} train {va:>4} val")
    return counts


def write_yaml(path, names):
    path.write_text(yaml.safe_dump({"path": str(path.parent.resolve()), "train": "images/train", "val": "images/val",
                                    "names": names}, sort_keys=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(HERE / "raw"))
    ap.add_argument("--out", default=str(HERE / "built"))
    ap.add_argument("--link", action="store_true", help="symlink images instead of copying")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)

    print("Weapon set ...")
    wc = build_weapon(raw, out / "weapon", a.link)
    write_yaml(out / "weapon" / "data.yaml", {0: "weapon"})
    print("  train/val:", wc, "expected", EXPECTED["weapon"])

    print("Camouflaged-human set ...")
    hc = build_human(raw, out / "camouflaged_human", a.link)
    print("  train/val:", hc, "expected", EXPECTED["human"])

    print("Unified set (weapon_ + human_ prefixes) ...")
    uni = out / "unified"
    for sub, prefix in (("weapon", "weapon"), ("camouflaged_human", "human")):
        for kind in ("images", "labels"):
            for split in ("train", "val"):
                for f in sorted((out / sub / kind / split).iterdir()):
                    place(f, uni / kind / split / f"{prefix}_{f.name}", a.link)
    write_yaml(uni / "data.yaml", {0: "weapon", 1: "camouflaged_human"})
    n = {s: len(list((uni / "images" / s).iterdir())) for s in ("train", "val")}
    print("  unified train/val:", n, "expected (28198, 5119)")


if __name__ == "__main__":
    main()
