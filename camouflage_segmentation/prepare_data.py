"""Camouflaged-Human Segmentation: build the fine-tuning set (Imgs/GT layout) from the raw downloads.

Sources (see datasets/README.md): MoCH, Military Personnel, ACD1K.
  * MoCH keeps its own Train / Validation split.
  * Military Personnel and ACD1K are each split 85 / 15 (seed 42).
  * Images become RGB JPEG, masks become 8-bit grayscale PNG.

    python camouflage_segmentation/prepare_data.py --raw datasets/raw --out datasets/built/segmentation
"""
import argparse
import random
import shutil
from pathlib import Path

from PIL import Image


def find_dir(root, name, must_contain=None):
    """First directory called `name` under root (optionally with `must_contain` in its path)."""
    for p in sorted(Path(root).rglob(name)):
        if p.is_dir() and (must_contain is None or must_contain.lower() in str(p).lower()):
            return p
    raise FileNotFoundError(f"No folder named '{name}' under {root}")


def save_pair(img_path, gt_path, out, split, name):
    (out / split / "Imgs").mkdir(parents=True, exist_ok=True)
    (out / split / "GT").mkdir(parents=True, exist_ok=True)
    Image.open(img_path).convert("RGB").save(out / split / "Imgs" / f"{name}.jpg", quality=95)
    Image.open(gt_path).convert("L").save(out / split / "GT" / f"{name}.png")


def moch(raw, out):
    root = find_dir(raw, "moch")  # datasets/raw/moch
    data = root / "data" if (root / "data").is_dir() else root
    n = {"train": 0, "val": 0}
    for src, dst in (("Train", "train"), ("Validation", "val")):
        for seq in sorted(p for p in (data / src).iterdir() if p.is_dir()):
            img_dir, gt_dir = seq / "images", seq / "gts"
            if not img_dir.is_dir() or not gt_dir.is_dir():
                continue
            for img in sorted(img_dir.glob("*.[pP][nN][gG]")):
                gt = gt_dir / img.name
                if gt.exists():
                    save_pair(img, gt, out, dst, f"{seq.name}_{img.stem}")
                    n[dst] += 1
    return n


def split_source(img_dir, gt_dir, prefix, out, rng, ratio=0.85):
    gts = {p.stem: p for p in gt_dir.iterdir() if p.is_file()}
    pairs = [(p, gts[p.stem]) for p in sorted(img_dir.iterdir()) if p.is_file() and p.stem in gts]
    rng.shuffle(pairs)
    n_train = int(len(pairs) * ratio)
    for i, (img, gt) in enumerate(pairs):
        save_pair(img, gt, out, "train" if i < n_train else "val", f"{prefix}_{img.stem}")
    return n_train, len(pairs) - n_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="datasets/raw")
    ap.add_argument("--out", default="datasets/built/segmentation")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    rng = random.Random(42)

    print("MoCH (own split):", moch(raw, out))
    mp = find_dir(raw, "CamouflageData")
    print("Military Personnel (train, val):", split_source(mp / "img", mp / "gt", "milpers", out, rng))
    acd = find_dir(raw, "Training", must_contain="acd1k")
    print("ACD1K (train, val):", split_source(acd / "images", acd / "GT", "acd1k", out, rng))
    for s in ("train", "val"):
        print(s, len(list((out / s / "Imgs").glob("*.jpg"))), "pairs")


if __name__ == "__main__":
    main()
