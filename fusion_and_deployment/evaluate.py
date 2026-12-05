"""Fusion and ONNX Export: evaluation on labelled validation images.

Runs the pipeline on images that have YOLO-format label files and measures:

  PEOPLE (camouflaged_human) - AP@0.5 when boxes are ranked by
      * YOLO detection confidence only
      * SINet-V2 segmentation confidence only
      * fixed fusion (0.70 det + 0.30 seg)
      * fitted fusion (logistic regression, cross-validated by image)
  WEAPONS - Unified Detection model vs the specialist Weapon Detection model (AP@0.5).

    python fusion_and_deployment/evaluate.py --images datasets/built/unified/images/val \
        --labels datasets/built/unified/labels/val --limit 300 --shuffle

Writes metrics to the console, `per_box_scores.csv` and `comparison.png` into --out.
Caveats: the weapon specialist may have seen some of these images in training (this can inflate
its score), and people AP only counts boxes above --conf (default 0.1).
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import pick_device  # noqa: E402
from fusion_and_deployment import fusion  # noqa: E402
from segmentation_refinement.refine import load_models, refine_image  # noqa: E402

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
HUMAN, WEAPON = 1, 0



def fit_fusion_weights(det, seg, correct, lr=0.5, steps=5000, l2=1e-3):
    """Logistic regression (plain NumPy). Returns (w_det, w_seg, bias) to use with a sigmoid."""
    X = np.stack([np.asarray(det, float), np.asarray(seg, float)], axis=1)
    y = np.asarray(correct, float)
    w, b = np.zeros(2), 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return float(w[0]), float(w[1]), float(b)


def fused_with_sigmoid(det, seg, w_det, w_seg, bias):
    return 1.0 / (1.0 + np.exp(-(w_det * np.asarray(det) + w_seg * np.asarray(seg) + bias)))


# ---------------------------------------------------------------------------
# Labels and matching
# ---------------------------------------------------------------------------
def read_yolo_labels(label_path, img_w, img_h):
    """Returns [(cls, x1, y1, x2, y2)] in pixels. Handles box rows (5 values) and polygon rows."""
    out = []
    if not os.path.isfile(label_path):
        return out
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
            if len(vals) == 4:
                cx, cy, bw, bh = vals
                x1, y1 = (cx - bw / 2) * img_w, (cy - bh / 2) * img_h
                x2, y2 = (cx + bw / 2) * img_w, (cy + bh / 2) * img_h
            else:  # polygon: x1 y1 x2 y2 ...
                xs, ys = vals[0::2], vals[1::2]
                x1, x2 = min(xs) * img_w, max(xs) * img_w
                y1, y2 = min(ys) * img_h, max(ys) * img_h
            out.append((cls, x1, y1, x2, y2))
    return out


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_boxes(pred_boxes, pred_scores, gt_boxes, iou_thr=0.5):
    """Greedy matching, highest score first. Returns a True/False list (true positive?) per prediction."""
    order = sorted(range(len(pred_boxes)), key=lambda i: -pred_scores[i])
    used = set()
    flags = [False] * len(pred_boxes)
    for i in order:
        best, best_iou = -1, iou_thr
        for g, gb in enumerate(gt_boxes):
            if g in used:
                continue
            v = iou(pred_boxes[i], gb)
            if v >= best_iou:
                best, best_iou = g, v
        if best >= 0:
            used.add(best)
            flags[i] = True
    return flags


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def average_precision(scores, is_tp, n_gt):
    scores, is_tp = np.asarray(scores, float), np.asarray(is_tp, float)
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = is_tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def precision_recall_at(scores, is_tp, n_gt, thr):
    scores, is_tp = np.asarray(scores, float), np.asarray(is_tp, float)
    sel = scores >= thr
    n, tp = int(sel.sum()), float(is_tp[sel].sum())
    return (tp / n if n else 0.0), (tp / n_gt if n_gt else 0.0)


def best_f1(scores, is_tp, n_gt):
    best = (0.0, 0.0, 0.0, 0.0)  # f1, thr, precision, recall
    for thr in np.unique(scores):
        p, r = precision_recall_at(scores, is_tp, n_gt, thr)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        if f1 > best[0]:
            best = (f1, float(thr), p, r)
    return best


def cross_validated_fused(det, seg, ok, groups, k=5, seed=0):
    """Fit logistic fusion on some images, score the held-out images. Returns fused scores and fitted weights."""
    det, seg, ok, groups = map(np.asarray, (det, seg, ok, groups))
    imgs = np.unique(groups)
    k = max(2, min(k, len(imgs)))
    rng = np.random.default_rng(seed)
    rng.shuffle(imgs)
    fold_of = {img: i % k for i, img in enumerate(imgs)}
    folds = np.array([fold_of[g] for g in groups])
    out = np.zeros(len(det))
    for f in range(k):
        te, tr = folds == f, folds != f
        if te.sum() == 0:
            continue
        if tr.sum() == 0 or ok[tr].min() == ok[tr].max():
            out[te] = det[te]  # degenerate training fold: fall back to detection score
            continue
        w = fit_fusion_weights(det[tr], seg[tr], ok[tr])
        out[te] = fused_with_sigmoid(det[te], seg[te], *w)
    weights = fit_fusion_weights(det, seg, ok) if ok.min() != ok.max() else (0.0, 0.0, 0.0)
    return out, weights


def evaluate_humans(det, seg, ok, groups, n_gt):
    det, seg, ok = np.asarray(det, float), np.asarray(seg, float), np.asarray(ok, bool)
    fixed = fusion.fuse_numpy(det, seg)
    cv, weights = cross_validated_fused(det, seg, ok, groups)
    schemes = {
        "YOLO only": det,
        "Segmentation only": seg,
        "Fixed fusion 0.70/0.30": fixed,
        "Fitted fusion (CV)": cv,
    }
    results = {name: average_precision(s, ok, n_gt) for name, s in schemes.items()}
    ops = {
        "YOLO only @ det>=0.25": precision_recall_at(det, ok, n_gt, 0.25),
        "Fixed fusion @ fused>=0.50": precision_recall_at(fixed, ok, n_gt, 0.50),
    }
    f1s = {name: best_f1(s, ok, n_gt) for name, s in schemes.items()}
    return results, ops, f1s, weights


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def save_chart(person_ap, weapon_ap, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping chart (pip install matplotlib)")
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [4, 2]})
    names = list(person_ap)
    a1.bar(range(len(names)), [person_ap[n] for n in names], color=["#4C72B0", "#999999", "#DD8452", "#55A868"])
    a1.set_xticks(range(len(names)))
    a1.set_xticklabels(names, rotation=15, ha="right")
    a1.set_ylabel("AP@0.5")
    a1.set_title("Camouflaged person: ranking by score type")
    a1.set_ylim(0, 1)
    for i, n in enumerate(names):
        a1.text(i, person_ap[n] + 0.01, f"{person_ap[n]:.3f}", ha="center")
    a2.set_title("Weapon detection")
    a2.set_ylim(0, 1)
    if weapon_ap:
        wn = list(weapon_ap)
        a2.bar(range(len(wn)), [weapon_ap[n] for n in wn], color=["#C44E52", "#8172B2"])
        a2.set_xticks(range(len(wn)))
        a2.set_xticklabels(wn)
        for i, n in enumerate(wn):
            a2.text(i, weapon_ap[n] + 0.01, f"{weapon_ap[n]:.3f}", ha="center")
    else:
        a2.set_xticks([])
        a2.text(0.5, 0.5, "No weapon labels\nin this sample", ha="center", va="center",
                transform=a2.transAxes, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--conf", type=float, default=0.1, help="minimum person confidence kept for evaluation")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only N images (0 = all)")
    ap.add_argument("--shuffle", action="store_true",
                    help="pick the --limit images at random (seeded) instead of the first N by filename; "
                         "use this so the sample mixes all dataset sources and includes weapon images")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="fusion_and_deployment/eval_output")
    args = ap.parse_args()

    import cv2
    device = pick_device()
    yolo, weapon_model, sinet = load_models(device)
    os.makedirs(args.out, exist_ok=True)

    files = sorted(f for f in os.listdir(args.images)
                   if f.lower().endswith(IMAGE_EXTENSIONS) and not f.startswith("."))
    if args.shuffle:
        np.random.default_rng(args.seed).shuffle(files)
    if args.limit:
        files = files[: args.limit]

    rows = []                       # person boxes: image index, det, seg, is_tp
    n_gt_person = 0
    weapon = {"Unified": [], "Weapon-only": []}   # (score, is_tp)
    n_gt_weapon = 0
    n_imgs_with_weapon = 0

    for idx, fname in enumerate(files):
        path = os.path.join(args.images, fname)
        img = cv2.imread(path)
        if img is None:
            print(f"[skip unreadable] {fname}")
            continue
        h, w = img.shape[:2]
        gts = read_yolo_labels(os.path.join(args.labels, os.path.splitext(fname)[0] + ".txt"), w, h)
        gt_h = [g[1:] for g in gts if g[0] == HUMAN]
        gt_w = [g[1:] for g in gts if g[0] == WEAPON]
        n_gt_person += len(gt_h)
        n_gt_weapon += len(gt_w)
        n_imgs_with_weapon += int(len(gt_w) > 0)

        # people: detector + segmentation refinement
        try:
            dets = refine_image(img, yolo, weapon_model, sinet, device, conf=args.conf, with_weapons=False)
        except Exception as e:
            print(f"[skip] {fname}: {e}")
            continue
        hum = [d for d in dets if d["cls"] == HUMAN and d.get("seg_conf") is not None]
        flags = match_boxes([d["box"] for d in hum], [d["det_conf"] for d in hum], gt_h)
        for d, tp in zip(hum, flags):
            rows.append((idx, d["det_conf"], d["seg_conf"], int(tp)))

        # weapons: unified vs specialist, low threshold so the full curve is visible
        for name, model in (("Unified", yolo), ("Weapon-only", weapon_model)):
            r = model.predict(path, conf=0.05, device=device, verbose=False)[0]
            wb = [b.tolist() for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()) if int(c) == WEAPON]
            ws = [float(s) for s, c in zip(r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()) if int(c) == WEAPON]
            wf = match_boxes(wb, ws, gt_w)
            weapon[name] += list(zip(ws, wf))
        if (idx + 1) % 25 == 0:
            print(f"  processed {idx + 1}/{len(files)}")

    if not rows:
        print("No person detections to evaluate.")
        return
    groups, det, seg, ok = (np.array(c) for c in zip(*rows))
    with open(os.path.join(args.out, "per_box_scores.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["det_conf", "seg_conf", "is_correct"])
        wr.writerows(zip(det, seg, ok))

    results, ops, f1s, weights = evaluate_humans(det, seg, ok, groups, n_gt_person)
    print(f"\n=== PEOPLE: {len(files)} images, {n_gt_person} ground-truth people, {len(rows)} predicted boxes "
          f"({int(ok.sum())} correct at IoU 0.5) ===")
    print("AP@0.5 by ranking score:")
    for k, v in results.items():
        f1, thr, p, r = f1s[k]
        print(f"  {k:<26} AP={v:.3f}   best F1={f1:.3f} (threshold {thr:.2f}, precision {p:.2f}, recall {r:.2f})")
    print("Operating points:")
    for k, (p, r) in ops.items():
        print(f"  {k:<30} precision={p:.3f} recall={r:.3f}")
    print(f"Fitted fusion weights (all data): W_DET={weights[0]:.3f} W_SEG={weights[1]:.3f} BIAS={weights[2]:.3f} (use with sigmoid)")

    weapon_ap = {}
    print(f"\n=== WEAPONS: {n_gt_weapon} ground-truth weapons in {n_imgs_with_weapon} images ===")
    if n_gt_weapon == 0:
        print("  No weapon labels in this sample, so there is nothing to score. "
              "Re-run with --shuffle (or without --limit) to include weapon images.")
    else:
        for name, pairs in weapon.items():
            if pairs:
                s, t = zip(*pairs)
                weapon_ap[name] = average_precision(s, t, n_gt_weapon)
                p, r = precision_recall_at(s, t, n_gt_weapon, 0.25)
            else:
                weapon_ap[name], p, r = 0.0, 0.0, 0.0
            print(f"  {name:<24} AP={weapon_ap[name]:.3f}   @conf>=0.25: precision={p:.3f} recall={r:.3f}")

    save_chart(results, weapon_ap, os.path.join(args.out, "comparison.png"))
    print(f"\nSaved: {args.out}/per_box_scores.csv, {args.out}/comparison.png")
    print("Caveats: The weapon specialist may have trained on some of these images (inflates its weapon scores); "
          "person AP only covers boxes with confidence >= --conf; fitted fusion is cross-validated by image.")


if __name__ == "__main__":
    main()