"""Camouflaged-Human Segmentation: original | probability heatmap | binary mask.

    python camouflage_segmentation/infer.py --source camouflage_segmentation/sample_input \
                                            --out camouflage_segmentation/sample_output
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import SINET_CODE_DIR, SINET_WEIGHTS, list_images, pick_device, require  # noqa: E402

SIZE = 352                                  # SINet-V2 input size
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_sinet(weights=SINET_WEIGHTS, device="cpu"):
    import torch
    sys.path.insert(0, str(SINET_CODE_DIR))          # makes `lib.*` importable
    from lib.Network_Res2Net_GRA_NCD import Network
    model = Network(channel=32, imagenet_pretrained=False)
    model.load_state_dict(torch.load(require(weights, "Download it first: see weights/README.md"), map_location=device))
    return model.to(device).eval()


def preprocess(img_bgr, device):
    """BGR -> RGB, 352x352, 0-1 scaling, ImageNet mean/std."""
    import torch
    x = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (SIZE, SIZE)).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)


def probability_map(model, img_bgr, device):
    """Per-pixel probability that the pixel belongs to a camouflaged person (original image size)."""
    import torch
    with torch.no_grad():
        res2 = model(preprocess(img_bgr, device))[3]       # the finest of the 4 maps
        prob = torch.sigmoid(res2).squeeze().cpu().numpy()
    return cv2.resize(prob, (img_bgr.shape[1], img_bgr.shape[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="camouflage_segmentation/sample_output")
    ap.add_argument("--weights", default=str(SINET_WEIGHTS))
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()

    device = pick_device()
    model = load_sinet(a.weights, device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in list_images(a.source):
        img = cv2.imread(str(path))
        prob = probability_map(model, img, device)
        heat = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
        mask = ((prob > a.threshold) * 255).astype(np.uint8)
        cv2.imwrite(str(out / f"{path.stem}_mask.png"), mask)
        panel = np.hstack([img, cv2.addWeighted(img, 0.5, heat, 0.5, 0), cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        cv2.imwrite(str(out / f"{path.stem}_panel.jpg"), panel)
        print("saved", path.name)


if __name__ == "__main__":
    main()
