"""Full CamoVisionX pipeline: image in -> annotated image + counts out.

    python fusion_and_deployment/run_pipeline.py --source fusion_and_deployment/sample_input \
                                                 --out fusion_and_deployment/sample_output

Colours: yellow box = weapon | green box + red mask = Confirmed person | orange box = Uncertain person.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_and_deployment import fusion  # noqa: E402
from common import list_images, pick_device  # noqa: E402
from segmentation_refinement.refine import MASK_THRESHOLD, load_models, refine_image  # noqa: E402

BGR = {"confirmed": (0, 200, 0), "uncertain": (0, 140, 255), "weapon": (0, 255, 255)}


def draw_final(img, dets):
    over = img.copy()
    for d in dets:
        if d["status"] == "confirmed" and d["mask"] is not None:
            over[d["mask"] > MASK_THRESHOLD] = (0, 0, 255)
    out = cv2.addWeighted(over, 0.40, img, 0.60, 0)
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        color = BGR[d["status"]]
        name = "weapon" if d["status"] == "weapon" else f"person-{d['status']}"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{name} {d['fused']:.2f}", (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out


def run_on_image(img, unified, weapon, sinet, session, device):
    dets = fusion.apply_fusion(refine_image(img, unified, weapon, sinet, device), session)
    return draw_final(img, dets), dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="image file or folder")
    ap.add_argument("--out", default="fusion_and_deployment/sample_output")
    a = ap.parse_args()

    if not fusion.ONNX_PATH.exists():
        fusion.export_onnx()
    assert fusion.verify(), "ONNX fusion does not match the NumPy reference"
    device = pick_device()
    unified, weapon, sinet = load_models(device)
    session = fusion.load_session()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path in list_images(a.source):
        img = cv2.imread(str(path))
        annotated, dets = run_on_image(img, unified, weapon, sinet, session, device)
        cv2.imwrite(str(out / f"{path.stem}_final.jpg"), annotated)
        c = fusion.counts(dets)
        summary[path.name] = {"confirmed_people": c["confirmed"], "uncertain_people": c["uncertain"], "weapons": c["weapon"]}
        print(f"{path.name}: confirmed={c['confirmed']} uncertain={c['uncertain']} weapons={c['weapon']}")
    (out / "counts.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
