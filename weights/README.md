# Weights

Weight files are not stored in git. Download them from the **[Releases page](https://github.com/nakuldagade/CAMOVISION-X/releases)**
and put them in this folder with exactly these names.

| File | Size | Used by | What it is |
|---|---:|---|---|
| `weapon_detector.pt` | about 52 MB | Weapon Detection, Segmentation Refinement | YOLOv8m, one class (`weapon`). The best checkpoint (epoch 80). |
| `unified_detector.pt` | about 52 MB | Unified Detection, Segmentation Refinement | YOLOv8m, two classes (`weapon`, `camouflaged_human`). |
| `camo_human_sinet_v2.pth` | about 108 MB | Camouflaged-Human Segmentation, Segmentation Refinement | SINet-V2 (Res2Net-50) fine-tuned on humans in camouflage. Best epoch by validation MAE (0.01773). |
| `../fusion_and_deployment/fusion.onnx` | 186 bytes | Fusion and ONNX Export | The fusion graph. **This one is in the repo.** |

Quick download with the GitHub CLI:

```bash
gh release download v1.0 --repo nakuldagade/CAMOVISION-X --dir weights
```

## Other weights you may need

| File | Only needed to | Where from |
|---|---|---|
| `yolov8m.pt` (COCO) | train Unified Detection from scratch | downloaded automatically by Ultralytics |
| Official SINet-V2 checkpoint trained on camouflaged insects and animals | re-run the fine-tuning | [Google Drive link in the official SINet-V2 README](https://github.com/GewelsJI/SINet-V2) |

## Check your download

```bash
python fusion_and_deployment/fusion.py     # no weights needed: re-exports fusion.onnx and checks it against NumPy
```
