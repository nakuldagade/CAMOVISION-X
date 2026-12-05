<p align="center">
  <img src="assets/banner.png" alt="CamoVision X banner" width="100%"/>
</p>

# <p align=center>CamoVision X: AI-Powered Detection of Concealed & Adversarial Camouflage</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Ultralytics-YOLOv8-111F68" alt="Ultralytics YOLOv8"/>
  <img src="https://img.shields.io/badge/ONNX%20Runtime-fusion%20layer-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT licence"/>
</p>

> Final-year project, B.E. Information Technology, Dwarkadas J. Sanghvi College of Engineering (DJSCE), Mumbai.
> Author: **Nakul Dagade**

## 1. What is this?

**CamoVision X is one pipeline that finds hidden weapons and camouflaged people in a surveillance image, outlines each person pixel by pixel, and says how sure it is.**

* Finds **weapons** (yellow boxes).
* Finds **camouflaged humans**, for example people in ghillie suits (a suit covered in strips of cloth and grass).
* Draws an exact **mask** (red) around each person, not just a rectangle.
* Labels every person **Confirmed** (green) or **Uncertain** (orange), and counts them.

### Why is camouflage detection hard?

* Camouflage is **designed** to look like the background: same colours, same textures, broken-up outline.
* A normal detector looks for edges and shapes, and a hidden person has almost none.
* Weapons are small, often wrapped in the same camouflage cloth, and half hidden by branches or by the person.
* Most public datasets are about animals and insects, or about clearly visible people, so there is little training data.

## 2. Demo: before and after

<p align="center">
  <img src="assets/demo/camovisionx_demo.gif" alt="Before and after demo" width="100%"/>
</p>

*Full video (about 54 s): [assets/demo/camovisionx_demo.mp4](assets/demo/camovisionx_demo.mp4). Segmentation only (original, heatmap, mask): [assets/demo/segmentation_demo.gif](assets/demo/segmentation_demo.gif).*

*Two of the scenes are deliberate failure and uncertainty cases, so you can see where the system struggles.*

## 3. Pipeline

<p align="center">
  <img src="assets/pipeline_overview.png" alt="Pipeline overview" width="100%"/>
</p>

Each model was trained and tested on its own first. We only moved on once it was stable, so we always knew where a problem came from.

| Stage | What it does | Model | Folder |
|---|---|---|---|
| **Weapon Detection** | Finds weapons in an image | YOLOv8m, 1 class | [weapon_detection](weapon_detection/) |
| **Camouflaged-Human Segmentation** | Outlines hidden people pixel by pixel | SINet-V2, fine-tuned | [camouflage_segmentation](camouflage_segmentation/) |
| **Unified Detection** | Finds weapons *and* camouflaged people in one pass | YOLOv8m, 2 classes | [unified_detection](unified_detection/) |
| **Segmentation Refinement** | Crops each person box, gets a pixel mask and a segmentation confidence | Unified detector + SINet-V2 | [segmentation_refinement](segmentation_refinement/) |
| **Fusion and ONNX Export** | Mixes the two confidences, decides Confirmed or Uncertain, counts | Tiny ONNX graph | [fusion_and_deployment](fusion_and_deployment/) |

**How a final answer is made.**
`fused = 0.70 × detection confidence + 0.30 × segmentation confidence`.
Fused ≥ 0.50 → **Confirmed** (green box + red mask). Below 0.50 → **Uncertain** (orange box).
Weapons are not fused. They keep their own confidence (yellow box).

## 4. Results

### Key numbers

| Stage | Dataset size | Result |
|---|---|---|
| Weapon Detection | 21,750 images (18,364 train / 3,386 val) | **P 89.7% · R 78.8% · mAP@0.5 84.3%** · mAP@0.5:0.95 63.2% (shipped, epoch 80). Last epoch (110): 91.3 / 77.8 / 83.3 / 62.5 |
| Camouflaged-Human Segmentation | about 6,000 image-mask pairs | Validation **MAE 0.01773** (best epoch 19 of 20) |
| Unified Detection | 33,317 images (28,198 train / 5,119 val) | **P 91.4% · R 80.3% · mAP@0.5 86.3%** · mAP@0.5:0.95 63.6%. Weapon 84.3%, camouflaged human 88.2% (AP@0.5). These are the final results of the pipeline, see below |
| Segmentation Refinement | no new data | Pixel mask + segmentation confidence per person (no ground-truth masks, so no IoU or Dice) |
| Fusion and ONNX Export | n/a | ONNX output matches NumPy: max difference **5.96e-08** (50 random score pairs, seed 0) |

*P = precision, R = recall, mAP = mean average precision. Higher is better, except MAE where lower is better.*

### Final results (what the full pipeline delivers)

The fusion step does not move or add boxes: it only labels each person Confirmed or Uncertain. So the final detection quality of the pipeline is the quality of the **Unified Detection** model it runs on, measured on its 5,119 validation images.

| Metric | All classes | Weapon | Camouflaged human |
|---|---:|---:|---:|
| Precision | **91.4%** | n/a | n/a |
| Recall | **80.3%** | n/a | n/a |
| F1 (from the P and R above) | **85.5%** | n/a | n/a |
| mAP@0.5 | **86.3%** | 84.3% | 88.2% |
| mAP@0.5:0.95 | **63.6%** | n/a | n/a |
| Found (normalised confusion matrix diagonal) | n/a | **0.90** | **0.93** |

<p align="center">
  <img src="assets/results/unified_confusion_matrix.png" alt="Final normalised confusion matrix" width="70%"/>
</p>

*Final normalised confusion matrix. Each column is a true class and sums to 1. Weapons are found 90% of the time and camouflaged people 93%. Only 1% of weapons are called a person, and no person is called a weapon. The remaining errors are missed objects (9% of weapons, 6% of people) and boxes drawn on background (the right-hand column).*

Detection has no single "accuracy" number, because there are no true-negative boxes to count, so we report precision, recall, F1 and mAP, which are the standard measures. The per-class precision and recall were not recorded. The Confirmed / Uncertain labels have no ground truth of their own; see the honest comparison below.

### Does fusion help? An honest answer

We ranked camouflaged-person boxes in four ways (AP@0.5, higher is better):

| Ranking by | AP@0.5 |
|---|---:|
| Detection confidence only | **0.839** |
| Segmentation confidence only | 0.705 |
| Fusion 0.70 / 0.30 (the one we ship) | 0.831 |
| Fusion with weights fitted on data (cross-validated) | 0.838 |

**Fusion matches the detector but does not clearly beat it.** The segmentation confidence is about 0.9 for almost every box, so it adds little signal.
The real value of the segmentation stage is the **pixel-level silhouette** of each person, which a box cannot give.
The biggest limit of the system is detector recall: people the detector misses cannot be recovered by re-scoring. See [fusion_and_deployment](fusion_and_deployment/README.md).

### Qualitative results

<p align="center">
  <img src="assets/results/qualitative_1.jpg" width="49%"/>
  <img src="assets/results/qualitative_2.jpg" width="49%"/>
</p>

*Green = Confirmed person with red mask, orange = Uncertain person, yellow = weapon.*

## 5. Datasets

All seven datasets are downloaded from their original sources. Links, licences and rebuild scripts are in [datasets/](datasets/README.md).

| Dataset | Source | Images | Used by |
|---|---|---:|---|
| Weapon Detection v16 | [Roboflow](https://universe.roboflow.com/yolov7test-u13vc/weapon-detection-m7qso) | 12,391 | Weapon Detection, Unified Detection |
| EDI Weapon Detection | [Roboflow](https://universe.roboflow.com/edi-detection/weapon-yolo8) | 9,359 | Weapon Detection, Unified Detection |
| MoCH | [Hugging Face](https://huggingface.co/datasets/zifanyu/MoCH) | 4,091 | Camouflaged-Human Segmentation, Unified Detection |
| Military Personnel | [Kaggle](https://www.kaggle.com/datasets/ivanomelchenkoim11/military-personnel-dataset-dataset) | 1,000 | Camouflaged-Human Segmentation, Unified Detection |
| ACD1K | [Kaggle](https://www.kaggle.com/datasets/aalihhiader/military-camouflage-soldiers-dataset-mcs1k) | 748 | Camouflaged-Human Segmentation, Unified Detection |
| camo_people | [Roboflow](https://universe.roboflow.com/smoke-cgloa/camo_people) | about 1,078 | Unified Detection |
| Military Assets (12 classes) | [Kaggle](https://www.kaggle.com/datasets/rawsi18/military-assets-dataset-12-classes-yolo8-format) | soldier images only | Unified Detection |

## 6. Repository structure

```
CamoVisionX/
├── README.md
├── LICENSE                      MIT
├── requirements.txt
├── common.py                    device choice, default weight paths
├── assets/                      banner, diagrams, demo GIF / video, result figures
├── weapon_detection/            train.py, infer.py, sample_input/, sample_output/, README.md
├── camouflage_segmentation/     prepare_data.py, train.sh, infer.py, sinet_v2/ (network code), samples, README.md
├── unified_detection/           train.py, infer.py, samples, README.md
├── segmentation_refinement/     refine.py, samples, README.md
├── fusion_and_deployment/       fusion.py, fusion.onnx, run_pipeline.py, evaluate.py, samples, README.md
├── datasets/                    README.md, download_datasets.py, build_unified_dataset.py
├── weights/                     README.md (download links)
└── docs/                        design_decisions.md, training_environment.md
```

## 7. Quick start

**Needs:** Python 3.10 or newer. A GPU is optional. The pipeline was checked on a laptop (Apple Silicon and CPU).

```bash
# 1. Install
git clone https://github.com/nakuldagade/CAMOVISION-X.git && cd CAMOVISION-X && pip install -r requirements.txt

# 2. Download the three weight files from the Releases page into weights/
gh release download v1.0 --repo nakuldagade/CAMOVISION-X --dir weights

# 3. Run the full pipeline on the sample images
python fusion_and_deployment/run_pipeline.py --source fusion_and_deployment/sample_input --out fusion_and_deployment/sample_output
```

You get an annotated image for each input plus `counts.json` with the number of confirmed people, uncertain people and weapons.
Use your own pictures with `--source path/to/image_or_folder`.

## 8. Stage-by-stage usage

Each stage folder has its own README with goal, input, method, dataset, training, inference, output and results.

| Stage | Train | Run |
|---|---|---|
| [Weapon Detection](weapon_detection/README.md) | `python weapon_detection/train.py --data ...` | `python weapon_detection/infer.py --source ...` |
| [Camouflaged-Human Segmentation](camouflage_segmentation/README.md) | `bash camouflage_segmentation/train.sh ...` | `python camouflage_segmentation/infer.py --source ...` |
| [Unified Detection](unified_detection/README.md) | `python unified_detection/train.py --data ...` | `python unified_detection/infer.py --source ...` |
| [Segmentation Refinement](segmentation_refinement/README.md) | no training | `python segmentation_refinement/refine.py --source ...` |
| [Fusion and ONNX Export](fusion_and_deployment/README.md) | no training | `python fusion_and_deployment/run_pipeline.py --source ...` |

**Preprocessing summary.** YOLO: resize to 640 × 640 and normalise (done inside Ultralytics).
SINet-V2: crop with 15% padding, resize to 352 × 352, BGR → RGB, scale to 0-1, ImageNet mean and standard deviation.

**Hardware.** Models were trained on the college GPU cluster. The final pipeline was checked on a laptop. See [docs/training_environment.md](docs/training_environment.md).

## 9. Design decisions and lessons

Full notes: [docs/design_decisions.md](docs/design_decisions.md).

* **Why not DFAN, SAM or YOLOv8m-seg for masks?** DFAN has no public implementation. SAM struggles where camouflage hides object edges. YOLOv8m-seg needs another training cycle and has a generic head. SINet-V2 is built for camouflage and was already fine-tuned on camouflaged people.
* **Why a weapon specialist next to the unified model?** On hard cases, such as a rifle in front of a camouflaged person, the specialist found weapons the unified model missed or scored low (AP@0.5 0.826 vs 0.794 on a random labelled sample).
* **Train in single, uninterrupted runs.** A restart resets the optimizer, the learning-rate schedule and the BatchNorm statistics.
* **`optimizer='auto'` silently ignores `lr0`.** The Weapon Detection log says "ignoring lr0=0.01" and uses AdamW with lr 0.002. Set the optimizer yourself if you want your learning rate.
* **Fusion is kept simple on purpose**: a weighted average with hand-chosen weights that is easy to explain and check.

## 10. Limitations and future work

**Limitations**

* **Detector recall is the main limit.** About 19% of camouflaged people were missed on the first evaluated sample, and re-scoring cannot bring them back.
* Segmentation confidence is almost constant (about 0.87 to 0.99), so it does not tell right from wrong detections.
* Masks can leak into nearby branches and leaves. Duplicate boxes can survive when two boxes overlap by about 0.65.
* No ground-truth masks for the final stage, so mask quality was judged visually and by the segmentation MAE only.
* The weapon specialist may have seen some validation images, which can make its score look better than it is.
* Weapons can be missed when hidden, and the weapon model can fire on textures.
* The pipeline works on single images, not on video.

**Future work**

* **Thermal imaging**, where body heat does not depend on colour camouflage.
* **Larger and more varied data**: more seasons, terrains, lighting, and weapons in hands.
* **Drone and edge deployment**, for example with TensorRT.
* **Tracking across frames**, so a person is counted once and confidence can improve over time.

## 11. Team and acknowledgements

* **Nakul Dagade**, B.E. Information Technology, DJSCE.

Thanks to:

* the **SINet-V2** authors for the *Concealed Object Detection* model and code (Apache-2.0),
* **Ultralytics** for YOLOv8,
* the dataset creators: **MoCH**, **ACD1K**, **Military Personnel** (Kaggle), **Military Assets** (Kaggle), and the Roboflow Universe datasets **Weapon Detection**, **EDI Weapon Detection** and **camo_people**.

## 12. Citation

```bibtex
@misc{camovisionx2026,
  title  = {CamoVision X: AI-Powered Detection of Concealed and Adversarial Camouflage},
  author = {Dagade, Nakul},
  year   = {2026},
  note   = {B.E. Information Technology project, Dwarkadas J. Sanghvi College of Engineering},
  url    = {https://github.com/nakuldagade/CAMOVISION-X}
}
```

Also cite the SINet-V2 paper ("Concealed Object Detection", IEEE TPAMI 2022) and Ultralytics YOLOv8 if you use those parts.

## 13. Licence

Code in this repository: [MIT](LICENSE). Third-party parts keep their own licences: SINet-V2 network code (Apache-2.0, see
[camouflage_segmentation/sinet_v2/NOTICE.md](camouflage_segmentation/sinet_v2/NOTICE.md)), Ultralytics YOLOv8 (AGPL-3.0, used as a library and for the trained weights),
and every dataset ([licences](datasets/README.md)). MoCH is non-commercial only.

---

**[⬆ back to top](#1-what-is-this)**
