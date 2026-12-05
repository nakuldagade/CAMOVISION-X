# Unified Detection

**Goal:** find weapons **and** camouflaged people in one pass, with one model.

![Unified Detection example](sample_output/sample_1_detected.jpg)

## Input and output

| | |
|---|---|
| **Input** | One RGB image (JPEG or PNG). Resized to 640 × 640 inside the model. |
| **Output** | Boxes with a class and a confidence. Class 0 = `weapon` (yellow), class 1 = `camouflaged_human` (green). Plus `detections.json`. |

## Method

* **Model:** YOLOv8m, starting from COCO-pretrained weights (`yolov8m.pt`), with 2 classes.
* **Training:** 100 epochs, early stopping patience 30, batch 64, image size 640, `lr0 = 0.01` with `optimizer = SGD` set explicitly,
  mosaic on (off for the last 10 epochs), **copy-paste augmentation 0.3** (pastes objects onto new backgrounds), checkpoint every 25 epochs.
  A 2–3 epoch pilot run came first to check the setup and the time per epoch.
* Trained on the college GPU cluster in one uninterrupted run of about 11.6 hours ([notes](../docs/training_environment.md)).

## Dataset: 33,317 images

| Class | Train | Val | Total |
|---|---:|---:|---:|
| Weapon (Weapon Detection data, class 0) | 18,364 | 3,386 | 21,750 |
| Camouflaged human (5 sources, class 1) | 9,834 | 1,733 | 11,567 |
| **Unified** | **28,198** | **5,119** | **33,317** |

The five camouflaged-human sources: **MoCH, Military Personnel, ACD1K, camo_people, Military Assets**.

**How the boxes were made**

| Source | What it has | What we did |
|---|---|---|
| MoCH, Military Personnel, ACD1K | pixel masks only | Took each **ground-truth mask**, found outer contours with `cv2.findContours`, dropped contours under 50 px of area, saved each bounding rectangle as a class-1 box |
| camo_people (about 1,078 images) | boxes | Remapped every class to 1 |
| Military Assets (12 classes) | boxes | Kept `camouflage_soldier` and `soldier`, remapped both to 1, dropped images with neither |

Each human source was split 85 / 15 with seed 42, so every source appears in both train and val.
The weapon data keeps its own split. Before training, boxes were drawn on sample images from every source and checked by eye.
Rebuild everything with `python datasets/build_unified_dataset.py` (see [datasets/README.md](../datasets/README.md)).

## How to train

```bash
python datasets/download_datasets.py
python datasets/build_unified_dataset.py --link
python unified_detection/train.py --data datasets/built/unified/data.yaml
```

## How to run inference

```bash
python unified_detection/infer.py --source unified_detection/sample_input --out unified_detection/sample_output
```

Needs `weights/unified_detector.pt` ([download](../weights/README.md)).

## Results (5,119 validation images)

We re-validated the shipped file: `weights/unified_detector.pt` is the checkpoint the training log marks as best (epoch 98 by Ultralytics' fitness score), and we ran validation on it ourselves.

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| **All classes (shipped file, our re-validation)** | **91.4%** | **80.0%** | **85.9%** | **63.6%** |
| Weapon | | | 83.6% | |
| Camouflaged human | | | 88.2% | |
| *Training log, last epoch (100), for reference* | 91.4% | 80.3% | 86.3% | 63.6% |

The small gap between the two overall rows (86.3 vs 85.9) is normal run-to-run variation between two validation passes. Per-class precision and recall were not recorded.

In plain words: most boxes the model draws are right, and it finds about 4 out of every 5 objects.
Camouflaged people are found a bit more reliably than weapons, because weapons are smaller and often partly hidden.

* Normalised confusion matrix: **0.90** of weapons and **0.93** of camouflaged humans are found. The two classes are almost never mixed up (0.01 of weapons are called a person). Missed objects (0.09 weapons, 0.06 humans) and false boxes on background are the main errors.
* Weapon AP@0.5 is close to the weapon-only model's (83.6% vs 84.3%), so adding the second class barely changed weapon accuracy. The validation sets differ, so this is a rough comparison.
* 
| Confusion matrix | Precision-recall curve | Recall-confidence curve |
|---|---|---|
| ![](../assets/results/unified_confusion_matrix.png) | ![](../assets/results/unified_pr_curve.png) | ![](../assets/results/unified_recall_confidence_curve.png) |

![Training curves](../assets/results/unified_training_curves.png)

The shipped file is described in [weights/README.md](../weights/README.md).

## Known issues and lessons

* Weapons held in front of a camouflaged person can be missed or scored low. That is why the final pipeline takes weapons from the Weapon Detection model ([Segmentation Refinement](../segmentation_refinement/README.md)).
* A box also covers grass, leaves and background around the person. The refinement stage fixes this with a mask.
* Set `optimizer` explicitly. `optimizer='auto'` ignores `lr0` ([design decisions](../docs/design_decisions.md)).
* Detector recall is the limit of the whole system: people missed here are missed everywhere downstream.
