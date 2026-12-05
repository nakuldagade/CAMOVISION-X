# Weapon Detection

**Goal:** find weapons (rifles, handguns, knives, wrapped or camouflaged weapons) in a surveillance image.

![Weapon Detection example](sample_output/sample_1_weapons.jpg)

## Input and output

| | |
|---|---|
| **Input** | One RGB image (JPEG or PNG, any size). It is resized to 640 × 640 inside the model. |
| **Output** | A list of boxes `[x1, y1, x2, y2]` with a confidence between 0 and 1, plus an annotated copy of the image (yellow boxes). |
| **Classes** | 1: `weapon` |

## Method

* **Model:** YOLOv8m (Ultralytics). "YOLO" means *You Only Look Once*: one network that finds all boxes in one pass.
* **One class only.** The two source datasets have different class lists (gun, heavy-weapon, knife and so on). All labels were remapped to a single class, `weapon`.
* **Training:** 150 epochs configured, batch 64, image size 640, `lr0 = 0.01`, mosaic augmentation on (switched off for the last 10 epochs), checkpoint every 25 epochs.
  Early stopping (patience 30) stopped training at **epoch 110**. The best checkpoint was at **epoch 80**.
* **Starting weights:** the reported run started from an earlier weapon model (trained before the datasets were merged), not from COCO weights.
  `train.py` defaults to `yolov8m.pt` so that anyone can run it.
* **Optimizer warning:** this run used `optimizer=auto`, which ignored `lr0` and chose AdamW with lr 0.002 (see [design decisions](../docs/design_decisions.md)).

## Dataset

| Source | Train | Val | Total |
|---|---:|---:|---:|
| Roboflow Weapon Detection v16 | 10,900 | 1,491 | 12,391 |
| EDI Weapon Detection | 7,464 | 1,895 | 9,359 |
| **Merged (class `weapon`)** | **18,364** | **3,386** | **21,750** |

Links, licences and how to download: [datasets/README.md](../datasets/README.md).

## How to train

```bash
python datasets/download_datasets.py
python datasets/build_unified_dataset.py --link
python weapon_detection/train.py --data datasets/built/weapon/data.yaml
```

Change the settings in the `DEFAULTS` block at the top of [train.py](train.py) or pass flags such as `--epochs 100`.

## How to run inference

```bash
python weapon_detection/infer.py --source weapon_detection/sample_input --out weapon_detection/sample_output
```

Needs `weights/weapon_detector.pt` ([download](../weights/README.md)).

## Results

Validation: 3,386 images, 4,592 weapon instances.

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| Final epoch (110) | 91.3% | 77.8% | 83.3% | 62.5% |
| **Best checkpoint (epoch 80), the file we ship** | 89.7% | 78.8% | 84.3% | 63.2% |

*Precision* = how many of the boxes it draws are real weapons. *Recall* = how many real weapons it finds.
*mAP@0.5* = overall score when a box counts as correct if it overlaps the true box by at least 50%.

We re-validated `weapon_detector.pt` on the 3,386 weapon images of the validation set and got P 89.7%, R 78.8%, mAP@0.5 84.3%, mAP@0.5:0.95 63.1%. That is the epoch-80 row (the training log says 63.2%; the small gap comes from a different validation run).

| Normalised confusion matrix | Precision-recall curve |
|---|---|
| ![](../assets/results/weapon_confusion_matrix.png) | ![](../assets/results/weapon_pr_curve.png) |

Because there is only one class, every false detection is counted in the weapon row of the background column.

## Known issues and lessons

* Small, partly hidden weapons are the hardest. About 1 in 5 weapons is still missed (recall 78.8%).
* The model can fire on textures that look like a rifle.
* Do not compare this table directly with the Unified Detection table: that validation set also contains people.
* Train in one uninterrupted run. Restarting resets the optimizer and learning-rate schedule.
