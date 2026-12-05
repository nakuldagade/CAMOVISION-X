# Datasets

Nothing in this folder is stored in the repository. Every dataset is downloaded from its original source.

## The seven sources

| Dataset | Source (exact link) | Licence | Images used | Used by | What we do to it |
|---|---|---|---|---|---|
| Weapon Detection v16 (Roboflow) | [yolov7test-u13vc/weapon-detection-m7qso](https://universe.roboflow.com/yolov7test-u13vc/weapon-detection-m7qso) · version 16 | CC BY 4.0 | 12,391 (10,900 train + 1,491 val) | Weapon Detection, Unified Detection | Every class (gun, heavy-weapon, knife) → one class `weapon` |
| EDI Weapon Detection (Roboflow) | [edi-detection/weapon-yolo8](https://universe.roboflow.com/edi-detection/weapon-yolo8) · version 1 | CC BY 4.0 | 9,359 (7,464 train + 1,895 val) | Weapon Detection, Unified Detection | Every class → `weapon`. Its 707-image test split is not used. |
| MoCH (Hugging Face) | [zifanyu/MoCH](https://huggingface.co/datasets/zifanyu/MoCH) | CC BY-NC 4.0 (non-commercial) | 4,091 frames, 98 video sequences | Camouflaged-Human Segmentation, Unified Detection | Frames → RGB JPEG, masks → 8-bit PNG. Masks → boxes for detection. |
| Military Personnel (Kaggle) | [ivanomelchenkoim11/military-personnel-dataset-dataset](https://www.kaggle.com/datasets/ivanomelchenkoim11/military-personnel-dataset-dataset) | Not stated on Kaggle ("Unknown") | 1,000 | Camouflaged-Human Segmentation, Unified Detection | Same as MoCH |
| ACD1K (Kaggle) | [aalihhiader/military-camouflage-soldiers-dataset-mcs1k](https://www.kaggle.com/datasets/aalihhiader/military-camouflage-soldiers-dataset-mcs1k) | CC0 (public domain) | 748 (Training folder) | Camouflaged-Human Segmentation, Unified Detection | Same as MoCH |
| camo_people (Roboflow) | [smoke-cgloa/camo_people](https://universe.roboflow.com/smoke-cgloa/camo_people) | TODO: check on the dataset page | about 1,078 | Unified Detection | Every class → `camouflaged_human` (class 1) |
| Military Assets, 12 classes (Kaggle) | [rawsi18/military-assets-dataset-12-classes-yolo8-format](https://www.kaggle.com/datasets/rawsi18/military-assets-dataset-12-classes-yolo8-format) | CC BY 4.0 | filtered to soldier images | Unified Detection | Keep `camouflage_soldier` and `soldier`, remap to class 1, drop images with neither |

Licences were read from each dataset page on 2026-12-05. Please re-check before you redistribute anything.
MoCH is non-commercial, and Military Personnel has no stated licence, so **do not re-host merged datasets that contain them**. Download them from the original sources.

## Counts

| Merged set | Train | Val | Total |
|---|---:|---:|---:|
| Weapon (Roboflow v16 + EDI), class `weapon` | 18,364 | 3,386 | 21,750 |
| Camouflaged human (5 sources), class `camouflaged_human` | 9,834 | 1,733 | 11,567 |
| **Unified (both)** | **28,198** | **5,119** | **33,317** |
| Segmentation pairs (MoCH + Military Personnel + ACD1K) | about 6,000 pairs, 85 / 15 split | | |

## How to rebuild everything

```bash
pip install -r requirements.txt

# 1. API keys (never commit them)
export ROBOFLOW_API_KEY=...        # free: https://app.roboflow.com/settings/api
export KAGGLE_USERNAME=...         # https://www.kaggle.com/settings -> Create New Token
export KAGGLE_KEY=...
# export HF_TOKEN=...              # optional, MoCH is public

# 2. Download all seven datasets into datasets/raw/<name>/
python datasets/download_datasets.py

# 3. Build the merged YOLO sets into datasets/built/{weapon,camouflaged_human,unified}/
python datasets/build_unified_dataset.py --link      # --link saves disk space

# 4. Build the segmentation set (Imgs/GT layout) into datasets/built/segmentation/
python camouflage_segmentation/prepare_data.py
```

## Folder layout after downloading

```
datasets/raw/
  roboflow_weapon_v16/{train,valid,test}/{images,labels}
  edi_weapon/{train,valid,test}/{images,labels}
  camo_people/{train,valid,test}/{images,labels}
  military_assets/military_object_dataset/{train,valid,test}/{images,labels} + *.yaml
  military_personnel/.../CamouflageData/{img,gt}
  acd1k/.../dataset-splitM/Training/{images,GT}
  moch/data/{Train,Validation}/<sequence>/{images,gts}
```

## How the boxes for the mask datasets are made

MoCH, Military Personnel and ACD1K only come with pixel masks, but YOLO needs boxes.
`build_unified_dataset.py` takes each **ground-truth mask** (not a model prediction), turns it into black and white,
finds the outer contours with `cv2.findContours`, drops any contour smaller than 50 pixels in area, and writes the
bounding rectangle of each remaining contour as a class-1 box. Before training, boxes were drawn on sample images
from every source and checked by eye.

## Notes and known gaps

* **camo_people version is TODO.** The version used for training is not recorded in the project files.
  The download script takes the newest version and prints which one it was. Please pin it once you know.
* The ACD1K Kaggle link says "mcs1k" in its name. The report and code call the 748-image set ACD1K.
* The 85 / 15 split uses seed 42 but the original file order was not saved, so the counts match the report
  while the individual validation images may differ.
