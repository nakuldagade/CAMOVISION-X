# Camouflaged-Human Segmentation

**Goal:** outline, pixel by pixel, a person hiding in a ghillie suit or field camouflage.

![Segmentation example: original, heatmap, binary mask](sample_output/sample_1_panel.jpg)

*Left to right: original, probability heatmap, binary mask.*

## Input and output

| | |
|---|---|
| **Input** | One RGB image (JPEG or PNG). Resized to 352 × 352; BGR → RGB, scaled to 0-1, normalised with ImageNet mean and standard deviation. |
| **Output** | A **probability heatmap** (each pixel = chance it belongs to the hidden person) and a **binary mask** (heatmap > 0.5). |

## Method

* **Model:** SINet-V2 (*Search and Identification Network*) with a Res2Net-50 backbone.
  It first *searches* for a rough region, then *identifies* the object with group-reversal attention that sharpens the boundary.
  It gives 4 maps; we use only the most detailed one, then apply a sigmoid.
* **Transfer learning:** we start from the official checkpoint, which was trained on camouflaged insects and animals,
  and fine-tune it on camouflaged people. A low learning rate keeps what it already knows about camouflage.
* **Training setup:** 20 epochs, learning rate 1e-5 (decayed every 10 epochs), batch 16, 352 × 352,
  loss = weighted binary cross-entropy + weighted IoU, best model chosen by the **lowest validation MAE**.
  (`--epoch 21` in the official script runs epochs 1 to 20.)
* The network code in [sinet_v2/](sinet_v2/) is the official implementation (Apache-2.0). See [NOTICE.md](sinet_v2/NOTICE.md).

## Dataset

| Dataset | Source | Content |
|---|---|---|
| MoCH | Hugging Face | 98 video sequences, 4,091 frames with binary masks (keeps its own train / validation split) |
| Military Personnel | Kaggle | 1,000 images of people in military uniform with masks |
| ACD1K | Kaggle | 748 images of camouflaged soldiers with masks |

About 6,000 image-mask pairs in total. Military Personnel and ACD1K are split 85 / 15 (seed 42).
Images are RGB JPEG, masks are 8-bit grayscale PNG, in the `Imgs` / `GT` layout the SINet-V2 training script expects.
Links and licences: [datasets/README.md](../datasets/README.md).

## How to train

```bash
python datasets/download_datasets.py --only moch military_personnel acd1k
python camouflage_segmentation/prepare_data.py          # builds datasets/built/segmentation/
bash camouflage_segmentation/train.sh /path/to/official_checkpoint.pth
```

`train.sh` clones the official SINet-V2 repository and applies two small patches (no worker processes, no ImageNet download).
Where to get the official checkpoint: [weights/README.md](../weights/README.md).

## How to run inference

```bash
python camouflage_segmentation/infer.py --source camouflage_segmentation/sample_input \
                                        --out camouflage_segmentation/sample_output
```

Needs `weights/camo_human_sinet_v2.pth`. For each image it saves `<name>_mask.png` and a three-panel `<name>_panel.jpg`.

## Results

| Metric | Value |
|---|---|
| Validation MAE (best, epoch 19) | **0.01773** |
| Validation MAE at the last epoch (20) | 0.01820 |

**MAE** (mean absolute error) is the average per-pixel difference between the predicted probabilities and the true mask.
0.01773 means about 1.8% difference. Lower is better.
We did not measure IoU or Dice for this stage.

## Known issues and lessons

* This stage works on a whole image, so it says *where camouflage is*, not *how many people there are*. That is why the pipeline runs it on crops from the detector.
* Masks can leak into branches and leaves right next to the person.
* The cluster had a tiny `/dev/shm`, so training used zero worker processes ([notes](../docs/training_environment.md)).
