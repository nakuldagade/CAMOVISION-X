# Segmentation Refinement

**Goal:** turn every camouflaged-person *rectangle* into a pixel-level *silhouette*, and give each one a segmentation confidence.

![Segmentation Refinement example](sample_output/refinement_example.jpg)

*Green box = camouflaged person, red = SINet-V2 mask, yellow box = weapon.*

![Refinement flow](../assets/refinement_flow.png)

## Input and output

| | |
|---|---|
| **Input** | One RGB image. |
| **Output** | For every camouflaged person: box, detection confidence, full-size mask, **segmentation confidence**. For every weapon: box and detection confidence. Plus an annotated image. |

## Method (what happens to one image)

1. Run the **Unified Detection** model with confidence 0.25 and keep only `camouflaged_human` boxes.
2. **Pad** each box by 15% of its width (left and right) and 15% of its height (top and bottom), clip to the image, and crop.
3. Resize the crop to **352 × 352** and normalise it (ImageNet mean and standard deviation).
4. Run the **fine-tuned SINet-V2**. Take the finest of its four maps and apply a **sigmoid**, so every pixel is a probability.
5. Resize the probabilities back to the crop size and paste them into a full-size mask at the crop position.
6. **Segmentation confidence** = the average probability of the pixels above 0.5. (Coverage and box probability are also computed, but they were not useful and are not used.)
7. **Weapons** come from the **Weapon Detection** model (confidence 0.25). They are **not segmented**, because SINet-V2 was fine-tuned on people only.

| Parameter | Value |
|---|---|
| Person detector | Unified Detection YOLOv8m, confidence 0.25 |
| Weapon detector | Weapon Detection YOLOv8m, confidence 0.25 |
| Segmentation model | Fine-tuned SINet-V2 |
| Box padding | 15% on each side |
| Crop input size | 352 × 352 |
| Mask threshold | 0.5 |

No new training and no new data are needed here: this stage reuses the two models trained earlier.

## Why SINet-V2 and not something else?

| Model considered | Decision | Reason |
|---|---|---|
| DFAN | Not used | No public implementation |
| SAM | Not used | Struggles on camouflage where object edges are hidden |
| YOLOv8m-seg | Not used | Needs another training cycle and has a generic head |
| **SINet-V2** | **Chosen** | Built for camouflage, already fine-tuned on camouflaged people |

## Why the weapon boxes come from the specialist model

| Weapon detector | AP@0.5 on a random labelled sample |
|---|---:|
| Weapon Detection model (specialist) | **0.826** |
| Unified Detection model | 0.794 |

For hard cases, such as a rifle in front of a camouflaged person, the specialist found weapons the unified model missed or scored low.
Lowering the threshold does not help if the unified model made no box at all.

## How to run

```bash
python segmentation_refinement/refine.py --source segmentation_refinement/sample_input \
                                          --out segmentation_refinement/sample_output
```

Needs `weapon_detector.pt`, `unified_detector.pt` and `camo_human_sinet_v2.pth` in `weights/`.
In your own code: `from segmentation_refinement.refine import load_models, refine_image`.

## Results

This stage has no ground-truth masks, so mask quality was **not** measured with IoU or Dice. What we have is visual overlays and the segmentation model's validation MAE (0.01773).
What we saw:

* **The masks follow the outline of the person closely**, even on busy natural backgrounds. A box alone cannot show this.
* The mask output is the main value of this stage.

## Known issues and lessons

* **Segmentation confidence is almost constant** (about 0.87 to 0.99). It is an average over pixels that are already above 0.5, so it stays high even when the detector is unsure about the box. It rarely separates right detections from wrong ones.
* **Coverage** (how much of the box the mask fills) and **box probability** did not separate right from wrong either, so they are computed but not used.
* **Mask leakage:** in cluttered scenes the mask can stretch into branches and leaves next to the person.
* **Duplicate boxes:** YOLO removes duplicates only when two boxes overlap by more than 0.7 (IoU). Two boxes that overlap by about 0.65 are both kept.
