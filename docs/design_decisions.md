# Design decisions and lessons

Short notes on *why* the project looks the way it does. Each one cost us time to learn.

## 1. Why not DFAN, SAM or YOLOv8m-seg for the masks?

| Model | Decision | Reason |
|---|---|---|
| DFAN | Not used | No public implementation is available. |
| SAM (Segment Anything) | Not used | Reported to struggle on camouflage, where the object edges are hidden. |
| YOLOv8m-seg | Not used | Needs another full training cycle and has a generic segmentation head. |
| **SINet-V2** | **Chosen** | Built for camouflaged objects, and already fine-tuned on MoCH, Military Personnel and ACD1K. |

## 2. Why a specialist weapon model next to the unified one?

On hard cases, such as a rifle held in front of a camouflaged person, the unified model sometimes gave a weak score or no box at all.
The weapon-only model found the rifle with high confidence. Lowering the confidence threshold does not fix this:
it only reveals boxes the model already made. If the unified model produces no box, there is nothing to reveal.

| Weapon detector | AP@0.5 on a random labelled sample |
|---|---:|
| Weapon-only YOLOv8m | 0.826 |
| Unified YOLOv8m | 0.794 |

The gain is small, so the final pipeline takes people from the unified model and weapons from the specialist.
The weapon specialist may have seen some of those images during training, which could make its score look better than it is.

## 3. Train each model in one uninterrupted run

Restarting a session resets the optimizer state, the learning-rate schedule and the BatchNorm statistics.
An earlier weapon model that we kept training across several sessions behaved badly, so every final model
was trained in a single run, with a checkpoint every 25 epochs only as a safety net.

## 4. `optimizer='auto'` silently ignores `lr0`

With Ultralytics `optimizer='auto'`, the training log prints
"`optimizer=auto` found, ignoring `lr0=0.01` and `momentum=0.937`" and picks its own optimizer.
In the Weapon Detection run it chose AdamW with lr 0.002, even though `lr0=0.01` was set.
The Unified Detection run sets `optimizer='SGD'` explicitly so the learning rate is really used.
**Lesson:** if you set `lr0`, set `optimizer` too, and read the first lines of the training log.

## 5. Fusion is simple on purpose

`fused = 0.70 x detection + 0.30 x segmentation`, bias 0. The weights were chosen by hand and not tuned.
A plain weighted average is easy to explain and to check by hand. Fitting the weights on labelled data gave no gain over the default.

## 6. Check your labels by eye

Before every training run we drew the boxes on sample images from every dataset. This catches wrong class ids and bad mask-to-box conversions early.
