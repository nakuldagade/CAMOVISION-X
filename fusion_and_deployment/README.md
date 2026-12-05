# Fusion and ONNX Export

**Goal:** combine everything into one final answer: which weapons, which people, how sure we are about each person, and how many of each.

![Final pipeline example](sample_output/fusion_example.jpg)

*Green = Confirmed person (with red mask), orange = Uncertain person, yellow = weapon. This scene has one Confirmed and three Uncertain people and no weapon.*

![Fusion flow](../assets/fusion_flow.png)

## Input and output

| | |
|---|---|
| **Input** | One RGB image. |
| **Output** | An annotated image (`<name>_final.jpg`) and `counts.json` with the number of weapons, Confirmed people and Uncertain people. |

## Method

For every camouflaged person found by [Segmentation Refinement](../segmentation_refinement/README.md) we have two numbers: the detector's confidence (`det`) and the segmentation confidence (`seg`). We mix them:

```
fused = 0.70 x det + 0.30 x seg          (bias 0)
fused >= 0.50  ->  Confirmed  (green box)
fused <  0.50  ->  Uncertain  (orange box)
```

* Weapons are **not** fused. They keep their own detection confidence and get a yellow box.
* The mixing is a tiny **ONNX graph** (MatMul, Add, Identity; opset 13) of 186 bytes, run with ONNX Runtime on the CPU.
  Writing it as ONNX means the same file can run anywhere ONNX Runtime runs, with no PyTorch needed for this step.
* We checked the ONNX output against plain NumPy on 50 random score pairs (seed 0). The largest difference was **5.96e-08**.
* The 0.70 / 0.30 weights were chosen by hand, not tuned.

## How to run

```bash
python fusion_and_deployment/run_pipeline.py --source fusion_and_deployment/sample_input \
                                              --out fusion_and_deployment/sample_output
```

Needs all three files in `weights/` ([download](../weights/README.md)). To re-create `fusion.onnx` and re-check it against NumPy:

```bash
python fusion_and_deployment/fusion.py
```

To redo the comparison below on your own labelled images:

```bash
python fusion_and_deployment/evaluate.py --help
```

## Does fusion help? An honest answer

We ranked camouflaged-person boxes in four ways (AP@0.5, higher is better):

| Ranking by | AP@0.5 |
|---|---:|
| Detection confidence only | **0.839** |
| Segmentation confidence only | 0.705 |
| Fusion 0.70 / 0.30 (the one we ship) | 0.831 |
| Fusion with weights fitted on data (cross-validated) | 0.838 |

**Fusion matches the detector but does not clearly beat it.** The segmentation confidence is about 0.9 for almost every box, so it adds very little signal.
Fitting the weights on data gave no real gain either.

| Weapon detector | AP@0.5 |
|---|---:|
| Weapon Detection model (specialist) | **0.826** |
| Unified Detection model | 0.794 |

Both comparisons come from the same labelled sample; the size of the person sample is TODO (check `evaluate.py` output). The weapon specialist may have seen some of these images in training, which could flatter its score.

## What this stage is really worth

* The **mask** of each person, which a box cannot give.
* One **count** of weapons and people per image, in one picture.
* A cheap **Confirmed / Uncertain** label. Because the fused score is almost the detector score, treat it as "how sure the detector is", not as an independent second opinion.

## Known issues and lessons

* **Detector recall is the real limit.** A person the detector misses is missed by every later step; re-scoring cannot bring them back.
* The segmentation confidence is nearly constant, so it hardly moves the fused score.
* Uncertain does not mean wrong, and Confirmed does not mean right. Both labels come from a score, not from the ground truth.
* Masks can leak into nearby branches and leaves. Weapons have no mask.
* Mixing two confidences with fixed weights is simple on purpose ([design decisions](../docs/design_decisions.md)). A learned combination is future work, but it needs a segmentation score that actually separates right from wrong detections.
