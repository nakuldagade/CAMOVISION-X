#!/usr/bin/env bash
# Camouflaged-Human Segmentation: fine-tune SINet-V2 for humans in ghillie suits / field camouflage.
#
# Uses the official training script (Apache-2.0) with two tiny patches:
#   * num_workers 8 -> 0       (shared cluster nodes have a small /dev/shm)
#   * imagenet_pretrained=False (we load the full official checkpoint instead)
#
# Usage:  bash camouflage_segmentation/train.sh /path/to/official_Net_epoch_best.pth
set -euo pipefail
OFFICIAL_WEIGHTS="${1:?Give the path of the official pretrained SINet-V2 checkpoint (see weights/README.md)}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/runs/camouflage_segmentation"
DATA="$ROOT/datasets/built/segmentation"

mkdir -p "$WORK"
if [ ! -d "$WORK/SINet-V2" ]; then
  git clone --depth 1 https://github.com/GewelsJI/SINet-V2.git "$WORK/SINet-V2"
fi
cd "$WORK/SINet-V2"
sed -i.bak 's/num_workers=8/num_workers=0/' MyTrain_Val.py
sed -i.bak 's/model = Network(channel=32).cuda()/model = Network(channel=32, imagenet_pretrained=False).cuda()/' MyTrain_Val.py

# --epoch 21 runs epochs 1..20 (the official script counts from 1 and stops before --epoch)
python MyTrain_Val.py \
  --epoch 21 --lr 1e-5 --batchsize 16 --decay_epoch 10 \
  --load "$OFFICIAL_WEIGHTS" \
  --train_root "$DATA/train/" --val_root "$DATA/val/" \
  --save_path "$WORK/snapshot/"
echo "Best checkpoint (lowest validation MAE): $WORK/snapshot/Net_epoch_best.pth"
