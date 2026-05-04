#!/usr/bin/env bash
set -euo pipefail
cd /home/binke/work/backbone_se_yolo/se-yolov2-tse7xw_v12_20260429
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=5,6,7
mkdir -p runs/backbone_tse7xw_yolov2_v12_latest
/drive1/venvs/yolo/bin/torchrun --standalone --nproc_per_node=3 \
  train_backbone_tse.py \
  --config configs/coco2017_backbone_tse7xw_v12_latest.yaml \
  2>&1 | tee runs/backbone_tse7xw_yolov2_v12_latest/train.log
