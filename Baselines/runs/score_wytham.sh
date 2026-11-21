#!/usr/bin/env bash
# Scores the pretrained weights and each fine-tuned epoch on the held-out Wytham site, inside the container.
# Usage (from Baselines): docker/run.sh bash runs/score_wytham.sh <intensity>
set -u
I=${1:-1.0}
OUT=runs/wytham_lr1e-4/scores
PRE=checkpoints/mulran_10cm/2021-09-14_08-59-00_3n24h_MulRan_v10_q29_4s_263039.pth
for tag in pretrained epoch0 epoch1 epoch2 epoch3 epoch4; do
  if [ $tag = pretrained ]; then CK=$PRE; else CK=training/checkpoints/2026-11-20_17-25-25_wytham_lr1e-4_0_$tag; fi
  python3 logg3d_baseline.py --data-root /data --sites wytham_data --checkpoint $CK --intensity-value $I > $OUT/${tag}_i$I.txt 2>&1
  echo "$tag i=$I exit $?"
done
