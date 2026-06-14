#!/usr/bin/env bash
set -euo pipefail

cd /iridisfs/scratch/ts1v23/workspace/part-aware-vqvae

source /scratch/ts1v23/.conda/etc/profile.d/conda.sh
conda activate tlcontrol

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

python -u train_part_vae.py \
  --dataname t2m \
  --exp-name partvae_overlap_128_20260614 \
  --partition-file /iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/partition_analysis/skeleton_partition.json \
  --latent-dim 128 \
  --encoder-emb-width 128 \
  --down-t 2 \
  --stride-t 2 \
  --width 512 \
  --depth 3 \
  --dilation-growth-rate 3 \
  --batch-size 256 \
  --window-size 64 \
  --lr 2e-4 \
  --total-iter 450000 \
  --warm-up-iter 1000 \
  --lr-scheduler 300000 \
  --gamma 0.05 \
  --weight-decay 0.0 \
  --loss-vel 0.5 \
  --recons-loss l1_smooth \
  --kl-weight 0.005 \
  --kl-anneal-iter 10000 \
  --kl-reduction sum \
  --eval-iter 5000 \
  --save-iter 5000 \
  --seed 123 \
  "$@"
