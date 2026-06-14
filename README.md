# Part-Aware Continuous VAE for HumanML3D

This repository is a clean PartVAE export separated from the original VQ-VAE
experiments. It contains the continuous part-aware VAE model, training entry
point, eval-compatible utilities, and the exact overlap partition used for the
2026-06-14 A100 run.

Weights are not stored in this GitHub repository. The trained checkpoints live
in a separate Hugging Face model repository:

```text
https://huggingface.co/Tevior/partvae-overlap-128-20260614
```

## Layout

```text
models/PartVAE/part_vae.py              # PartVAE model
train_part_vae.py                       # training script with full resume state
options/option_part_vae.py              # CLI options
scripts/launch_partvae_overlap_20260614.sh
partition_analysis/skeleton_partition.json
docs/session_handoff_20260614_partvae.md
configs/partvae_overlap_128_20260614.json
```

## Model Contract

```text
input:  motion tensor (B, T, 263)
output: reconstructed motion tensor (B, T, 263)
latent: encode() -> (B, T_latent, num_parts, latent_dim)
eval:   forward() -> (pred_motion, kl_loss, latent_std)
```

The eval tuple is intentionally compatible with the existing
`evaluation_vqvae()` reconstruction metric path.

## Training

The exported launch script reproduces the active 2026-06-14 run:

```bash
bash scripts/launch_partvae_overlap_20260614.sh
```

The script expects the same local HumanML3D assets used by the original project:

```text
dataset/HumanML3D/
checkpoints/t2m/Comp_v6_KLD005/
checkpoints/t2m/text_mot_match/model/finest.tar
glove/
```

## Resume

Training writes both network-only and full training-state checkpoints:

```text
net_last.pth
train_state_latest.pth
net_best_fid.pth
net_best_div.pth
net_best_top1.pth
net_best_top3.pth
net_best_matching.pth
```

Resume with the same launch script plus `--resume-state`:

```bash
bash scripts/launch_partvae_overlap_20260614.sh \
  --resume-state /path/to/train_state_latest.pth
```

`--resume-state` restores model, optimizer, scheduler, RNG state, global/train
iteration counters, and best metric selectors.

## Exact 2026-06-14 Run

```text
dataname=t2m
partition_file=partition_analysis/skeleton_partition.json
latent_dim=128
encoder_emb_width=128
batch_size=256
lr=2e-4
total_iter=450000
warm_up_iter=1000
lr_scheduler=[300000]
down_t=2
stride_t=2
width=512
depth=3
dilation_growth_rate=3
loss_vel=0.5
recons_loss=l1_smooth
kl_weight=0.005
kl_anneal_iter=10000
eval_iter=5000
save_iter=5000
seed=123
```

## Notes

- This is not a VQ model and has no codebook.
- The overlap partition intentionally duplicates bridge/root-related motion
  channels while covering all 263 HumanML3D feature dimensions.
- The GitHub repository is for code and reproducibility metadata. Use the HF
  model repo for checkpoints and logs.

