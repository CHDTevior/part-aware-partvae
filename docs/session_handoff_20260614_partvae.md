# Handoff: overlap VQ-VAE record + PartVAE A100 launch

Date: 2026-06-14

Workspace:

```bash
cd /iridisfs/scratch/ts1v23/workspace/part-aware-vqvae
conda activate tlcontrol
```

## 1. Prior overlap VQ-VAE record

The last clean overlap VQ-VAE rerun is the baseline to compare against this PartVAE run.

Run directory:

```text
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/output/vq/2026-05-29-11-07-24_vq_overlap_top3_20260529/
```

Public HF export:

```text
https://huggingface.co/Tevior/part-aware-vqvae-overlap-top3-20260529
```

Core config:

```text
dataname=t2m
partition_file=/scratch/ts1v23/workspace/part-aware-vqvae/partition_analysis/skeleton_partition.json
nb_code=128
code_dim=128
output_emb_width=128
batch_size=256
lr=2e-4
total_iter=300000
warm_up_iter=1000
lr_scheduler=[200000]
down_t=2
stride_t=2
width=512
depth=3
dilation_growth_rate=3
loss_vel=0.5
recons_loss=l1_smooth
seed=123
```

Available checkpoints:

```text
net_best_fid.pth
net_best_div.pth
net_best_top1.pth
net_best_top3.pth
net_best_matching.pth
net_last.pth
```

Training-time selector metrics from `run.log`:

| Selector | Iter | FID | Top1 | Top2 | Top3 | Matching | Diversity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| best_fid | 165000 | 0.0153 | 0.5153 | 0.7021 | 0.7965 | 2.9400 | 9.6057 |
| best_top1 | 210000 | 0.0219 | 0.5372 | 0.7081 | 0.8012 | 2.9300 | 9.6410 |
| best_top3 | 60000 | 0.0366 | 0.5160 | 0.7154 | 0.8112 | 2.9063 | 9.3176 |
| best_matching | 160000 | 0.0426 | 0.5312 | 0.7114 | 0.8052 | 2.8848 | 9.5794 |
| last | 300000 | 0.0209 | 0.5140 | 0.7114 | 0.7999 | 2.9161 | 9.3756 |

Notes:

- This VQ-VAE was a single-A100 run, not DDP.
- `utils/eval_trans.py` already saves `net_best_top3.pth` in this checkout.
- The overlap JSON partition intentionally duplicates bridge/root-related channels; it covers all 263 feature dims.

## 2. New PartVAE code path

New files are isolated from the old VQ path:

```text
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/models/PartVAE/__init__.py
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/models/PartVAE/part_vae.py
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/options/option_part_vae.py
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/train_part_vae.py
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/PartVAE/README.md
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/scripts/launch_partvae_overlap_20260614.sh
```

PartVAE model contract:

```text
input:  motion (B, T, 263)
output: reconstructed motion (B, T, 263)
latent: encode() returns (B, T_latent, num_parts, latent_dim)
eval:   forward() returns (pred_motion, kl_loss, latent_std), so evaluation_vqvae can reuse the existing VQ eval path
```

Loss:

```text
reconstruction + loss_vel * velocity_loss + kl_weight_at(iter) * KL
```

Checkpoint and resume mechanism:

```text
train_state_latest.pth  # net + optimizer + scheduler + RNG + global_iter + train_iter + best metrics + args
net_last.pth            # network-only latest checkpoint
net_best_fid.pth        # saved by evaluation_vqvae
net_best_div.pth        # saved by evaluation_vqvae
net_best_top1.pth       # saved by evaluation_vqvae
net_best_top3.pth       # saved by evaluation_vqvae
net_best_matching.pth   # saved by evaluation_vqvae
```

`--resume-state` resumes in the original run directory and restores optimizer/scheduler/RNG/global counters/best metrics. For architectural safety, resume with the same launch script plus the resume state path:

```bash
srun --jobid=<active_a100_allocation> -N1 -n1 --gres=gpu:1 --cpus-per-task=8 --mem=100G \
  bash scripts/launch_partvae_overlap_20260614.sh \
  --resume-state /iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/output/partvae/2026-06-14-05-32-46_partvae_overlap_128_20260614/train_state_latest.pth
```

Review and smoke:

```text
Codex review: PASS, no launch blockers.
Codex session id: 019ec45e-f992-7153-8415-f3a7bbeb0b24
Local checks passed: py_compile, CLI help, CPU forward/encode/decode smoke, CPU save/load resume-state smoke.
GPU smoke passed on swarma1004 via srun job 974143 with a 1-iter no-eval run.
```

## 3. Active PartVAE training

Launch reason:

- User asked to train new PartVAE on A100.
- Prior comparable VQ run used single A100, not DDP, so this run also uses a single A100.
- Training volume is larger than VQ-VAE: `total_iter=450000` instead of `300000`; LR schedule moved to `300000`.

Run command:

```bash
tmux new-session -d -s partvae_20260614 \
  "cd /iridisfs/scratch/ts1v23/workspace/part-aware-vqvae && \
   srun --jobid=974143 -N1 -n1 --gres=gpu:1 --cpus-per-task=8 --mem=100G --kill-on-bad-exit=1 \
   bash scripts/launch_partvae_overlap_20260614.sh > logs/partvae_overlap_128_20260614_20260614_043241.log 2>&1"
```

Slurm/GPU state at launch:

```text
allocation job: 974143
partition: swarm_a100
node: swarma1004
allocation time left at launch: about 2 days
requested training step: 974143.12
GPU exposed by srun: CUDA_VISIBLE_DEVICES=0
GPU model: NVIDIA A100-SXM4-80GB
observed train PID: 1013993
observed GPU util during warmup: about 87%
observed GPU memory during warmup: about 3.9 GB
```

Live paths:

```text
tmux session:
partvae_20260614

stdout/stderr log:
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/logs/partvae_overlap_128_20260614_20260614_043241.log

training output dir:
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/output/partvae/2026-06-14-05-32-46_partvae_overlap_128_20260614/
```

Active PartVAE config:

```text
dataname=t2m
partition_file=/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/partition_analysis/skeleton_partition.json
latent_dim=128
encoder_emb_width=128
batch_size=256
window_size=64
lr=2e-4
total_iter=450000
warm_up_iter=1000
lr_scheduler=[300000]
gamma=0.05
weight_decay=0.0
down_t=2
stride_t=2
width=512
depth=3
dilation_growth_rate=3
loss_vel=0.5
recons_loss=l1_smooth
kl_weight=0.005
kl_anneal_iter=10000
kl_reduction=sum
eval_iter=5000
save_iter=5000
seed=123
```

Early status:

```text
Dataset loaded: Total number of motions 20942
Warmup iter 200: lr=0.00004, KL=889.80312, KLw=0.000100, LatStd=0.988, Recons=0.69803
Warmup iter 400: lr=0.00008, KL=13562.64397, KLw=0.000200, LatStd=0.846, Recons=0.42909
Warmup iter 600: lr=0.00012, KL=10052.12720, KLw=0.000300, LatStd=0.702, Recons=0.29194
Warmup iter 800: lr=0.00016, KL=8447.97013, KLw=0.000400, LatStd=0.576, Recons=0.23904
Post-warmup eval iter 1000: FID=8.4674, Diversity=7.3376, R@1/2/3=0.2746/0.4475/0.5678, Matching=4.7716
Train iter 1200: KL=4115.77071, KLw=0.000600, LatStd=0.551, Recons=0.24409
Train iter 1400: KL=1826.97684, KLw=0.000700, LatStd=0.572, Recons=0.17430
Train iter 1600: KL=3544.09318, KLw=0.000800, LatStd=0.552, Recons=0.18177
Train iter 1800: KL=8778.09079, KLw=0.000900, LatStd=0.622, Recons=0.26345
Checkpoint status after iter 1000: net_best_fid, net_best_div, net_best_top1, net_best_top3, net_best_matching, net_last, train_state_latest all exist.
```

Rough ETA:

```text
Warmup speed observed around 12 it/s.
Main-loop ETA before eval overhead: about 10.4 hours for 450k iters.
With eval every 5k iters, practical ETA is roughly 12-15 hours.
The current allocation has enough time.
```

## 4. Tomorrow checklist

Quick health check:

```bash
tmux ls | rg partvae_20260614
squeue -j 974143 --steps
ssh swarma1004 'nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits'
tail -200 /iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/logs/partvae_overlap_128_20260614_20260614_043241.log
```

Metric extraction:

```bash
rg -n "Eva\\. Iter|FID Improved|Top1 Improved|Top3 Improved|matching_score Improved|Checkpoint" \
  /iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/output/partvae/2026-06-14-05-32-46_partvae_overlap_128_20260614/run.log
```

Expected artifacts by completion:

```text
train_state_latest.pth
net_last.pth
net_best_fid.pth
net_best_div.pth
net_best_top1.pth
net_best_top3.pth
net_best_matching.pth
run.log
TensorBoard event file
```

## 5. Final PartVAE result and exports

Training status:

```text
finished
configured total_iter: 450000
final saved global iter: 451000
final save reason: script final eval/save boundary
```

Final output directory:

```text
/iridisfs/scratch/ts1v23/workspace/part-aware-vqvae/output/partvae/2026-06-14-05-32-46_partvae_overlap_128_20260614/
```

Final checkpoint inventory:

```text
net_best_fid.pth
net_best_div.pth
net_best_top1.pth
net_best_top3.pth
net_best_matching.pth
net_last.pth
train_state_latest.pth
run.log
events.out.tfevents.1781411566.swarma1004.1013993.0
```

Training-time selector metrics from `run.log`:

| Selector | Iter | FID | Diversity | Top1 | Top2 | Top3 | Matching |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| best_fid | 106000 | 0.0160 | 9.4856 | 0.5100 | 0.6935 | 0.7979 | 2.9188 |
| best_top1 | 156000 | 0.0342 | 9.7961 | 0.5306 | 0.7048 | 0.8005 | 2.9322 |
| best_top3 | 161000 | 0.0374 | 9.5267 | 0.5266 | 0.7207 | 0.8285 | 2.8861 |
| best_matching | 96000 | 0.0328 | 9.5960 | 0.5186 | 0.7221 | 0.8145 | 2.8536 |
| final/last | 451000 | 0.0989 | 9.3390 | 0.5126 | 0.6782 | 0.7846 | 3.0360 |

Recommended selector:

```text
Use net_best_fid.pth for reconstruction-FID comparison by default.
Use train_state_latest.pth only for resume.
```

Public GitHub code repo:

```text
https://github.com/CHDTevior/part-aware-partvae
visibility: public
branch: main
initial export commit: 2f1f6d5e65ca0de6e3fd285c8e43a75ddd56f77d
```

Public Hugging Face weight/config repo:

```text
https://huggingface.co/Tevior/partvae-overlap-128-20260614
visibility: public
verified full-weight upload commit: 471043fb230f2e914f7cf901a12eef9793212324
```

HF repo includes:

```text
checkpoints/net_best_*.pth
checkpoints/net_last.pth
checkpoints/train_state_latest.pth
checkpoints/config.json
checkpoints/skeleton_partition.json
configs/config.json
configs/train_config.json
configs/skeleton_partition.json
configs/source.txt
code/
docs/
logs/
METRICS.md
manifest.sha256
```

Reproducibility note:

- `config.json` and `skeleton_partition.json` are duplicated under both
  `configs/` and `checkpoints/` in the HF repo.
- A local load smoke using the HF staging code + config + `net_best_fid.pth`
  passed with no missing or unexpected model keys.
- The HF repo was verified public through `huggingface_hub.HfApi.model_info`.
