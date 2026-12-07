#!/bin/sh
# bc3_logns_mb32k: the log_nosign recipe (land ON, tile 1.0, NO terminal sign,
# LOG shape) with ONE change, the batch behind each optimizer step doubled.
#   data per update  2097152 rows   SAME as the baseline
#   batch per step   32768          2x the baseline's 16384
#   optimizer steps  64 per update  half the baseline's 128
# Sizing is pinned with the GLOBAL keys (n_envs_total 16384, minibatch_global
# 32768), so the rank count is a throughput choice only. Four ranks resolve to
# 4096 envs and 8192 minibatch per rank, i.e. exactly the per-rank memory the
# 2-rank baseline already ran at.
# Control is the existing runs/bc3_land_t10_log_nosign (u2000, snapshots /50).
# hopper-2, FOUR h200_3g.71gb MIG slices, venv-bw. Self-resuming.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_3g.71gb:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/bc3_logns_mb32k_%j.out
cd /path/to/work/kaggle-farm
RUN=runs/bc3_logns_mb32k
CKPT=$RUN/checkpoint_latest.pt
mkdir -p $RUN
# first launch starts from the same BC clone as every other arm; a requeue
# finds a real checkpoint here and resumes instead
[ -f "$CKPT" ] || cp runs/bc3_clone_3d.pt "$CKPT"
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29781 WORLD_SIZE=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# hopper-2 ONLY: NCCL dies in init without these
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1
VENV=/path/to/work/envs/venv-bw
for R in 0 1 2 3; do
    RANK=$R LOCAL_RANK=$R $VENV/bin/python -u scripts/train_ppo.py --config configs/bc3_logns_mb32k.yaml --resume $CKPT &
done
wait
