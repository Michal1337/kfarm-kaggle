#!/bin/sh
# Generic trainer launcher. Nothing here knows how many processes it starts:
# the count comes from the GPU allocation, and the config pins the GLOBAL
# sizing (n_envs_total, minibatch_global), so the recipe is identical under
# any allocation. Resolving those is asserted, not rounded, so a mismatch
# fails at startup instead of silently training something else.
#
# Submit with:
#   sbatch --job-name=<name> --gres=gpu:<type>:<n> cluster/train.sh configs/<cfg>.yaml [scratch]
#
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH --output=cluster/%x_%j.out
cd /path/to/work/kaggle-farm
CFG=${1:?usage: train.sh configs/<cfg>.yaml}
[ -f "$CFG" ] || { echo "no such config: $CFG"; exit 1; }
RUN=runs/$(grep -m1 '^run_name:' "$CFG" | awk '{print $2}')
[ "$RUN" != "runs/" ] || { echo "no run_name in $CFG"; exit 1; }

# how many processes: ask the allocation, in order of reliability
N=${SLURM_GPUS_ON_NODE:-}
[ -n "$N" ] || N=$(printf '%s' "${CUDA_VISIBLE_DEVICES:-}" | awk -F, 'NF{print NF}')
[ -n "$N" ] || N=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')
case "$N" in ''|*[!0-9]*) N=1 ;; esac
[ "$N" -ge 1 ] || N=1

mkdir -p "$RUN"
CKPT=$RUN/checkpoint_latest.pt
# KFARM_CLONE overrides which BC clone seeds a fresh run.
# Second arg "scratch" = random init, no BC prior. Otherwise the first
# launch seeds from the shared BC clone. Either way a requeue finds a real
# checkpoint here and resumes from it instead of starting over.
if [ ! -f "$CKPT" ] && [ "${2:-}" != "scratch" ]; then
    cp "${KFARM_CLONE:-runs/bc3_clone_3d.pt}" "$CKPT"
fi

export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 WORLD_SIZE=$N
export MASTER_PORT=$((29000 + ${SLURM_JOB_ID:-0} % 1000))
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# hopper nodes: NCCL hangs in init without these (hopper-2 since day one;
# hopper the same on 2026-09-14, four ranks spinning at 110% CPU with idle
# GPUs for 18 min). Not applied elsewhere: it disables peer-to-peer, which
# the other nodes handle fine. The DDP payload is 1.8M params, so the cost
# on hopper is negligible.
case "${SLURM_JOB_PARTITION:-}$(hostname)" in
    *hopper*) export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 ;;
esac
VENV=/path/to/work/envs/venv-bw

echo "launcher: config=$CFG run=$RUN processes=$N port=$MASTER_PORT"
# One visible device per rank (the R-th of the allocation). With all eight
# MIG slices visible to every process, torch.compile's device-property cache
# ran short for ranks 4-7 (2026-09-20, InternalTorchDynamoError); per-rank
# isolation is the standard DDP practice and sidesteps it. The trainer maps
# LOCAL_RANK onto the single visible device (rank % device_count).
ALLDEV=${CUDA_VISIBLE_DEVICES:-}
R=0
while [ "$R" -lt "$N" ]; do
    if [ -f "$CKPT" ]; then RES="--resume $CKPT"; else RES=""; fi
    if [ -n "$ALLDEV" ]; then DEV=$(printf '%s' "$ALLDEV" | cut -d, -f$((R + 1))); else DEV=$R; fi
    CUDA_VISIBLE_DEVICES=$DEV RANK=$R LOCAL_RANK=$R $VENV/bin/python -u scripts/train_ppo.py \
        --config "$CFG" $RES &
    R=$((R + 1))
done
wait
