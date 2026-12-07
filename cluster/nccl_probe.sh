#!/bin/sh
# Does NCCL init complete on this node with the launcher's per-rank device
# layout? Arg: isolate|shared. Prints "ALLREDUCE OK" or times out.
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 00:06:00
#SBATCH --output=cluster/nccl_probe_%j.out
cd /path/to/work/kaggle-farm
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29000 + SLURM_JOB_ID % 1000)) WORLD_SIZE=4
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 NCCL_DEBUG=WARN
V=/path/to/work/envs/venv-bw/bin/python
echo "mode=$1 CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
for R in 0 1 2 3; do
    if [ "$1" = "isolate" ]; then DEV=$(printf '%s' "$CUDA_VISIBLE_DEVICES" | cut -d, -f$((R + 1))); else DEV=$CUDA_VISIBLE_DEVICES; fi
    CUDA_VISIBLE_DEVICES=$DEV RANK=$R LOCAL_RANK=$R timeout 240 $V - <<'PY' &
import os, time, torch, torch.distributed as dist
r = int(os.environ["RANK"]); n = torch.cuda.device_count()
dev = torch.device("cuda:%d" % (r % n)); torch.cuda.set_device(dev)
t0 = time.time()
dist.init_process_group("nccl", rank=r, world_size=4, timeout=__import__("datetime").timedelta(seconds=200))
x = torch.ones(1, device=dev) * r
dist.all_reduce(x)
print("rank %d sees %d device(s), all_reduce -> %g after %.1fs" % (r, n, x.item(), time.time() - t0), flush=True)
big = torch.ones(32_000_000, device=dev)                       # 128 MB, a 33M-param broadcast
t1 = time.time(); dist.all_reduce(big); torch.cuda.synchronize()
print("rank %d 128MB all_reduce %.1fs" % (r, time.time() - t1), flush=True)
m = torch.nn.Sequential(*[torch.nn.Linear(2048, 2048) for _ in range(8)]).to(dev)   # ~33M params
t2 = time.time()
ddp = torch.nn.parallel.DistributedDataParallel(m, device_ids=[dev.index])
loss = ddp(torch.randn(64, 2048, device=dev)).sum(); loss.backward(); torch.cuda.synchronize()
print("rank %d DDP wrap+fwd+bwd of 33M params %.1fs %s" % (r, time.time() - t2, "DDP OK" if r == 0 else ""), flush=True)
dist.destroy_process_group()
PY
done
wait
echo "PROBE DONE"
