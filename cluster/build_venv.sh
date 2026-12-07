#!/bin/sh
# Rebuild the training environment. envs/ vanished on 2026-09-19 11:17 with
# venv-bw (GPU) and venv-eval (CPU) inside it. Built on a compute node so the
# CUDA wheel is picked for the driver actually present; the login node
# refuses torch imports anyway. Packages = every third-party import in
# kfarm/, scripts/ and tests/ (torch, numpy, pyyaml, kaggle-environments,
# pytest, requests, matplotlib) plus pyflakes for the suite's static check.
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH --output=cluster/build_venv_%j.out
set -e
cd /path/to/work
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python3 --version
mkdir -p envs
rm -rf envs/venv-eval
# the system python3 has no ensurepip (no python3-venv package), so the venv
# is made WITHOUT pip and pip is bootstrapped from get-pip.py
[ -x envs/venv-bw/bin/python ] || python3 -m venv --without-pip envs/venv-bw
V=/path/to/work/envs/venv-bw/bin/python
curl -sS -o /tmp/get-pip_$$.py https://bootstrap.pypa.io/get-pip.py
$V -m pip --version 2>/dev/null || $V /tmp/get-pip_$$.py -q
$V -m pip --version
# the CUDA 12.8 wheels cover H100/H200 (sm_90) and every driver >= 570
$V -m pip install -q torch --index-url https://download.pytorch.org/whl/cu128
$V -m pip install -q numpy pyyaml kaggle-environments pytest requests matplotlib pyflakes
echo "=== verify ==="
$V - <<'PY'
import torch, numpy, yaml, kaggle_environments, pytest
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("numpy", numpy.__version__, "yaml", yaml.__version__, "kaggle_environments", kaggle_environments.__version__)
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16); print("bf16 matmul ok", (x @ x).shape)
PY
cd kaggle-farm
$V -c "import kfarm.rl.ppo, kfarm.rl.net, kfarm.rl.torch_env; print('kfarm imports ok')"
# CPU twin for anything that used venv-eval: same packages, torch CPU wheel
python3 -m venv --without-pip /path/to/work/envs/venv-eval
E=/path/to/work/envs/venv-eval/bin/python
$E /tmp/get-pip_$$.py -q
rm -f /tmp/get-pip_$$.py
$E -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
$E -m pip install -q numpy pyyaml kaggle-environments pytest requests matplotlib pyflakes
$E -c "import torch, kfarm.rl.net; print('venv-eval ok, torch', torch.__version__)"
echo "BUILD VENV DONE"
