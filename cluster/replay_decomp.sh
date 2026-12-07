#!/bin/sh
# Replay DSM's and our ladder games (bc/ladder dumps) through the engine and
# compare each team with its opponents. Lists come from file headers only.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH --output=cluster/replay_decomp_%j.out
cd /path/to/work/kaggle-farm
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
VE=/path/to/work/envs/venv-eval
mkdir -p cluster/replay
for team in DSM Majkel1337; do
    for f in bc/ladder/2026-09-1[89]/*.json bc/ladder/2026-09-2[01]/*.json; do
        head -c 3000 "$f" | grep -q "\"TeamNames\": \[[^]]*\"$team\"" && echo "$f"
    done > cluster/replay/eps_$team.txt
    echo "$team: $(wc -l < cluster/replay/eps_$team.txt) episodes"
done
$VE/bin/python scripts/replay_decompose.py --list cluster/replay/eps_DSM.txt --team DSM --out cluster/replay/rows_DSM.json --workers 16
$VE/bin/python scripts/replay_decompose.py --list cluster/replay/eps_Majkel1337.txt --team Majkel1337 --out cluster/replay/rows_ours.json --workers 16
