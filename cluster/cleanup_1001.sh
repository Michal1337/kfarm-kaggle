#!/bin/sh
# 2026-10-01 cleanup, on the user's word after the final submission: BC data,
# scratch runs + checkpoint-less old run folders, the cancelled forks' numbered
# checkpoints, and thinning the two big runs to every 1000th checkpoint.
# Kept everywhere: every checkpoint ever submitted to Kaggle, each run's
# checkpoint_last_best.pt / checkpoint_latest.pt, metrics.jsonl, config.yaml,
# and all cluster/*.out logs.
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH -t 02:00:00
#SBATCH --output=/path/to/work/kaggle-farm/cluster/cleanup_1001_%j.out
B=/path/to/work
cd $B || exit 1
echo "before: $(du -s --block-size=1G kaggle-farm kaggle-farm-intents | tr '\n' ' ')"; date

# thin DIR "U1 U2 ...": remove numbered checkpoints except every 1000th, the
# listed updates and the last two numbered ones. Non-numbered files stay.
thin() {
    D=$1; KEEP=" $2 "
    [ -d "$D" ] || { echo "missing $D"; return; }
    # space-separated: a newline list matched nothing in the case below (09-25 bug)
    last2=$(ls "$D" | grep -E '^checkpoint_0[0-9]+\.pt$' | sort | tail -2 | tr '\n' ' ')
    n=0
    for f in $(ls "$D" | grep -E '^checkpoint_0[0-9]+\.pt$'); do
        u=$(echo $f | sed 's/checkpoint_0*\([0-9]*\)\.pt/\1/'); u=${u:-0}
        case " $last2 " in *" $f "*) continue ;; esac
        case "$KEEP" in *" $u "*) continue ;; esac
        [ $((u % 1000)) -eq 0 ] && continue
        rm -f "$D/$f"; n=$((n + 1))
    done
    echo "$D: removed $n; numbered kept: $(ls "$D" | grep -E '^checkpoint_0[0-9]+\.pt$' | sed 's/checkpoint_0*//; s/\.pt//' | tr '\n' ' ')"
}

# only DIR "U1 U2 ...": remove every numbered checkpoint except the listed ones
only() {
    D=$1; KEEP=" $2 "
    [ -d "$D" ] || { echo "missing $D"; return; }
    n=0
    for f in $(ls "$D" | grep -E '^checkpoint_0[0-9]+\.pt$'); do
        u=$(echo $f | sed 's/checkpoint_0*\([0-9]*\)\.pt/\1/'); u=${u:-0}
        case "$KEEP" in *" $u "*) continue ;; esac
        rm -f "$D/$f"; n=$((n + 1))
    done
    echo "$D: removed $n; left: $(ls "$D" | tr '\n' ' ')"
}

I=kaggle-farm-intents/runs
M=kaggle-farm/runs

echo "== 1. thin the two big runs"
# conversion: submitted 1200 4000 8000 14200 16200 16700; fork starts 12300 14800 15700
thin $I/m10conv1000_phimax1_forfeit5_block_ent1e4 "1200 4000 8000 14200 16200 16700 12300 14800 15700"
# 10M phimax: submitted 15200 17500 19100; 19500 = the league fork's opponent
thin $M/bc10m_ch8_phimax "15200 17500 19100 19500"

echo "== 2. cancelled forks (numbered checkpoints; last_best/latest/metrics stay)"
only $I/m10conv12300_pm1_block_cut_ent0 ""
only $I/m10conv14800_phimax1_forfeit5_block_commit_ent0 ""
only $I/m10conv15700_phimax1_forfeit5_block_vsphimax50_ent0 "16200"

echo "== 3. scratch runs (5600 = submitted 09-25) and checkpoint-less old run folders"
only $I/scratch850_phimax1_forfeit5_block_nofloor_ent1e4 "5600"
only $I/scratch950_dsmstates25_phimax1_forfeit5_block_ent1e4 ""
for d in $M/*/; do
    if [ -z "$(find "$d" -name '*.pt' | head -1)" ]; then
        echo "rm $d (no .pt files)"; rm -rf "$d"
    fi
done

echo "== 4. BC data"
[ -d kaggle-farm/bc ] && { echo "rm kaggle-farm/bc"; rm -rf kaggle-farm/bc; } || echo "missing kaggle-farm/bc"

echo "after: $(du -s --block-size=1G kaggle-farm kaggle-farm-intents | tr '\n' ' ')"; date
echo "CLEANUP DONE"
