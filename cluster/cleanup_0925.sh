#!/bin/sh
# 2026-09-25 cleanup, on the user's word ("delete all of it"): old BC shard
# sets, 3-quad-era raw dumps, finished/cancelled experiment runs, and thinning
# bc10m_ch8 to every 500th checkpoint + the last two + last_best/latest + u8200
# (submitted).
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH -t 04:00:00
#SBATCH --output=cluster/cleanup_0925_%j.out
B=/path/to/work
cd $B || exit 1
echo "before: $(du -s --block-size=1G kaggle-farm kaggle-farm-intents | tr '\n' ' ')"; date
MAIN="kaggle-farm/bc/shards5 kaggle-farm/bc/shards6 kaggle-farm/bc/shards7
kaggle-farm/bc/ladder/2026-09-18 kaggle-farm/bc/ladder/2026-09-19 kaggle-farm/bc/ladder/2026-09-20 kaggle-farm/bc/ladder/2026-09-21
kaggle-farm/runs/phimax_scratch_endow kaggle-farm/runs/phimax_scratch_vl0 kaggle-farm/runs/phimax_scratch_ent1e2
kaggle-farm/runs/phimax_scratch_floor25 kaggle-farm/runs/phimax_scratch_floor kaggle-farm/runs/bc7_goods
kaggle-farm/runs/bc4q_pm1 kaggle-farm/runs/bc3_prodphi"
I=kaggle-farm-intents/runs
INTENTS="scratch_pm1_deadline_playon_ent1e4 scratch_pm1_deadline_cut_ent1e4 scratch_pm1_block_cut_feedcommit_ent1e4
cap_pilot550_ptrsoft03_phimax1_forfeit5_block_ent1e4 cap_ptrreinit350_q4commit_phimax1_forfeit5_block_ent1e4
phimax_scratch_commit_nf scratch_pm1_deadline_ent1e3 scratch_pm1_deadline_ent1e4 scratch_pm1_window_ent1e3
scratch_pm1_block_cut_nocommit_ent1e4 scratch_pm1_block_cut_seedfloor_nocommit_ent1e4
scratch_phimax1_pm1_block_cut_seedfloor_ent1e4 scratch_phimax025_pm1_block_cut_ent1e4 phimax_scratch_commit25
phimax_scratch_commit_vl phimax_scratch_commit_sched scratch_pm1_window_ent1e4 scratch_pm1_quadwin_window_ent1e4
cap_pilot550_q4commit_phimax1_forfeit5_block_ent1e4 phimax_scratch_commit_sched_vl phimax_scratch_commit_pm1
phimax_scratch_commit_sched_ref phimax_scratch_commit_pm1_afford scratch_pm1_block_cut_seedfloor_ent1e4
bc7clone_phimax1_forfeit5_block_ent1e4 phimax_scratch_commit_pm1_land scratch_pm1_block_cut_ent1e4
scratch_pm1_block_cut_floor_ent1e4 phimax_scratch_commit phimax_scratch_commit_pm1_nf
phimax_scratch_commit_pm1_ent1e2 phimax_scratch_commit_pm1_ent1e3 cap_pilot550_ptrreinit_phimax1_forfeit5_block_ent1e4
cap_landreinit_dsmstates_phimax1_forfeit5_block_ent1e4 scratch_phimax025_pm1_block_cut_seedfloor_ent1e4
scratch_phimax1_forfeit5_block_seedfloor_ent1e4 cap_landreinit_phimax1_forfeit5_block_ent1e4
scratch_phimax1_forfeit5_block_seedanimalfloor_ent1e4"
for p in $MAIN; do [ -e "$p" ] && { echo "rm $p"; rm -rf "$p"; } || echo "missing $p"; done
for r in $INTENTS; do p=$I/$r; [ -e "$p" ] && { echo "rm $p"; rm -rf "$p"; } || echo "missing $p"; done
# thin bc10m_ch8: keep every 500th, the last two numbered, 8200 (submitted), last_best, latest
D=kaggle-farm/runs/bc10m_ch8
# space-separated: the " $last2 " match below needs spaces around each name
# (a newline-separated list matched nothing and deleted the last two, 2026-09-25)
last2=$(ls $D | grep -E '^checkpoint_0[0-9]+\.pt$' | sort | tail -2 | tr '\n' ' ')
n=0
for f in $(ls $D | grep -E '^checkpoint_0[0-9]+\.pt$'); do
    u=$(echo $f | sed 's/checkpoint_0*\([0-9]*\)\.pt/\1/'); u=${u:-0}
    case " $last2 " in *" $f "*) continue ;; esac
    [ $((u % 500)) -eq 0 ] && continue
    [ "$u" -eq 8200 ] && continue
    rm -f "$D/$f"; n=$((n + 1))
done
echo "bc10m_ch8: removed $n numbered checkpoints; kept: $(ls $D | grep -E '^checkpoint_' | tr '\n' ' ')"
echo "after: $(du -s --block-size=1G kaggle-farm kaggle-farm-intents | tr '\n' ' ')"; date
echo "CLEANUP DONE"
