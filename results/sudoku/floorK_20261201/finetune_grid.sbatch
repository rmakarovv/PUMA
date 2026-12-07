#!/bin/bash
# Floor ablation for the B/D low-mask fix (finetune_floor.py, copy of floor1_20261022/ with a floorN schedule option).
# Declared before launch. 5th schedule state at nominal 3 / 4 / 7 out of 81 = exactly 2 / 3 / 5 masked cells on this data
# (53-61 empty cells). floor 1 (= sched5) and sched4 arms: reused from ../floor1_20261022/finetune_grid.jsonl (same script, seed, lr).
# ckpts B2000 D2000 B5000 D4000 (bad) + B3000 (good control), 20261019 final EMA; steps 200, 1000; lr 3e-5; seed 0.
# Prediction / decision rule (1000 updates, 4 bad ckpts): a floor "works" if m=1 cell acc >= 99.5% and decode exact within
# 1 pp of the floor-1 arm; it "helps" if exact beats floor 1 by > 1 pp on >= 3 of 4 with m=1 >= 99.5%. Control B3000 must stay
# within 1 pp of its original 93.7 exact. If floor 2 fails at m=1, training next to the failing count does not transfer down.
#SBATCH --job-name=ft_floorK
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --account=cscc-users
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/home/timur.aisin/intro_to_ml/runs/floorK_20261201/ft_grid_%j.out
D=/home/timur.aisin/intro_to_ml/runs/floorK_20261201
R=/home/timur.aisin/intro_to_ml/runs
REPO=/home/timur.aisin/intro_to_ml/PUMA-team-BD
PY=/home/timur.aisin/miniconda3/envs/puma/bin/python
echo "job=$SLURM_JOB_ID node=$(hostname) start=$(date -Is) git_head=$(git -C $REPO rev-parse HEAD)"
for steps in 1000 200; do for tag in B2000 D2000 B5000 D4000 B3000; do for s in floor3 floor4 floor7; do
  echo "$tag $s $steps"
done; done; done | xargs -P 8 -L 1 bash -c 'c=${0:0:1}; seed=${0:1}; NT=8 '$PY' -I '$D'/finetune_floor.py '$REPO' '$R'/sudoku_${c}_20261019/seed${seed}/ema_step=53570.pt $c $1 $2 3e-5 0 '$D'/finetune_grid.jsonl ${0}_$1_$2 > '$D'/ft_${0}_$1_$2.log 2>&1'
echo "end=$(date -Is)"
