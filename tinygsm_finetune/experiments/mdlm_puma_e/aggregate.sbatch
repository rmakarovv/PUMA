#!/usr/bin/env bash
#SBATCH --job-name=qwen-pair-plot
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/nfs-stor/roman.makarov/PUMA_finetune/logs/pair-plot-%j.out
#SBATCH --error=/nfs-stor/roman.makarov/PUMA_finetune/logs/pair-plot-%j.err
set -euo pipefail
PAIR_RUN_ROOT=${1:?Comparison directory required}
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
.train_venv/bin/python experiments/mdlm_puma_pair/report.py "$PAIR_RUN_ROOT"
