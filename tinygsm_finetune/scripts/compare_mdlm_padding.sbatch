#!/usr/bin/env bash
#SBATCH --job-name=qwen-padding-comparison
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/padding-comparison-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/padding-comparison-%j.err
set -euo pipefail
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
.train_venv/bin/python scripts/compare_mdlm_training.py "$1"
.train_venv/bin/python scripts/compare_mdlm_padding.py "$1"
