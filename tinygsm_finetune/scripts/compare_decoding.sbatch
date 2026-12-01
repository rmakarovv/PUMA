#!/usr/bin/env bash
#SBATCH --job-name=qwen-decode-results
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/decoding-results-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/decoding-results-%j.err
#SBATCH --no-requeue
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
srun .venv/bin/python scripts/compare_decoding.py "${1:?Pass the decoding comparison directory}"
