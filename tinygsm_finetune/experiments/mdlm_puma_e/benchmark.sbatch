#!/usr/bin/env bash
#SBATCH --job-name=qwen-pair-bench
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100-sxm4-40gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=gpu-05,gpu-54
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/nfs-stor/roman.makarov/PUMA_finetune/logs/pair-bench-%j.out
#SBATCH --error=/nfs-stor/roman.makarov/PUMA_finetune/logs/pair-bench-%j.err
#SBATCH --no-requeue
set -euo pipefail
PAIR_ROOT=${1:?Comparison run root required}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
.train_venv/bin/python experiments/mdlm_puma_pair/benchmark_suite.py "$PAIR_ROOT"
