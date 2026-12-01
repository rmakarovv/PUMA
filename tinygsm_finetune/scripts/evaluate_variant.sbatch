#!/usr/bin/env bash
#SBATCH --job-name=qwen-decode-sweep
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --exclude=gpu-54
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/decoding-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/decoding-%j.err
#SBATCH --no-requeue
set -euo pipefail
QWEN_EVAL_CONFIG=${1:?Pass a configuration file}
QWEN_EVAL_OUTPUT=${2:?Pass a fresh output directory}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
printf 'Inherited CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-unset}"
srun .venv/bin/python scripts/evaluate.py --config "$QWEN_EVAL_CONFIG" --out-dir "$QWEN_EVAL_OUTPUT"
