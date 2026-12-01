#!/usr/bin/env bash
#SBATCH --job-name=qwen-lora-2gpu-b32-50k
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100-sxm4-40gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=gpu-05,gpu-54
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/two-gpu-lora-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/two-gpu-lora-%j.err
#SBATCH --no-requeue
set -euo pipefail
LORA_RUN_DIR=${1:?Run directory required}
LORA_CONFIG=${2:?Configuration required}
LORA_VERIFICATION=${3:?Passed verification JSON required}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
# Slurm's CUDA visibility is inherited unchanged by the supervisor and workers.
.train_venv/bin/python experiments/two_gpu_lora/launch.py \
  --out-dir "$LORA_RUN_DIR" --config "$LORA_CONFIG" --verification "$LORA_VERIFICATION"
