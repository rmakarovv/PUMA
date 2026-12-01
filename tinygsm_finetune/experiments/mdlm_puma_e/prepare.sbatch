#!/usr/bin/env bash
#SBATCH --job-name=qwen-pair-data
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/nfs-stor/roman.makarov/PUMA_finetune/logs/pair-data-%j.out
#SBATCH --error=/nfs-stor/roman.makarov/PUMA_finetune/logs/pair-data-%j.err
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 HF_HOME="$PWD/cache/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
.train_venv/bin/python experiments/mdlm_puma_pair/prepare.py --config experiments/mdlm_puma_pair/prepare_config.json
