#!/usr/bin/env bash
#SBATCH --job-name=qwen-mpe-verify
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/nfs-stor/roman.makarov/PUMA_finetune/logs/mpe-verify-%j.out
#SBATCH --error=/nfs-stor/roman.makarov/PUMA_finetune/logs/mpe-verify-%j.err
set -euo pipefail
DDP_VERIFY_DIR=${1:?Verification directory required}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
.train_venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 \
  experiments/mdlm_puma_e/verify.py --out-dir "$DDP_VERIFY_DIR"
