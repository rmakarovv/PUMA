#!/usr/bin/env bash
#SBATCH --job-name=qwen-full-batch-bench
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --exclude=gpu-05,gpu-54
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/batch-bench-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/batch-bench-%j.err
#SBATCH --no-requeue
set -euo pipefail
MDLM_PLAN_DIR=${1:?Planning output directory required}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
printf 'Inherited CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-unset}"
.train_venv/bin/python scripts/benchmark_mdlm_batch.py --out-dir "$MDLM_PLAN_DIR/benchmark" \
  --config "$MDLM_PLAN_DIR/benchmark_config.json"
.train_venv/bin/python scripts/plan_mdlm_budget.py --out-dir "$MDLM_PLAN_DIR" \
  --benchmark "$MDLM_PLAN_DIR/benchmark/summary.json"
