#!/usr/bin/env bash
#SBATCH --job-name=qwen-mdlm-env
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/train-env-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/train-env-%j.err
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HF_HOME="$PWD/cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1
if [[ ! -x .train_venv/bin/python ]]; then
  /home/roman.makarov/.conda/envs/dgemma-cu129/bin/python -m venv --system-site-packages .train_venv
fi
.train_venv/bin/python -m pip install --disable-pip-version-check -r requirements-train.txt
.train_venv/bin/python -m pip freeze > requirements-train-resolved.txt
PYTHONPATH="$PWD/vendor/mdlm_reference" .train_venv/bin/python -c 'from dllm.core.trainers.mdlm import MDLMTrainer, MDLMConfig; from dllm.utils.data import default_sft_map_fn; from dllm.utils.collators import NoAttentionMaskWrapper; print("Upstream MDLM trainer imports successfully")'
