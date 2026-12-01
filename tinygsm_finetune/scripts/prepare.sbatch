#!/usr/bin/env bash
#SBATCH --job-name=qwen-mdlm-prepare
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/prepare-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/prepare-%j.err
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="$PWD/cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
if [[ ! -x .venv/bin/python ]]; then
  /home/roman.makarov/.conda/envs/dgemma-cu129/bin/python -m venv --system-site-packages .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
.venv/bin/python -m pip freeze > requirements-resolved.txt
srun .venv/bin/python scripts/prepare.py
srun .venv/bin/python -m unittest discover -s tests -v
