#!/usr/bin/env bash
#SBATCH --job-name=qwen-mdlm-tinygsm
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100-sxm4-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --exclude=gpu-05,gpu-54
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/train-mdlm-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/train-mdlm-%j.err
#SBATCH --no-requeue
set -euo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
MDLM_RUN_DIR=${1:-"$PWD/runs/tinygsm_mdlm_pilot_${SLURM_JOB_ID}"}
MDLM_CONFIG=${2:-"$PWD/configs/tinygsm_mdlm_pilot.json"}
printf 'Inherited CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-unset}"
printf 'Pilot output: %s\n' "$MDLM_RUN_DIR"
.train_venv/bin/python - <<'PY'
import os, platform, torch
print('GPU_PREFLIGHT', platform.node(), 'CUDA_VISIBLE_DEVICES=' + str(os.environ.get('CUDA_VISIBLE_DEVICES')), flush=True)
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError('Allocated CUDA GPU cannot initialize; no model or data loaded')
print('GPU_PREFLIGHT', torch.cuda.get_device_name(0), torch.ones(1, device='cuda:0').item(), flush=True)
PY
# This is one process in an existing GPU allocation. Direct launch avoids the
# stalled nested srun step seen on gpu-05. Slurm's GPU visibility stays intact.
.train_venv/bin/python -m unittest discover -s tests -v
.train_venv/bin/python scripts/train_mdlm.py --config "$MDLM_CONFIG" --out-dir "$MDLM_RUN_DIR"
# Fresh process reloads saved weights and uses the frozen baseline protocol.
if [[ -f "$MDLM_RUN_DIR/checkpoint-final/adapter_config.json" ]]; then
  .train_venv/bin/python scripts/evaluate.py --adapter "$MDLM_RUN_DIR/checkpoint-final" \
    --out-dir "$MDLM_RUN_DIR/gsm8k_final"
else
  .train_venv/bin/python scripts/evaluate.py --checkpoint "$MDLM_RUN_DIR/checkpoint-final" \
    --out-dir "$MDLM_RUN_DIR/gsm8k_final"
fi
.train_venv/bin/python scripts/report_mdlm.py "$MDLM_RUN_DIR"
