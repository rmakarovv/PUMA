#!/usr/bin/env bash
# GPU smoke of condition E before the long runs: 8 optimizer updates per schedule at the
# planned microbatch (benchmark mode: no checkpoints or GSM8K, one held-out loss check).
#SBATCH --job-name=qwen-mpe-smoke
#SBATCH --account=cscc-users
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=gpu-debug-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100-sxm4-40gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=gpu-02,gpu-05,gpu-51,gpu-52,gpu-54,gpu-55
#SBATCH --chdir=/home/roman.makarov/PUMA_finetune
#SBATCH --output=/nfs-stor/roman.makarov/PUMA_finetune/logs/mpe-smoke-%j.out
#SBATCH --error=/nfs-stor/roman.makarov/PUMA_finetune/logs/mpe-smoke-%j.err
#SBATCH --no-requeue
set -euo pipefail
RUN_ROOT=${1:?Run root required}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
echo "job=$SLURM_JOB_ID node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
# GPU visibility is inherited from Slurm and never rewritten.
for name in e_s4 e_s8; do
  .train_venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 \
    experiments/mdlm_puma_e/train.py --config "$RUN_ROOT/smoke/$name.json" --out-dir "$RUN_ROOT/smoke/$name"
  echo "SMOKE_PASSED $name"
done
