#!/usr/bin/env bash
#SBATCH --job-name=qwen-mdlm-puma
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
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/mdlm-puma-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/mdlm-puma-%j.err
#SBATCH --no-requeue
set -euo pipefail
DDP_RUN_DIR=${1:?Run directory required}
DDP_CONFIG=${2:?Configuration file required}
DDP_VERIFICATION=${3:?Passed verification JSON required}
DDP_PLAN=${4:?Passed benchmark plan required}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
.train_venv/bin/python - "$DDP_VERIFICATION" "$DDP_PLAN" "$DDP_CONFIG" <<'PY'
import json, sys
verification, plan, config = [json.load(open(p)) for p in sys.argv[1:]]
assert verification['passed'] and verification['both_algorithms_resume_bitwise_identically']
assert plan['passed']
assert config['train_batch_size_per_gpu'] == plan['selected_microbatch']
assert config['effective_batch_size'] == plan['effective_batch'] == 256
assert config['max_steps'] == plan['max_steps']
assert config['train_examples'] == plan['train_examples'] == 800000
assert config['algorithm'] in ('mdlm', 'puma')
PY
# Use the two GPUs assigned by Slurm, one process per LOCAL_RANK. torchrun
# inherits the allocation environment; GPU visibility is never rewritten.
if .train_venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 \
    experiments/mdlm_puma_pair/train.py --config "$DDP_CONFIG" --out-dir "$DDP_RUN_DIR"; then
  exit 0
else
  DDP_EXIT_CODE=$?
  .train_venv/bin/python - "$DDP_RUN_DIR" "$DDP_EXIT_CODE" <<'PY'
import json, os, pathlib, sys
out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
state_path = out / 'status.json'
previous = json.loads(state_path.read_text()) if state_path.exists() else {}
state = dict(previous, phase='failed', complete=False,
             failed_phase=previous.get('phase'), launcher_exit_code=int(sys.argv[2]),
             slurm_job_id=os.environ.get('SLURM_JOB_ID'))
temporary = state_path.with_suffix('.json.tmp')
temporary.write_text(json.dumps(state, indent=2) + '\n')
temporary.replace(state_path)
PY
  exit "$DDP_EXIT_CODE"
fi
