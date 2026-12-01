#!/usr/bin/env bash
#SBATCH --job-name=qwen-mdlm-fixed512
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
#SBATCH --output=/home/roman.makarov/PUMA_finetune/logs/train-fixed512-%j.out
#SBATCH --error=/home/roman.makarov/PUMA_finetune/logs/train-fixed512-%j.err
#SBATCH --no-requeue
set -euo pipefail
MDLM_RUN_DIR=${1:?Run directory required}
MDLM_CONFIG=${2:?Training config required}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export HF_HOME="$PWD/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled
.train_venv/bin/python - "$MDLM_CONFIG" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
assert cfg['training_padding'] == 'max_length' and cfg['max_sequence_length'] == 512
PY
# Reuse the tested pipeline: preflight, training, matched 256-response evaluation,
# and per-run report. These are ordinary processes inside this GPU allocation.
bash scripts/train_mdlm.sbatch "$MDLM_RUN_DIR" "$MDLM_CONFIG"
.train_venv/bin/python - "$MDLM_RUN_DIR" <<'PY'
import json, pathlib, sys
sys.path.insert(0, 'scripts')
from mdlm_support import atomic_json
p = pathlib.Path(sys.argv[1]) / 'status.json'
state = json.loads(p.read_text())
atomic_json(p, dict(state, phase='evaluating_total512', complete=False))
PY
MDLM_WEIGHT_FLAG=--checkpoint
if [[ -f "$MDLM_RUN_DIR/checkpoint-final/adapter_config.json" ]]; then
  MDLM_WEIGHT_FLAG=--adapter
fi
if ! .train_venv/bin/python scripts/evaluate.py \
  "$MDLM_WEIGHT_FLAG" "$MDLM_RUN_DIR/checkpoint-final" \
  --config configs/qwen_coder_gsm8k_total512.json --out-dir "$MDLM_RUN_DIR/gsm8k_total512"; then
  .train_venv/bin/python - "$MDLM_RUN_DIR" <<'PY'
import json, pathlib, sys
sys.path.insert(0, 'scripts')
from mdlm_support import atomic_json
p = pathlib.Path(sys.argv[1]) / 'status.json'
state = json.loads(p.read_text())
atomic_json(p, dict(state, phase='failed_total512_evaluation', complete=False))
PY
  exit 1
fi
.train_venv/bin/python - "$MDLM_RUN_DIR" <<'PY'
import json, pathlib, sys
sys.path.insert(0, 'scripts')
from mdlm_support import atomic_json
run = pathlib.Path(sys.argv[1])
metrics = json.loads((run / 'gsm8k_total512/metrics.json').read_text())
assert metrics['complete'] and metrics['examples'] == 1319
state = json.loads((run / 'status.json').read_text())
atomic_json(run / 'status.json', dict(state, phase='complete', complete=True,
                                    gsm8k_total512_accuracy=metrics['accuracy']))
with open(run / 'RESULTS.md', 'a') as stream:
    stream.write(f"\nAdditional fixed-total-512 evaluation: {metrics['correct']}/1319 "
                 f"({metrics['accuracy']:.2%}). Each prompt and its generated suffix "
                 "occupy 512 positions in total; this is a different decoding protocol "
                 "from the matched 256-response comparison above.\n")
PY
