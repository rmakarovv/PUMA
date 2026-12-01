#!/bin/bash
# One pass of an append-only submitter for the arms in <run root>/queue/jobs.txt (one arm name per line,
# e.g. e_s4). It submits nothing until <run root>/queue/GO exists (created after the GPU smoke passes),
# keeps at most MAX_MINE of these jobs queued, and never takes the last free submission slots of the
# production QoS, so the user's own jobs can always be submitted. It never cancels or modifies a job,
# and it does not retry: a failed arm is logged for inspection (train.py refuses to reuse a run folder).
# Resume requests: an arm listed in <run root>/queue/resume.txt (one per line, added by hand after the
# run's crash was diagnosed and its folder prepared) is submitted with train.sbatch's resume argument
# before any new arm, under the same limits, and its line then moves to queue/resume_submitted.tsv.
# Create <run root>/queue/STOP to stop submitting. scrontab runs a pass every 10 minutes (scrontab.txt).
# One pass by hand: cd /home/roman.makarov/PUMA_finetune && bash experiments/mdlm_puma_e/queue_watcher.sh runs/<root>
set -u
cd /home/roman.makarov/PUMA_finetune
ROOT=${1:?run root required}
Q=$ROOT/queue
MAX_MINE=${MAX_MINE:-2}
QOS_SUBMIT_CAP=${QOS_SUBMIT_CAP:-4}
LEAVE_FREE=${LEAVE_FREE:-2}
NAME=qwen-mpe
USER=${USER:-$(id -un)}        # scrontab jobs do not get the login environment
log() { echo "[$(date -Is)] $*" >> $Q/watcher.log; }

[ -f $Q/STOP ] && exit 0
[ -f $Q/GO ] || exit 0
if ! mkdir $Q/lock 2>/dev/null; then
    [ -n "$(find $Q/lock -maxdepth 0 -mmin +30)" ] || exit 0
    log "removing stale lock: $(cat $Q/lock/owner 2>/dev/null)"
fi
touch $Q/lock $Q/submitted.tsv; trap 'rm -rf $Q/lock' EXIT
echo "$(date -Is) $(hostname) pid $$${SLURM_JOB_ID:+ job $SLURM_JOB_ID}" | tee $Q/lock/owner > $Q/last_pass
# inside the scrontab job, keep its Slurm variables out of the training jobs' environment
[ -n "${SLURM_JOB_ID:-}" ] && unset $(compgen -e | grep -E '^(SLURM|SBATCH)_')

queued=$(squeue -h -u "$USER" -o "%i %j" 2>/dev/null) || { log "squeue failed, retrying next pass"; exit 0; }
mine=$(echo "$queued" | grep -c " $NAME\$" || true)
all_prod=$(squeue -h -u "$USER" -q cscc-gpu-qos -o "%i" 2>/dev/null | grep -c . || true)

# finished jobs: record their final status
while IFS=$'\t' read -r jid arm status; do
    [ "$status" = "submitted" ] || continue
    echo "$queued" | grep -q "^$jid " && continue
    phase=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('phase'), d.get('step'))" \
            "$ROOT/$arm/status.json" 2>/dev/null || echo "no status.json")
    new=finished; [[ $phase == complete* ]] || new=failed
    sed -i "s/^$jid\t$arm\tsubmitted$/$jid\t$arm\t$new/" $Q/submitted.tsv
    log "job $jid ($arm) left the queue: $new, status: $phase"
done < <(cat $Q/submitted.tsv)

next=""; resume=""
if [ -s $Q/resume.txt ] && next=$(grep -m1 . $Q/resume.txt); then
    resume=resume
else
    next=""
    while IFS= read -r arm; do
        [ -n "$arm" ] || continue
        cut -f2 $Q/submitted.tsv | grep -qx "$arm" || { next=$arm; break; }
    done < $Q/jobs.txt
fi
if [ -z "$next" ]; then
    [ "$mine" -eq 0 ] && [ ! -f $Q/FINISHED ] && { log "all arms submitted and finished"; touch $Q/FINISHED; }
    exit 0
fi
if [ "$mine" -lt "$MAX_MINE" ] && [ "$all_prod" -le $((QOS_SUBMIT_CAP - LEAVE_FREE - 1)) ]; then
    jid=$(${SBATCH:-sbatch} --parsable experiments/mdlm_puma_e/train.sbatch "$ROOT/$next" "$ROOT/${next}_config.json" \
          "$ROOT/verification/passed.json" "$ROOT/benchmark_plan_reused.json" $resume 2>&1)
    if [[ $jid =~ ^[0-9]+$ ]]; then
        printf '%s\t%s\t%s\n' "$jid" "$next" submitted >> $Q/submitted.tsv
        if [ -n "$resume" ]; then
            printf '%s\t%s\n' "$jid" "$next" >> $Q/resume_submitted.tsv
            grep -vx "$next" $Q/resume.txt > $Q/resume.txt.tmp; mv $Q/resume.txt.tmp $Q/resume.txt
        fi
        log "submitted $jid: $next${resume:+ (resume)}"
    else
        log "sbatch failed for $next${resume:+ (resume)}: $jid"
    fi
fi
exit 0
