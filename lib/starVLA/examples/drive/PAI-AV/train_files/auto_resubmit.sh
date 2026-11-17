#!/bin/bash
# Login-node loop that continues training runs stopped by trainer.time_limit_hours: every INTERVAL s, for each run in
# STATE (lines "RUN_ID JOBID CONFIG"), once its job has left the queue
#   - final checkpoint checkpoints/step_<MAX_STEPS> present -> done, dropped from STATE
#   - the job's log ends its last segment with "time limit reached" -> resubmitted (resumes from <run>/resume) when the
#     user has fewer than MAX_QUEUED jobs in the queue (capacity: 5 queued incl. running, 2 running)
#   - anything else (Traceback, walltime kill, ...) -> not resubmitted, reported in LOG and dropped from STATE
#
#   nohup setsid examples/drive/PAI-AV/train_files/auto_resubmit.sh > /dev/null 2>&1 &     (from lib/starVLA)
#   RELEASE (release.tsv, lines "JOBID RUN_ID"): held jobs released (qrls) once RUN_ID has its final checkpoint
#   PENDING (pending.tsv, lines "RUN_ID CONFIG"): new runs submitted in order whenever the queue has room
#   stop: kill $(cat $STATE_DIR/pid)
set -o pipefail
REPO_DIR=${REPO_DIR:-/lus/flare/projects/RobustViT/hiratsuka/VLA4AD_Research}
STARVLA_DIR=${REPO_DIR}/lib/starVLA
RUN_ROOT=${RUN_ROOT:-${REPO_DIR}/outputs/qwendrive_pi}
STATE_DIR=${STATE_DIR:-${RUN_ROOT}/auto_resubmit}
STATE=${STATE_DIR}/jobs.tsv
LOG=${STATE_DIR}/auto_resubmit.log
RELEASE=${STATE_DIR}/release.tsv
PENDING=${STATE_DIR}/pending.tsv
QUEUE=${QUEUE:-capacity}
WALLTIME=${WALLTIME:-96:00:00}
TIME_LIMIT_HOURS=${TIME_LIMIT_HOURS:-95.3}
MAX_STEPS=${MAX_STEPS:-38400}
MAX_QUEUED=${MAX_QUEUED:-5}
INTERVAL=${INTERVAL:-300}
PBS_SCRIPT=examples/drive/PAI-AV/train_files/train_qwendrive_pi_aurora.pbs
mkdir -p "${STATE_DIR}"
echo $$ > "${STATE_DIR}/pid"
log() { echo "[$(date '+%F %T')] $*" >> "${LOG}"; }
log "started (pid $$), state ${STATE}"
cd "${STARVLA_DIR}"

while true; do
  [ -f "${STATE}" ] || { sleep "${INTERVAL}"; continue; }
  listing=$(qstat -u "${USER}" 2>/dev/null < /dev/null) || { sleep "${INTERVAL}"; continue; }  # PBS unreachable: try later
  active=$(echo "${listing}" | awk -v q="${QUEUE}" 'NR>5 && $3==q {print $1}')
  n_queued=$(echo "${active}" | grep -c . || true)
  next=""
  while read -r run job config; do
    [ -z "${run}" ] && continue
    short=${job%%.*}
    if echo "${active}" | grep -q "^${short}\."; then next+="${run} ${job} ${config}"$'\n'; continue; fi
    # only a job PBS reports as finished (state F) counts as ended
    state=$(qstat -x -f "${job}" 2>/dev/null < /dev/null | awk '/job_state/{print $3}')
    if [ "${state}" != "F" ]; then next+="${run} ${job} ${config}"$'\n'; continue; fi
    final=$(printf "%s/%s/checkpoints/step_%07d" "${RUN_ROOT}" "${run}" "${MAX_STEPS}")
    if [ -d "${final}" ]; then log "${run}: finished (${final})"; continue; fi
    logf=${REPO_DIR}/logs/${run}.log
    last=$(awk '/QwenDrivePI train NPROC/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "${logf}" 2>/dev/null)
    if ! echo "${last}" | grep -q "time limit reached"; then
      log "${run}: job ${job} ended without the time-limit stop and without the final checkpoint; NOT resubmitted"
      log "  last lines: $(echo "${last}" | grep -v '^\s*$' | tail -3 | tr '\n' '|')"
      continue
    fi
    if [ "${n_queued}" -ge "${MAX_QUEUED}" ]; then next+="${run} ${job} ${config}"$'\n'; continue; fi
    new=$(qsub -q "${QUEUE}" -l walltime="${WALLTIME}" \
      -v CONFIG="${config}",RUN_ID="${run}",TIME_LIMIT_HOURS="${TIME_LIMIT_HOURS}" "${PBS_SCRIPT}" 2>&1 < /dev/null)
    if [[ "${new}" == *aurora-pbs* ]]; then
      log "${run}: stopped at the time limit; continuation ${new} (walltime ${WALLTIME})"
      n_queued=$((n_queued + 1))
      next+="${run} ${new} ${config}"$'\n'
    else
      log "${run}: qsub failed (${new}); retry next round"
      next+="${run} ${job} ${config}"$'\n'
    fi
  done < "${STATE}"
  # PENDING (lines "RUN_ID CONFIG"): new runs, submitted in order while the queue has room, then watched as above
  if [ -f "${PENDING}" ]; then
    left=""
    while read -r run config; do
      [ -z "${run}" ] && continue
      if [ "${n_queued}" -lt "${MAX_QUEUED}" ]; then
        new=$(qsub -q "${QUEUE}" -l walltime="${WALLTIME}" \
          -v CONFIG="${config}",RUN_ID="${run}",TIME_LIMIT_HOURS="${TIME_LIMIT_HOURS}" "${PBS_SCRIPT}" 2>&1 < /dev/null)
        if [[ "${new}" == *aurora-pbs* ]]; then
          log "${run}: submitted ${new} (walltime ${WALLTIME})"
          n_queued=$((n_queued + 1))
          next+="${run} ${new} ${config}"$'\n'
          continue
        fi
        log "${run}: qsub failed (${new}); retry next round"
      fi
      left+="${run} ${config}"$'\n'
    done < "${PENDING}"
    printf "%s" "${left}" > "${PENDING}.tmp" && mv "${PENDING}.tmp" "${PENDING}"
  fi
  printf "%s" "${next}" > "${STATE}.tmp" && mv "${STATE}.tmp" "${STATE}"
  # RELEASE (lines "JOBID RUN_ID"): held job JOBID is released (qrls) once run RUN_ID has its final checkpoint
  if [ -f "${RELEASE}" ]; then
    keep=""
    while read -r job run; do
      [ -z "${job}" ] && continue
      if [ -d "$(printf "%s/%s/checkpoints/step_%07d" "${RUN_ROOT}" "${run}" "${MAX_STEPS}")" ]; then
        if qrls "${job}" < /dev/null >> "${LOG}" 2>&1; then log "released ${job} (${run} finished)"; continue; fi
        log "qrls ${job} failed; retry next round"
      fi
      keep+="${job} ${run}"$'\n'
    done < "${RELEASE}"
    printf "%s" "${keep}" > "${RELEASE}.tmp" && mv "${RELEASE}.tmp" "${RELEASE}"
  fi
  sleep "${INTERVAL}"
done
