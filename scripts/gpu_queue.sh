#!/usr/bin/env bash
# Serial GPU queue that runs ON the GPU host, so the plan goes on overnight with the laptop off.
# Run inside ~/nhabe-nowcast:
#
#   bash scripts/gpu_queue.sh start     # detached (setsid nohup); log runs/queue/queue.log
#   bash scripts/gpu_queue.sh status
#   touch runs/queue/STOP               # finish the current job, start nothing new
#
# runs/queue/jobs.txt holds one job per line, "<run-name> <shell command>" ('#' comments, $PY is set). It is
# re-read before every job, so lines can be added, removed or reordered while the queue runs. Each job goes
# through scripts/run_bg.sh (GPU-busy and weights checks, runs/<run-name>/stdout.log); a job whose name is in
# runs/queue/done.txt is skipped. While the GPU is busy (the current B0 run, or someone else) the queue retries
# every 5 minutes (also while RAM is low, see run_bg.sh); a failed job is recorded and the queue goes on; a weights-sha refusal stops the queue.
# A line whose name ends in "+" starts right after the job above it and shares the GPU with it
# (NHABE_ALLOW_SHARED=1 in run_bg.sh: only with free VRAM to spare); use it only for pairs the user approved.
set -euo pipefail
cd "$(dirname "$0")/.."

Q=${NHABE_QUEUE_DIR:-runs/queue}
RUN_BG=${NHABE_RUN_BG:-scripts/run_bg.sh}
POLL=${NHABE_QUEUE_POLL:-60}
RETRY=${NHABE_QUEUE_RETRY:-300}
SETTLE=${NHABE_QUEUE_SETTLE:-120}
export PY=${PY:-$HOME/nowcastnet-rewritten/.venv/bin/python}

log() { echo "$(date -u +%FT%TZ) $*" >> "$Q/queue.log"; }

next_job() {  # first job line whose name is not in done.txt, plus the "+" lines right after it
  local name cmd found=0
  while read -r name cmd; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    if (( found )); then
      [[ "$name" == *+ ]] || break
      printf '%s\t%s\n' "$name" "$cmd"
      continue
    fi
    grep -qx -- "${name%+}" <(cut -f1 "$Q/done.txt" 2>/dev/null) && continue
    printf '%s\t%s\n' "$name" "$cmd"
    found=1
  done < "$Q/jobs.txt"
  (( found ))
}

start_job() {  # $1 name, $2 command, $3 = 1 to share the GPU with the job just started; echoes the pid
  local out
  if ! out=$(NHABE_ALLOW_SHARED=$3 bash "$RUN_BG" "$1" -- bash -c "$2" 2>&1 < /dev/null); then
    echo "$out" >&2
    return 1
  fi
  cat "runs/$1/pid"
}

run_queue() {
  log "queue started (pid $$)"
  local group name cmd pid rc first
  while true; do
    if [[ -e "$Q/STOP" ]]; then log "STOP file found, queue ends"; break; fi
    group=$(next_job) || { log "no jobs left, queue ends"; break; }
    # a group is one job plus the "+" jobs that run alongside it (approved GPU sharing only)
    declare -A pids=()
    first=1
    while IFS=$'\t' read -r name cmd; do
      name=${name%+}
      if ! pid=$(start_job "$name" "$cmd" $(( first ? 0 : 1 )) 2> "$Q/last_refusal"); then
        if (( first )) && grep -q "GPU is busy" "$Q/last_refusal"; then break; fi
        log "REFUSED $name: $(head -1 "$Q/last_refusal")"
        if grep -q "sha256" "$Q/last_refusal"; then log "weights check failed, queue stops"; touch "$Q/STOP"; fi
        if (( first )); then
          printf '%s\t%s\t%s\n' "$name" "refused" "$(date -u +%FT%TZ)" >> "$Q/done.txt"
          break
        fi
        continue  # not marked done: it runs on its own as the next group (the GPU is free then)
      fi
      pids[$name]=$pid
      log "started $name (pid $pid)$( (( first )) || echo ' sharing the GPU'): $cmd"
      first=0
      sleep "$SETTLE"  # let the first job allocate its memory before a sharing job checks what is free
    done <<< "$group"
    if (( ${#pids[@]} == 0 )); then
      [[ -e "$Q/STOP" ]] || sleep "$RETRY"
      continue
    fi
    for name in "${!pids[@]}"; do
      while kill -0 "${pids[$name]}" 2>/dev/null; do sleep "$POLL"; done
      rc=$(grep -o '^# exit [0-9]*' "runs/$name/stdout.log" | tail -1 | cut -d' ' -f3)
      printf '%s\t%s\t%s\n' "$name" "${rc:-unknown}" "$(date -u +%FT%TZ)" >> "$Q/done.txt"
      log "finished $name, exit ${rc:-unknown}"
    done
    unset pids
  done
}

case "${1:-}" in
  start)
    mkdir -p "$Q"
    [[ -f "$Q/jobs.txt" ]] || { echo "no $Q/jobs.txt" >&2; exit 2; }
    if [[ -f "$Q/pid" ]] && kill -0 "$(cat "$Q/pid")" 2>/dev/null; then
      echo "queue already running (pid $(cat "$Q/pid"))" >&2; exit 1
    fi
    setsid nohup bash "$0" _run >> "$Q/queue.log" 2>&1 < /dev/null &
    echo $! > "$Q/pid"
    echo "queue started (pid $!), log $Q/queue.log"
    ;;
  _run) run_queue ;;
  status)
    if [[ -f "$Q/pid" ]] && kill -0 "$(cat "$Q/pid")" 2>/dev/null; then echo "queue running (pid $(cat "$Q/pid"))"
    else echo "queue not running"; fi
    echo "-- done:"; cat "$Q/done.txt" 2>/dev/null || true
    echo "-- next:"; next_job | cut -f1 || echo "(none)"
    echo "-- log:"; tail -5 "$Q/queue.log" 2>/dev/null || true
    ;;
  *) echo "usage: gpu_queue.sh start|status" >&2; exit 2 ;;
esac
