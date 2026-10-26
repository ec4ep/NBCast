#!/usr/bin/env bash
# Start a long job on the GPU host, detached, after the checks of SPEC §12 / CONSTRAINTS C6.
# Run ON the GPU host, inside ~/nhabe-nowcast:
#
#   bash scripts/run_bg.sh <run-name> -- <command ...>    e.g.  bash scripts/run_bg.sh b0 -- $PY -m nhabe train configs/train/b0.toml
#   bash scripts/run_bg.sh --selftest
#
# Refuses to start when the GPU is busy (another process > 1 GiB VRAM or utilisation > 20 %) or when the
# NowcastNet weights changed; re-checks the weights after the job. Log: runs/<run-name>/stdout.log.
set -euo pipefail

WEIGHTS=${NHABE_WEIGHTS:-$HOME/nowcastnet-rewritten/data/weights/nowcastnet.pt}
WEIGHTS_SHA=cc2fe0f5d5769e370659ae09bec07fca232ddda3249f546868a324b347ed329e
BUSY_UTIL=20
BUSY_MIB=1024
SHARED_MIN_FREE_MIB=${NHABE_SHARED_MIN_FREE_MIB:-4000}
MIN_AVAIL_MIB=${NHABE_MIN_AVAIL_MIB:-3000}

weights_ok() {
  [[ "$(sha256sum "$WEIGHTS" | cut -d' ' -f1)" == "${NHABE_EXPECT_SHA:-$WEIGHTS_SHA}" ]]
}

# Desktop apps keep ~1.3 GB of VRAM in small slices; a training job of someone else shows up as one big
# process or as sustained utilisation, so those are what count as "busy".
gpu_busy() {
  local util mib
  # the desktop (browser, compositor) spikes to ~45 % for a moment; a training job keeps it up, so take the
  # minimum of 5 samples over 2 s
  util=${NHABE_FAKE_UTIL:-$(for _ in 1 2 3 4 5; do
           nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1; sleep 0.5
         done | sort -n | head -1)}
  mib=${NHABE_FAKE_PROC_MIB:-$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits \
                               | sort -n | tail -1)}
  (( ${util:-0} > BUSY_UTIL || ${mib:-0} > BUSY_MIB ))
}

selftest() {
  local fails=0
  NHABE_FAKE_UTIL=69 gpu_busy || { echo "FAIL: 69 % utilisation not seen as busy"; fails=1; }
  NHABE_FAKE_UTIL=1 NHABE_FAKE_PROC_MIB=467 gpu_busy && { echo "FAIL: desktop apps seen as busy"; fails=1; }
  NHABE_FAKE_UTIL=1 NHABE_FAKE_PROC_MIB=6000 gpu_busy || { echo "FAIL: 6 GB process not seen as busy"; fails=1; }
  weights_ok || { echo "FAIL: real weights rejected"; fails=1; }
  NHABE_EXPECT_SHA=deadbeef weights_ok && { echo "FAIL: wrong sha accepted"; fails=1; }
  local out
  out=$(NHABE_FAKE_AVAIL_MIB=100 bash "$0" _selftest_job -- true 2>&1) && { echo "FAIL: started with low RAM"; fails=1; }
  grep -q "RAM is low" <<< "$out" || { echo "FAIL: low RAM not refused: $out"; fails=1; }
  (( fails == 0 )) && echo "selftest ok"
  return $fails
}

if [[ "${1:-}" == "--selftest" ]]; then
  selftest
  exit $?
fi

name=${1:?run name}
[[ "${2:-}" == "--" ]] || { echo "usage: run_bg.sh <run-name> -- <command ...>" >&2; exit 2; }
shift 2
[[ $name =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad run name: $name" >&2; exit 2; }

weights_ok || { echo "refusing: $WEIGHTS does not match its sha256" >&2; exit 1; }
# 16 GB shared with the desktop and the CPU baselines: a job started short of RAM gets someone killed overnight
avail_mib=${NHABE_FAKE_AVAIL_MIB:-$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)}
if (( avail_mib < MIN_AVAIL_MIB )); then
  echo "refusing: the GPU is busy (RAM is low: ${avail_mib} MiB available < ${MIN_AVAIL_MIB} MiB)" >&2
  exit 1
fi
if [[ "${NHABE_ALLOW_SHARED:-0}" == 1 ]]; then
  # an approved pair (gpu_queue.sh "+" line): share the GPU, but only with enough memory left for both
  free_mib=${NHABE_FAKE_FREE_MIB:-$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)}
  if (( free_mib < SHARED_MIN_FREE_MIB )); then
    echo "refusing to share the GPU: ${free_mib} MiB free < ${SHARED_MIN_FREE_MIB} MiB" >&2
    exit 1
  fi
elif gpu_busy; then
  echo "refusing: the GPU is busy (another process or utilisation > ${BUSY_UTIL} %); ask the user first" >&2
  nvidia-smi >&2
  exit 1
fi

# Shared desktop with 16 hardware threads: cap the math libraries of every job (callers may override).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} \
       OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} PYTHONDONTWRITEBYTECODE=1

dir=runs/$name
mkdir -p "$dir"
cmd=$(printf '%q ' "$@")
{
  echo "# $(date -u +%FT%TZ) $(cat DEPLOYED 2>/dev/null || echo 'DEPLOYED missing')"
  echo "# $cmd"
} > "$dir/stdout.log"
setsid nohup bash -c "$cmd; rc=\$?; \
  if [[ \"\$(sha256sum '$WEIGHTS' | cut -d' ' -f1)\" == '$WEIGHTS_SHA' ]]; then echo '# weights sha256 unchanged'; \
  else echo '# ERROR: weights sha256 CHANGED'; rc=99; fi; echo \"# exit \$rc \$(date -u +%FT%TZ)\"; exit \$rc" \
  >> "$dir/stdout.log" 2>&1 < /dev/null &
echo $! > "$dir/pid"
echo "started $name (pid $(cat "$dir/pid")), log $dir/stdout.log"
