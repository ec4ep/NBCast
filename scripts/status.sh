#!/usr/bin/env bash
# One-screen status of the GPU host: queue, training runs, evaluations, resources. Read only.
#
#   bash scripts/status.sh              # on the GPU host, inside ~/nhabe-nowcast
#   bash scripts/status.sh --remote     # from the laptop (ssh to the host, same output)
set -uo pipefail

if [[ "${1:-}" == "--remote" ]]; then
  HOST=${NHABE_GPU_HOST:-binh1@172.30.41.27}
  KEY=${NHABE_GPU_KEY:-$HOME/.ssh/id_ed25519_cpfs_ubuntu}
  exec ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=20 "$HOST" 'cd ~/nhabe-nowcast && bash scripts/status.sh'
fi
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/nowcastnet-rewritten/.venv/bin/python}

echo "== $(date '+%F %T %Z')   load $(cut -d' ' -f1-3 /proc/loadavg)   code $(cut -d' ' -f1-2 DEPLOYED 2>/dev/null)"
free -m | awk 'NR == 2 {printf "RAM: %d MiB available of %d   ", $7, $2} NR == 3 {printf "swap used %d MiB\n", $3}'
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader \
  | awk -F', ' '{print "GPU: " $1 " busy, " $2 " of " $3}'

echo; echo "== queue"
bash scripts/gpu_queue.sh status 2>/dev/null | sed -n '1p;/-- done/,/-- log/p' | grep -v -- '-- log'

echo; echo "== training runs (last log line, last val_indep_P, final choice)"
"$PY" - <<'EOF'
import json
from pathlib import Path

for log in sorted(Path("runs").glob("*/log.jsonl"), key=lambda p: p.stat().st_mtime):
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    train = [r for r in rows if "loss" in r]
    val = [r for r in rows if "val_indep_P" in r]
    if not train:
        continue
    t = train[-1]
    sel = log.parent / "selected.json"
    done = json.loads(sel.read_text()) if sel.exists() else None
    alive = "running" if (log.parent / "pid").exists() and Path(f"/proc/{(log.parent / 'pid').read_text().strip()}").exists() else "stopped"
    print(f"{log.parent.name:24s} {alive:8s} step {t['step']:>6} {t.get('hours', 0):5.2f} h  loss {t['loss']:.4f}  "
          f"{t.get('s_per_iter', 0):.2f} s/it  vram {t.get('vram_peak_gb', 0):.1f} GB  "
          f"val_indep_P {val[-1]['val_indep_P']:.4f} @ {val[-1]['step']}" if val else
          f"{log.parent.name:24s} {alive:8s} step {t['step']:>6} {t.get('hours', 0):5.2f} h  loss {t['loss']:.4f}")
    if done:
        print(f"{'':24s} final: {done['chosen']}  val P {done['val_P']}  stopped by {done['stopped_by']}")
EOF

echo; echo "== evaluations (finished: P; running: last progress line)"
for m in runs/eval/*/*/; do
  if [[ -f $m/metrics.json ]]; then
    "$PY" -c "import json,sys; m=json.load(open(sys.argv[1])); f=m.get('full') or {}; \
print(f\"{sys.argv[2]:40s} P {m['P']:.4f}  P_QM {f.get('P_QM_in_sample', float('nan')):.4f}  cases {m['n_cases']}\")" \
      "$m/metrics.json" "${m#runs/eval/}"
  fi
done
for log in runs/*/stdout.log; do
  last=$(grep -E 'cases, [0-9.]+ s/case' "$log" | tail -1)
  pid=$(cat "${log%stdout.log}pid" 2>/dev/null)
  if [[ -n "$last" && -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then echo "running ${log%/stdout.log}: ${last## }"; fi
done
