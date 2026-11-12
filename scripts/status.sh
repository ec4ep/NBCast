#!/usr/bin/env bash
# One-screen status of the GPU host: queue, training runs, evaluations, resources. Read only.
#
#   bash scripts/status.sh              # on the GPU host, inside ~/nhabe-nowcast
#   bash scripts/status.sh --remote     # from the laptop (ssh to the host, same output)
#   bash scripts/status.sh --laptop <x.trycloudflare.com>   # the personal GPU laptop (WSL) via its Cloudflare tunnel;
#                                       # the address can also come from NHABE_LAPTOP_TUNNEL
set -uo pipefail

if [[ "${1:-}" == "--remote" ]]; then
  HOST=${NHABE_GPU_HOST:-binh1@172.30.41.27}
  KEY=${NHABE_GPU_KEY:-$HOME/.ssh/id_ed25519_cpfs_ubuntu}
  # this file, not the host's copy, so the laptop's version runs even before a sync
  exec ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=20 "$HOST" 'cd ~/nhabe-nowcast && NHABE_REPO=$PWD bash -s' < "$0"
fi
if [[ "${1:-}" == "--laptop" ]]; then
  TUNNEL=${2:-${NHABE_LAPTOP_TUNNEL:?give the laptop tunnel address (cloudflared prints a new one at every start)}}
  TUNNEL=${TUNNEL#https://}; TUNNEL=${TUNNEL%/}
  KEY=${NHABE_LAPTOP_KEY:-$HOME/.ssh/id_ed25519_personal_gpu}
  exec ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=40 -o UserKnownHostsFile="$HOME/.ssh/known_hosts_personal_gpu" \
    -o HostKeyAlias=personal-gpu -o ProxyCommand="${CLOUDFLARED:-$HOME/.local/bin/cloudflared} access ssh --hostname %h" \
    "root@$TUNNEL" 'export PATH=$PATH:/usr/lib/wsl/lib; cd ~/nhabe-nowcast && NHABE_REPO=$PWD bash -s' < "$0"
fi
cd "${NHABE_REPO:-$(dirname "$0")/..}"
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

echo; echo "== schedule (estimates: train = min(max_hours, steps left x s/it + final reserve), eval = cases x s/case)"
python3 - <<'EOF'
import datetime as dt
import json
import os
import re
import time
import tomllib
from pathlib import Path

CASES = {"val": 3373, "val_indep": 353, "test": 4230, "test_indep": 427}  # docs/specs: split=cases (D-28)
S_IT, S_CASE, OTHER_H, GAP_H = 0.45, 2.5, 0.25, 5 / 60  # defaults; GAP = queue settle + poll between groups
PROGRESS = re.compile(r"^\s*(\S+): (\d+)/(\d+) cases, ([0-9.]+) s/case")
now = time.time()


def alive(pid: str | None) -> bool:
    return bool(pid) and Path(f"/proc/{pid.strip()}").exists()


def progress_lines(path: Path) -> list[tuple[str, int, int, float]]:
    try:
        return [(m[1], int(m[2]), int(m[3]), float(m[4])) for m in map(PROGRESS.match, path.read_text(errors="replace")
                                                                       .splitlines()) if m]
    except OSError:
        return []


# s/case of each forecaster from every finished eval log (queue jobs and the pysteps grid)
speed: dict[str, float] = {}
for log in [*Path("runs").glob("*/stdout.log"), *Path("runs").glob("grid*/*.log")]:
    for name, i, n, s in progress_lines(log):
        if i == n:
            speed[name] = s


def toml(path: str) -> dict:
    try:
        return tomllib.loads(Path(path).read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def forecaster_name(cfg: dict) -> str:
    """The name its progress lines carry: `name`, else the model directory of `out` (runs/eval/<name>/<split>)."""
    return str(cfg.get("name") or (Path(cfg["out"]).parent.name if cfg.get("out") else cfg.get("model", "?")))


# model type (model_b, nowcastnet_ft, ...) of every forecaster name with an eval config, for a type's median speed
kind = {forecaster_name(c): str(c.get("model", "?")) for c in map(toml, map(str, Path("configs/eval").glob("*.toml")))}


def case_speed(cfg: dict) -> tuple[float, str]:
    """s/case on this machine: the model's own past eval, else the median of its type's past evals here (a seed
    ensemble: its members' type times their number; a mixture: the sum of its members), else the default."""
    name, model = forecaster_name(cfg), str(cfg.get("model", "?"))
    if name in speed:
        return speed[name], "past run"
    if cfg.get("members"):
        parts = [case_speed(toml(m))[0] for m in cfg["members"]]
        return sum(parts), "sum of its models"
    n = len(cfg.get("train_configs") or [None])
    same = sorted(s for f, s in speed.items() if kind.get(f) == ("model_b" if model == "model_b_ens" else model))
    if same:
        return n * same[len(same) // 2], f"median of {len(same)} {model} evals here" + (f" x{n}" if n > 1 else "")
    return S_CASE, "default"


def machine_s_it() -> tuple[float, str]:
    """Median s/iter of the finished training runs on this machine (>= 1000 steps), else the default."""
    its = []
    for log in Path("runs").glob("*/log.jsonl"):
        rows = [r for r in map(json.loads, log.read_text().splitlines() or []) if "s_per_iter" in r]
        if rows and rows[-1].get("step", 0) >= 1000:
            its.append(rows[-1]["s_per_iter"])
    its.sort()
    return (its[len(its) // 2], f"median of {len(its)} runs here") if its else (S_IT, "default")


def eval_configs(cmd: str) -> list[str]:
    loop = re.search(r"for c in (.+?); do .*configs/eval/\$c\.toml", cmd)
    if loop:
        return [f"configs/eval/{c}.toml" for c in loop[1].split()]
    return re.findall(r"configs/eval/\S+\.toml", cmd)


def finished_since(cfg: dict, started: float) -> bool:
    if not cfg.get("out"):
        return False
    out, limit = Path(cfg["out"]), int(cfg.get("limit") or 0)
    metrics = (out.with_name(f"{out.name}_limit{limit}") if limit else out) / "metrics.json"
    return metrics.exists() and metrics.stat().st_mtime > started


def eval_hours(cmd: str, started: float | None, log: Path) -> tuple[float, str]:
    """Hours left of the eval configs in cmd. Running (`started`): configs with a newer metrics.json are done, and
    the first one left is the one in progress, timed from the job's last progress line."""
    last = progress_lines(log)[-1:] if started else []
    total, notes, current = 0.0, [], True
    for path in eval_configs(cmd):
        cfg = toml(path)
        if started and finished_since(cfg, started):
            continue
        if started and current and last and last[0][1] < last[0][2]:
            _, i, n, s = last[0]
            total += (n - i) * s / 3600
            notes.append(f"{Path(path).stem} {i}/{n}")
        else:
            n = int(cfg.get("limit") or 0) or CASES.get(cfg.get("split", "val"), CASES["val"])
            # the rest of a running chain goes at the speed it runs at now (same model, same GPU sharing)
            s, basis = (last[0][3], "now") if last else case_speed(cfg)
            total += n * s / 3600
            notes.append(f"{Path(path).stem} {n}x{s:.1f}s ({basis})")
        current = False
    return total, ", ".join(notes)


def train_hours(cmd: str, running: bool) -> tuple[float, str]:
    m = re.search(r"configs/train/\S+\.toml", cmd)
    cfg = toml(m[0]) if m else {}
    cap = float(cfg.get("max_hours", 12.0))
    steps = int(cfg.get("max_steps", 100_000))
    reserve = float(cfg.get("final_reserve_h", 0.75))
    log = Path("runs") / str(cfg.get("run", "?")) / "log.jsonl"
    if running and log.exists():
        rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
        train = [r for r in rows if "loss" in r]
        if train:
            t = train[-1]
            left = max(steps - t["step"], 0) * t.get("s_per_iter", S_IT) / 3600 + reserve
            return min(max(cap - t.get("hours", 0), 0), left), f"step {t['step']}/{steps}, cap {cap:g} h"
    if steps == 0:  # resume-only: redoes the final choice, which took selected.json hours - training hours before
        sel = log.parent / "selected.json"
        train = [r for r in map(json.loads, log.read_text().splitlines() if log.exists() else []) if "loss" in r]
        if sel.exists() and train:
            took = json.loads(sel.read_text())["hours"] - train[-1].get("hours", 0)
            if 0 < took <= reserve:
                return took, "final choice only, as long as the last one"
        return reserve, "final choice only"
    s_it, basis = smoke_speed(str(cfg.get("run", "?")))
    return min(cap, steps * s_it / 3600 + reserve), f"{steps} steps at {s_it:.2f} s/it ({basis}), cap {cap:g} h"


def smoke_speed(run: str) -> tuple[float, str]:
    """s/iter of the run's smoke (runs/<run>_smoke*/log.jsonl, the latest one that trained), else this machine's
    median of finished runs."""
    for log in sorted(Path("runs").glob(f"{run}_smoke*/log.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        rows = [r for r in map(json.loads, log.read_text().splitlines()) if "s_per_iter" in r]
        if rows:
            return rows[-1]["s_per_iter"], log.parent.name
    return machine_s_it()


def exit_code(name: str) -> str | None:
    """Exit code of a job this queue started that has ended (done.txt is only written once its whole group ends)."""
    pid_file, log = Path("runs") / name / "pid", Path("runs") / name / "stdout.log"
    if not pid_file.exists() or pid_file.stat().st_mtime <= queue_start or alive(pid_file.read_text()):
        return None
    codes = re.findall(r"^# exit (\d+)", log.read_text(errors="replace"), re.M) if log.exists() else []
    return codes[-1] if codes else "unknown"


def estimate(name: str, cmd: str) -> tuple[float, str, float | None]:
    """Hours left, basis, and the job's start time when it is running."""
    pid_file = Path("runs") / name / "pid"
    pid = pid_file.read_text() if pid_file.exists() else None
    started = pid_file.stat().st_mtime if alive(pid) and pid_file.stat().st_mtime > queue_start else None
    if "nhabe train" in cmd:
        h, note = train_hours(cmd, started is not None)
    elif "nhabe eval " in cmd:
        h, note = eval_hours(cmd, started, Path("runs") / name / "stdout.log")
    elif "probblend dump" in cmd:  # one forecast per val case, as an eval
        cfg = toml(eval_configs(cmd)[0]) if eval_configs(cmd) else {}
        s, basis = case_speed(cfg)
        h, note = CASES["val"] * s / 3600, f"val {CASES['val']}x{s:.1f}s ({basis})"
    else:
        h, note = OTHER_H, "default"
    return h, note, started


def bar(frac: float) -> str:
    frac = min(max(frac, 0.0), 1.0)
    return f"[{'#' * round(10 * frac):10s}] {100 * frac:3.0f}%"


Q = Path("runs/queue")
if not (Q / "jobs.txt").exists():  # e.g. the personal laptop before its first queue
    print("no queue here (runs/queue/jobs.txt)")
    raise SystemExit
queue_start =(Q / "pid").stat().st_mtime if (Q / "pid").exists() else 0.0
done = {line.split("\t")[0]: line.split("\t")[1] for line in (Q / "done.txt").read_text().splitlines()
        if "\t" in line} if (Q / "done.txt").exists() else {}
groups: list[list[tuple[str, str]]] = []
for line in (Q / "jobs.txt").read_text().splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    name, _, cmd = line.strip().partition(" ")
    if name.endswith("+") and groups:
        groups[-1].append((name[:-1], cmd))
    else:
        groups.append([(name, cmd)])

clock = now
fmt = lambda t: dt.datetime.fromtimestamp(t).strftime("%d/%m %H:%M")  # noqa: E731
queue_alive = alive((Q / "pid").read_text()) if (Q / "pid").exists() else False
if not queue_alive:
    print("queue NOT running: the times below assume it is started now")
def started_here(name: str) -> bool:
    pid_file = Path("runs") / name / "pid"
    return pid_file.exists() and pid_file.stat().st_mtime > queue_start


# a "+" job the queue refused to share the GPU with (too little VRAM) runs on its own right after its group
split_groups = []
for group in groups:
    lead, *rest = group
    refused = [j for j in rest if started_here(lead[0]) and not started_here(j[0]) and j[0] not in done]
    split_groups.append([j for j in group if j not in refused])
    split_groups += [[j] for j in refused]
groups = split_groups
for group in groups:
    for n, _ in group:
        if n not in done and exit_code(n) is not None:
            done[n] = exit_code(n)
    left = [(n, c) for n, c in group if n not in done]
    if not left:
        continue
    rows = [(n, *estimate(n, c)) for n, c in left]
    span = max(h for _, h, _, _ in rows)
    start = clock
    for n, h, note, started in rows:
        # % of the job's time: elapsed / (elapsed + estimated left)
        elapsed = (now - started) / 3600 if started else 0.0
        state = "running" if started else "waiting"
        print(f"{fmt(started or start)} -> {fmt(start + h * 3600)}  {state:7s} {bar(elapsed / (elapsed + h or 1))}  "
              f"{n:24s} ~{h:5.2f} h left  {note}")
    clock = start + (span + GAP_H) * 3600
commands = {n: c for g in groups for n, c in g}
# "# dropped: <job> <why>" in jobs.txt marks a failed job that is deliberately not rerun
dropped = dict(m.groups() for m in re.finditer(r"^#\s*dropped:\s*(\S+)\s*(.*)$", (Q / "jobs.txt").read_text(), re.M))
handled, open_failures = [], []
for n, s in done.items():
    if s in ("0", "refused"):
        continue
    log = Path("runs") / n / "stdout.log"
    if not log.exists():  # a failed run's folder is renamed <name>_failed_<why> to keep its log
        log = next(iter(sorted(Path("runs").glob(f"{n}_failed_*/stdout.log"))), log)
    rerun = [m for m, c in commands.items() if m != n and c == commands.get(n) and done.get(m, "0") == "0"]
    if rerun:
        handled.append(f"{n} -> {rerun[0]}")
    elif n in dropped:
        handled.append(f"{n} dropped ({dropped[n]})")
    else:
        open_failures.append(f"{n} exit {s} (see {log})")
for f in open_failures:
    print(f"{'':30s}FAILED  ⚠ not rerun, not dropped: {f}")
if handled:
    print(f"{'':30s}past failures, handled: {'; '.join(handled)}")
if queue_alive and clock > now:  # wall clock since the queue started, against the end of the last job
    end = clock - GAP_H * 3600
    print(f"{fmt(queue_start)} -> {fmt(end)}  queue   {bar((now - queue_start) / (end - queue_start))}  "
          f"{'all of jobs.txt':24s} ~{(end - now) / 3600:5.2f} h left")

# nhabe evaluations outside the queue (e.g. the pysteps grid under xargs): stdout not a queue job's stdout.log
for proc in Path("/proc").iterdir():
    if not proc.name.isdigit():
        continue
    try:
        argv = (proc / "cmdline").read_bytes().split(b"\0")
        out = os.readlink(proc / "fd" / "1")
    except OSError:
        continue
    args = [a.decode(errors="replace") for a in argv if a]
    if len(args) < 4 or args[1:4] != ["-m", "nhabe", "eval"] or "/runs/" not in out or out.endswith("/stdout.log"):
        continue
    lines = progress_lines(Path(out))
    started = os.stat(proc).st_mtime  # /proc/<pid> appears when the process starts
    if lines:
        _, i, n, s = lines[-1]
        print(f"{fmt(started)} -> {fmt(now + (n - i) * s)}  running {bar(i / n)}  {Path(args[4]).stem:24s} "
              f"~{(n - i) * s / 3600:5.2f} h left  {i}/{n} cases at {s:.1f} s/case, outside the queue "
              f"({Path(out).parent.name})")
    else:  # the first progress line comes after 100 cases (~2 h for STLDM): use the runner's timing on val, if any
        stem, ran = Path(args[4]).stem, (now - started) / 3600
        cfg = toml(str(Path(os.readlink(proc / "cwd")) / args[4]))  # relative to the process, e.g. ~/nhabe-test
        n = CASES.get(str(cfg.get("split", "val")), CASES["val"])
        bench = [float(m[2]) for log in (Path.home() / "nhabe-test").glob("runs/*test/log")
                 for m in re.finditer(r"(?m)^\S+ (\S+): ([0-9.]+) s/case on", log.read_text(errors="replace"))
                 if stem.startswith(m[1] + "_")]
        if bench:
            left = max(n * bench[-1] / 3600 - ran, 0)
            print(f"{fmt(started)} -> {fmt(now + left * 3600)}  running {bar(ran / (ran + left))}  {stem:24s} "
                  f"~{left:5.2f} h left  {n} cases at ~{bench[-1]:.0f} s/case (timed on val), running for {ran:.2f} h, "
                  f"outside the queue ({Path(out).parent.name})")
        else:
            print(f"{fmt(started)} -> ?            running {bar(0)}  {stem:24s} running for {ran:.2f} h, time left "
                  f"unknown until the first progress line (at 100 cases), outside the queue ({Path(out).parent.name})")

# test runners of the test-only copy (~/nhabe-test, laptop 05/11): scripts alive and the end of their logs
test_dir = Path.home() / "nhabe-test"
if test_dir.exists():
    runners = []
    for proc in Path("/proc").iterdir():
        try:
            argv = [a.decode(errors="replace") for a in (proc / "cmdline").read_bytes().split(b"\0") if a]
        except OSError:
            continue
        if len(argv) == 2 and argv[0] == "bash" and re.fullmatch(r"run_\w+_tests(_\d+)?\.sh", argv[1]):
            runners.append(argv[1])
    print()
    print(f"== test runners in {test_dir}: {', '.join(sorted(runners)) or 'none running'}")
    for log in sorted(test_dir.glob("runs/*test/log")):
        tail = log.read_text(errors="replace").splitlines()[-3:]
        print(f"-- {log.parent.name} ({len(list(log.parent.glob('*.done')))} configs done):")
        for line in tail:
            print(f"   {line}")
EOF
