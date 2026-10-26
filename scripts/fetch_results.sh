#!/usr/bin/env bash
# Copy a report generated on the GPU host (python -m nhabe report configs/report/<name>.toml) into docs/results/,
# the committed copy that `python -m nhabe check-results` verifies (CONSTRAINTS C4).
#
#   bash scripts/fetch_results.sh <name>
set -euo pipefail
cd "$(dirname "$0")/.."

name=${1:?report name, e.g. M0}
[[ $name =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad report name: $name" >&2; exit 2; }
HOST=${NHABE_GPU_HOST:-binh1@172.30.41.27}
KEY=${NHABE_GPU_KEY:-$HOME/.ssh/id_ed25519_cpfs_ubuntu}
mkdir -p docs/results
scp -i "$KEY" -o BatchMode=yes "$HOST:nhabe-nowcast/runs/reports/$name/$name.md" \
    "$HOST:nhabe-nowcast/runs/reports/$name/$name.json" docs/results/
if ssh -i "$KEY" -o BatchMode=yes "$HOST" "test -d nhabe-nowcast/runs/reports/$name/thesis"; then
  mkdir -p "docs/results/thesis/$name"
  scp -i "$KEY" -o BatchMode=yes "$HOST:nhabe-nowcast/runs/reports/$name/thesis/*" "docs/results/thesis/$name/"
fi
echo "docs/results/$name.md, docs/results/$name.json"
