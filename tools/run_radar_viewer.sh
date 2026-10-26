#!/usr/bin/env bash
# Serve tools/radar_viewer.py on this machine and the LAN: http://localhost:5006 or http://<host-ip>:5006
#
# Usage: bash tools/run_radar_viewer.sh [OUT]       (env: PORT=5006, PY=~/radar-tools/.venv/bin/python)
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-data/nhabe}
PORT=${PORT:-5006}
PY=${PY:-$HOME/radar-tools/.venv/bin/python}

origins=(--allow-websocket-origin="localhost:$PORT" --allow-websocket-origin="127.0.0.1:$PORT"
         --allow-websocket-origin="$(hostname):$PORT")
for ip in $(hostname -I); do origins+=(--allow-websocket-origin="$ip:$PORT"); done

exec "$PY" -m panel serve tools/radar_viewer.py --address 0.0.0.0 --port "$PORT" "${origins[@]}" \
    --websocket-compression-level 6 --index radar_viewer --args "$OUT"
