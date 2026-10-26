#!/usr/bin/env bash
# Run tools/radar_prep.py over every source listed in a file (one directory or archive per line),
# then (re)build the NowcastNet events of every stream. Resumable: frames already in OUT are skipped.
#
# Usage: bash tools/run_radar_prep.sh SOURCES_FILE [OUT]
#   e.g. nohup nice -n 19 bash tools/run_radar_prep.sh logs/radar_prep.sources > logs/radar_prep.log 2>&1 &
set -euo pipefail

SOURCES=$1
OUT=${2:-data/nhabe}
PY=${PY:-$HOME/radar-tools/.venv/bin/python}

mapfile -t srcs < <(grep -v '^\s*$' "$SOURCES")
"$PY" tools/radar_prep.py frames "$OUT" "${srcs[@]}" --workers "${WORKERS:-8}"
"$PY" tools/radar_prep.py events "$OUT" --stream all --overwrite
