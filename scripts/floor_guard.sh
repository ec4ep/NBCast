#!/usr/bin/env bash
# CONSTRAINTS.md floor check on the diff since a base commit (default HEAD); see scripts/floor_guard.py.
#   bash scripts/floor_guard.sh [--base REF]
exec python3 "$(dirname "$0")/floor_guard.py" "$@"
