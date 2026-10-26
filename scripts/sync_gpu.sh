#!/usr/bin/env bash
# Mirror this repo's code to ~/nhabe-nowcast on the GPU host (D-17).
#
#   bash scripts/sync_gpu.sh [--dry-run]
#
# - Code (scripts/sync_allowlist.txt) is mirrored with --delete; everything else on the host is excluded,
#   so runs/, predictions/, logs/ and DEPLOYED there are never deleted.
# - meta/ is copied WITHOUT --delete: the data session generates files there on the host before copying
#   them back, and the local copy stays the original (CONSTRAINTS C6).
# - Never touches ~/nowcastnet-rewritten on the host.
# - Writes DEPLOYED = git describe + sha256 of the synced code + UTC time, recorded by every run.
set -euo pipefail
cd "$(dirname "$0")/.."

HOST=${NHABE_GPU_HOST:-binh1@172.30.41.27}
KEY=${NHABE_GPU_KEY:-$HOME/.ssh/id_ed25519_cpfs_ubuntu}
DEST=nhabe-nowcast
SSH="ssh -i $KEY -o BatchMode=yes -o ConnectTimeout=15"

dry=()
if [[ "${1:-}" == "--dry-run" ]]; then
  dry=(--dry-run --itemize-changes)
fi

rsync -az --delete "${dry[@]}" -e "$SSH" --exclude='__pycache__/' --exclude='*.pyc' \
  --include-from=scripts/sync_allowlist.txt --exclude='*' ./ "$HOST:$DEST/"
rsync -az "${dry[@]}" -e "$SSH" --exclude='__pycache__/' meta/ "$HOST:$DEST/meta/"

if [[ ${#dry[@]} -eq 0 ]]; then
  describe=$(git describe --always --abbrev=12 2>/dev/null || echo "no-commit")
  # `git describe --dirty` ignores untracked files, but new code is untracked until its first commit;
  # the test split must never be scored from such a tree (D-17, D-31).
  if [[ -n "$(git status --porcelain -- nhabe configs tests tools scripts third_party pyproject.toml meta)" ]]; then
    describe="$describe-dirty"
  fi
  code_sha=$( (git ls-files -co --exclude-standard -- nhabe configs tests tools scripts third_party pyproject.toml \
              | sort | xargs sha256sum) | sha256sum | cut -c1-16)
  stamp="$describe code:$code_sha $(date -u +%FT%TZ)"
  $SSH "$HOST" "printf '%s\n' '$stamp' > $DEST/DEPLOYED"
  echo "DEPLOYED $stamp"
fi
