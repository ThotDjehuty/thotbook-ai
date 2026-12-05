#!/usr/bin/env bash
# Mirror the LaTeX/PDF paper workspace into the shared HFThot-Research corpus
# so the PDFs enter the lakehouse (thot-fs + ThotBook-AI knowledge + wiki index).
#
#   thotbook-ai/papers/*.pdf  ->  ThotCloud/data/files/HFThot-Research/thotbook-ai/
#
# Idempotent (rsync). Only PDFs cross the boundary: the LaTeX sources stay in
# the repo. Learnt outputs land under HFThot-Research/_thotbook/thotbook-ai/
# (owned by thotbook-know), never back into papers/.
#
# Usage:
#   scripts/mirror_papers.sh            # copy + learn new PDFs locally
#   scripts/mirror_papers.sh --dry-run  # show what would copy, learn nothing
#   scripts/mirror_papers.sh --no-learn # copy only
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="$(cd "$REPO/.." && pwd)"
SRC="$REPO/papers"
DEST="$WORKSPACE/ThotCloud/data/files/HFThot-Research/thotbook-ai"

DRY=0
LEARN=1
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --no-learn) LEARN=0 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "unknown flag: $arg" >&2; exit 2 ;;
  esac
done

[ -d "$SRC" ] || { echo "no source dir: $SRC" >&2; exit 1; }
mkdir -p "$DEST"

RSYNC=(rsync -a --prune-empty-dirs
       --include='*/' --include='*.pdf' --exclude='*')
[ "$DRY" = 1 ] && RSYNC+=(--dry-run -v)

echo "mirror: $SRC -> $DEST"
"${RSYNC[@]}" "$SRC"/ "$DEST"/

total=$(find "$DEST" -type f -name '*.pdf' | wc -l | tr -d ' ')
echo "shared corpus now holds $total mirrored PDF(s) under thotbook-ai/"

[ "$DRY" = 1 ] && { echo "dry-run: nothing learnt"; exit 0; }

if [ "$LEARN" = 1 ]; then
  KNOW="$REPO/target/release/thotbook-know"
  if [ -x "$KNOW" ]; then
    # Learn only the PDFs that are new/changed; thotbook-know skips unchanged
    # documents, so this is cheap on repeat runs. (bash 3.2-safe: no mapfile.)
    PDFS=()
    while IFS= read -r f; do PDFS+=("$f"); done < <(find "$DEST" -type f -name '*.pdf' -print)
    if [ "${#PDFS[@]}" -gt 0 ]; then
      echo "learning ${#PDFS[@]} PDF(s) into the local concept space…"
      "$KNOW" ingest "${PDFS[@]}" || echo "warning: thotbook-know ingest returned non-zero" >&2
    fi
  else
    echo "note: $KNOW absent — run 'make know-build' to enable learning" >&2
  fi
  # Refresh the Drive catalogue so the PDFs are visible in thot-fs immediately.
  docker exec thotcloud-thot-fs thot-fs index >/dev/null 2>&1 \
    && echo "thot-fs re-indexed" || true
fi
