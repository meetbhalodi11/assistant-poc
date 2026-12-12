#!/usr/bin/env bash
# Rebuilds dist/knowledge.chpack from every PDF in sources/.
#
#   pipeline/rebuild_pack.sh "CineLife+ 2K User Guide"
#
# The argument is the pack name shown in the chat panel. Uses
# pipeline/.venv/bin/python if it exists, otherwise python3 (override with
# PYTHON=/path/to/python). Run from anywhere.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:-Projector documentation}"
EMBEDDER="$ROOT/models/bge-small-en-v1.5-q8_0.gguf"
OUT="$ROOT/dist/knowledge.chpack"

PY="${PYTHON:-$ROOT/pipeline/.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

shopt -s nullglob
PDFS=("$ROOT"/sources/*.pdf)
if [ "${#PDFS[@]}" -eq 0 ]; then
  echo "No PDFs found in $ROOT/sources" >&2
  exit 1
fi
if [ ! -f "$EMBEDDER" ]; then
  echo "Embedding model not found: $EMBEDDER" >&2
  exit 1
fi

echo "Building \"$NAME\" from ${#PDFS[@]} PDF(s) with $PY"
"$PY" "$ROOT/pipeline/build_pack.py" \
  --pdf "${PDFS[@]}" \
  --embedder "$EMBEDDER" \
  --name "$NAME" \
  --out "$OUT"
