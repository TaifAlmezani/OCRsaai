#!/usr/bin/env bash
# Table labelling driver for one batch. Every step saves to DATA_ROOT/tables/<batch>/tables.db and can be re-run;
# it carries on where it stopped. One model on the GPU at a time.
#   ./tables.sh <batch> pick|crops|gpu|gemini|pdfgrid|structure|cells|decide|review|export|all
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
set -a; source .env; set +a
export HOST_UID HOST_GID; HOST_UID=$(id -u); HOST_GID=$(id -g)
B=${1:?batch}; STEP=${2:-all}; shift 2 || true
UV=(~/.local/bin/uv run --with httpx --with pdfplumber --with opencv-python-headless --with numpy --with pyyaml)
DC=(docker compose)
serve() { "${DC[@]}" --profile "$1" up -d "$1"; }
stop()  { "${DC[@]}" --profile "$1" stop "$1" >/dev/null 2>&1 || true; "${DC[@]}" --profile "$1" rm -f "$1" >/dev/null 2>&1 || true; }
cells() { local svc=$1 v=$2; serve "$svc"; trap 'stop '"$svc"'; exit 130' INT TERM
          "${UV[@]}" python -m ocrsaai.tables.cells "$B" --voter "$v" || true; stop "$svc"; trap - INT TERM; }
case "$STEP" in
  crops)     "${UV[@]}" python -m ocrsaai.tables.crops "$B" ;;
  gpu)       "${DC[@]}" run --rm -T paddle python -m ocrsaai.tables.tsr "$B" "$@" ;;
  gemini)    "${UV[@]}" python -m ocrsaai.tables.gemini "$B" --budget 8 "$@" ;;
  pdfgrid)   "${UV[@]}" python -m ocrsaai.tables.pdfgrid "$B" "$@" ;;
  structure) "${UV[@]}" python -m ocrsaai.tables.structure "$B" "$@" ;;
  cells)     cells nuqta A; cells ain B ;;
  decide)    "${UV[@]}" python -m ocrsaai.tables.decide "$B" ;;
  review)    ~/.local/bin/uv run --with fastapi --with uvicorn --with opencv-python-headless --with numpy \
               python -m ocrsaai.tables.review "$B" "$@" ;;
  export)    "${UV[@]}" python -m ocrsaai.tables.export "$B" ;;
  all)       "$0" "$B" crops
             "$0" "$B" gpu
             "$0" "$B" gemini & G=$!
             "$0" "$B" pdfgrid
             wait $G
             "$0" "$B" structure
             "$0" "$B" cells
             "$0" "$B" decide ;;
  *) echo "unknown step $STEP" >&2; exit 1 ;;
esac
