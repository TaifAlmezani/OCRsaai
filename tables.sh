#!/usr/bin/env bash
# Table labelling driver. Settings: tables.yaml, overridden per batch by DATA_ROOT/tables/<batch>/config.yaml.
# Every step saves to DATA_ROOT/tables/<batch>/tables.db and can be re-run; it carries on where it stopped.
# One model on the GPU at a time.
#
#   ./tables.sh <batch> all       pick pages (Ovis failure score) and run every machine step up to review
#   ./tables.sh <batch> label     every machine step after the pick (crops ... decide)
#   ./tables.sh <batch> <step>    one step: pick | crops | pdfgrid | gpu | gemini | structure | qwen | cells |
#                                 decide | review | judge | export | hf | report
# Extra arguments go to the step, e.g.  ./tables.sh batch2 decide --set decide.disagreement=review
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
set -a; source .env; set +a
export HOST_UID HOST_GID; HOST_UID=$(id -u); HOST_GID=$(id -g)
B=${1:?batch}; STEP=${2:-all}; shift 2 || true
BD="$DATA_ROOT/tables/$B"
UV=(~/.local/bin/uv run -q --with httpx --with pdfplumber --with pypdfium2 --with opencv-python-headless
    --with numpy --with pyyaml)
DC=(docker compose)
OVIS_PY=${OVIS_PY:-$HOME/Desktop/WakebOCR/.venv/bin/python}
serve() { "${DC[@]}" --profile "$1" up -d "$1"; }
stop()  { "${DC[@]}" --profile "$1" stop "$1" >/dev/null 2>&1 || true; "${DC[@]}" --profile "$1" rm -f "$1" >/dev/null 2>&1 || true; }
gpu_free() { for s in nuqta ain qwen35 qwen35t candidate; do stop "$s"; done; }
with_server() { local svc=$1; shift; gpu_free; serve "$svc"; trap 'stop '"$svc"'; exit 130' INT TERM
                "$@" || true; stop "$svc"; trap - INT TERM; }
log() { echo "$(date '+%F %T') [$B] $*"; }

case "$STEP" in
  pick)
    log "candidates"; "${UV[@]}" python -m ocrsaai.tables.pick "$B" --candidates "$@"
    log "Ovis reads the candidates it has not read yet"; gpu_free
    (cd "$(dirname "$OVIS_PY")/../.." && VLLM_USE_FLASHINFER_SAMPLER=0 "$OVIS_PY" \
        "$OLDPWD/experiments/ovis_read.py" "$BD/cands" --gpu-mem 0.85 > "$BD/cands/ovis.log" 2>&1)
    log "failure score"; "${UV[@]}" python -m ocrsaai.tables.ovis_score "$B"
    log "pick"; "${UV[@]}" python -m ocrsaai.tables.pick "$B" "$@" ;;
  crops)     "${UV[@]}" python -m ocrsaai.tables.crops "$B" "$@" ;;
  pdfgrid)   "${UV[@]}" python -m ocrsaai.tables.pdfgrid "$B" "$@" ;;
  gpu)       gpu_free; "${DC[@]}" run --rm -T paddle python -m ocrsaai.tables.tsr "$B" "$@" ;;
  gemini)    "${UV[@]}" python -m ocrsaai.tables.gemini "$B" "$@" ;;
  structure) "${UV[@]}" python -m ocrsaai.tables.structure "$B" "$@" ;;
  qwen)      with_server qwen35t "${UV[@]}" python -m ocrsaai.tables.qwen "$B" "$@" ;;
  cells)     with_server nuqta "${UV[@]}" python -m ocrsaai.tables.cells "$B" --voter A "$@"
             with_server ain "${UV[@]}" python -m ocrsaai.tables.cells "$B" --voter B "$@" ;;
  decide)    "${UV[@]}" python -m ocrsaai.tables.decide "$B" "$@" ;;
  judge)     "${UV[@]}" python -m ocrsaai.tables.judge "$B" "$@" ;;
  review)    ~/.local/bin/uv run -q --with fastapi --with uvicorn --with opencv-python-headless --with numpy \
               --with pyyaml python -m ocrsaai.tables.review "$B" "$@" ;;
  export)    "${UV[@]}" python -m ocrsaai.tables.export "$B" "$@" ;;
  report)    "${UV[@]}" python -m ocrsaai.tables.report "$B" "$@" ;;
  hf)        ~/.local/bin/uv run -q --with datasets --with pillow --with "huggingface_hub==0.36.0" --with pyyaml \
               python -m ocrsaai.tables.hf_push "$B" "$@" ;;
  label)
    log "crops";     "$0" "$B" crops
    log "pdf grids"; "$0" "$B" pdfgrid
    log "table model (GPU) and Gemini (OpenRouter) side by side"
    "$0" "$B" gemini & G=$!
    "$0" "$B" gpu
    wait $G
    log "structure vote"; "$0" "$B" structure
    if [ "$("${UV[@]}" python -c "from ocrsaai.tables.db import DB; from ocrsaai.tables.common import batch_dir; print(len(DB(batch_dir('$B') / 'tables.db').tables('needs_qwen')))")" != 0 ]; then
      log "Qwen on tables the vote did not settle"; "$0" "$B" qwen
      log "structure vote again"; "$0" "$B" structure
    fi
    log "cells (Nuqta, then AIN)"; "$0" "$B" cells
    log "decide"; "$0" "$B" decide
    log "report"; "$0" "$B" report
    log "done: open the review page with ./tables.sh $B review --no-login --reviewer T" ;;
  all)
    log "pick"; "$0" "$B" pick
    "$0" "$B" label ;;
  *) echo "unknown step $STEP" >&2; exit 1 ;;
esac
