#!/usr/bin/env bash
# R3 table labelling driver (DATA_REQUEST v6.2, R3). Settings: tables.yaml, overridden by DATA_ROOT/tables/<batch>/config.yaml
# (an R3 batch sets gemini.prompt_version r3, every decide.accept rule false, review.sample_pages 0, and r3_pick).
# Every step saves to DATA_ROOT/tables/<batch>/tables.db and can be re-run. One model on the GPU at a time.
#
#   ./tables_r3.sh <batch> pick           pages from the R3 inventory (ocrsaai/tables/r3_pick.py), then contact sheets
#   ./tables_r3.sh <batch> label_free     the steps that cost nothing and need no Gemini answer: crops, pdfgrid, gpu
#   ./tables_r3.sh <batch> gemini         Gemini through OpenRouter (paid; gemini.budget_usd is the hard stop)
#   ./tables_r3.sh <batch> label_rest     everything after Gemini: structure, qwen when needed, structure, cells,
#                                         decide, report
#                                         With structure.rule r3v2 in the batch's config.yaml, after the structure
#                                         vote: pagecheck, pocrvl (GPU), confirm, repair (free repairs); cells
#                                         (Nuqta, AIN) only when cells.run is true
#   ./tables_r3.sh <batch> <step>         one step: crops | pdfgrid | gpu | structure | qwen | cells | decide | report
#                                         | pagecheck | pocrvl | confirm | repair
#   ./tables_r3.sh <batch> reread [--run]
#                                     list the Gemini re-reads with a hint for tables still not confirmed, with the
#                                     cost; paid calls only with --run, under reread.max_usd (ocrsaai/tables/r3_reread.py)
#   ./tables_r3.sh all queue [--budget N] [--write]
#                                     T's pages across the R3 batches (r3_collect.batches), at most
#                                     review.budget_pages, every case covered once first, and how every other
#                                     table ends (ocrsaai/tables/r3_queue.py); without --write it only prints
#   ./tables_r3.sh <batch> review [--port 7871] [--no-login --reviewer <name>]
#                                     review page with first and second checks (ocrsaai/tables/r3_review.py)
#   ./tables_r3.sh <batch> export --out <dir> [--people <yaml>] [--dry-run-allow-unchecked]
#                                     R3 JSONL of the person-checked tables (more batches: --batches b1 b2 ...)
#   ./tables_r3.sh <batch> check <dir>   format and quota check of an export folder
#   ./tables_r3.sh <batch> pagetext --max-cost USD [--limit N] [--only <page> ...] | --dry-run [--out <dir>]
#                                     Gemini draft of the page text outside the tables (ocrsaai/tables/r3_pagetext.py;
#                                     paid; only for a batch whose config.yaml sets pagetext.enabled: true)
#   ./tables_r3.sh all collect [--out <dir>] [--people <yaml>]
#                                     every R3 batch (r3_collect.batches of tables.yaml) gathered into one folder,
#                                     default DATA_ROOT/tables/r3/collected: drafts, person-checked export, reviews,
#                                     backups of the batch databases (ocrsaai/tables/r3_collect.py; read only, no
#                                     upload). A batch name in place of all gathers that batch only.
#   ./tables_r3.sh <batch|all> augment [--photo-copies N] [--digital-copies N] [--severity X] [--transforms a,b]
#                                     augmented training images of the accepted phone photos and the digital
#                                     tables, into DATA_ROOT/tables/r3/collected/augmented (ocrsaai/tables/
#                                     r3_augment.py; off unless r3_augment.enabled is true; no label is changed)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
set -a; source .env; set +a
export HOST_UID HOST_GID; HOST_UID=$(id -u); HOST_GID=$(id -g)
B=${1:?batch}; STEP=${2:?step}; shift 2
UV=(~/.local/bin/uv run -q --with opencv-python-headless --with numpy --with pyyaml --with httpx --with pdfplumber --with pypdfium2
    --with fastapi --with uvicorn --with pillow)
UVT=("${UV[@]}")
DC=(docker compose)
serve() { "${DC[@]}" --profile "$1" up -d "$1"; }
stop()  { "${DC[@]}" --profile "$1" stop "$1" >/dev/null 2>&1 || true; "${DC[@]}" --profile "$1" rm -f "$1" >/dev/null 2>&1 || true; }
gpu_free() { for s in nuqta ain qwen35 qwen35t candidate pocrvl; do stop "$s"; done; }
with_server() { local svc=$1; shift; gpu_free; serve "$svc"; trap 'stop '"$svc"'; exit 130' INT TERM
                "$@" || true; stop "$svc"; trap - INT TERM; }
log() { echo "$(date '+%F %T') [$B] $*"; }
setting() { "${UVT[@]}" python -c "from ocrsaai.tables.common import load_cfg; c = load_cfg('$B', save=False)
v = c$1; print(str(v).lower())"; }

case "$STEP" in
  pick)      "${UVT[@]}" python -m ocrsaai.tables.r3_pick "$B" "$@"
             "${UVT[@]}" python -m ocrsaai.tables.r3_pick "$B" --sheets ;;
  crops)     "${UVT[@]}" python -m ocrsaai.tables.crops "$B" "$@" ;;
  pdfgrid)   "${UVT[@]}" python -m ocrsaai.tables.pdfgrid "$B" "$@" ;;
  gpu)       gpu_free; "${DC[@]}" run --rm -T paddle python -m ocrsaai.tables.tsr "$B" "$@" ;;
  gemini)    "${UVT[@]}" python -m ocrsaai.tables.gemini "$B" "$@" ;;
  structure) "${UVT[@]}" python -m ocrsaai.tables.structure "$B" "$@" ;;
  qwen)      with_server qwen35t "${UVT[@]}" python -m ocrsaai.tables.qwen "$B" "$@" ;;
  cells)     with_server nuqta "${UVT[@]}" python -m ocrsaai.tables.cells "$B" --voter A "$@"
             with_server ain "${UVT[@]}" python -m ocrsaai.tables.cells "$B" --voter B "$@" ;;
  decide)    "${UVT[@]}" python -m ocrsaai.tables.decide "$B" "$@" ;;
  report)    "${UVT[@]}" python -m ocrsaai.tables.report "$B" "$@" ;;
  pagecheck) "${UVT[@]}" python -m ocrsaai.tables.pagecheck "$B" "$@" ;;
  pocrvl)    with_server pocrvl "${UVT[@]}" python -m ocrsaai.tables.pocrvl "$B" "$@" ;;
  confirm)   "${UVT[@]}" python -m ocrsaai.tables.r3_confirm "$B" "$@" ;;
  repair)    "${UVT[@]}" python -m ocrsaai.tables.r3_repair "$B" "$@" ;;
  reread)    "${UVT[@]}" python -m ocrsaai.tables.r3_reread "$B" "$@" ;;
  queue)     if [ "$B" = all ]; then "${UVT[@]}" --with fastapi python -m ocrsaai.tables.r3_queue "$@"
             else "${UVT[@]}" --with fastapi python -m ocrsaai.tables.r3_queue --batches "$B" "$@"; fi ;;
  label_free)
    log "crops";            "$0" "$B" crops
    log "pdf grids";        "$0" "$B" pdfgrid
    log "table model (GPU)"; "$0" "$B" gpu ;;
  label_rest)
    log "structure vote"; "$0" "$B" structure
    if [ "$("${UVT[@]}" python -c "from ocrsaai.tables.db import DB; from ocrsaai.tables.common import batch_dir; print(len(DB(batch_dir('$B') / 'tables.db').tables('needs_qwen')))")" != 0 ]; then
      log "Qwen on tables the vote did not settle"; "$0" "$B" qwen
      log "structure vote again"; "$0" "$B" structure
    fi
    if [ "$(setting "['structure'].get('rule', 'vote')")" = r3v2 ]; then
      log "page check"; "$0" "$B" pagecheck
      log "PaddleOCR-VL (GPU)"; "$0" "$B" pocrvl
      log "structure rule r3v2"; "$0" "$B" confirm
      log "free repairs"; "$0" "$B" repair
    fi
    if [ "$(setting "['cells'].get('run', True)")" = true ]; then
      log "cells (Nuqta, then AIN)"; "$0" "$B" cells
    else
      log "cells skipped (cells.run false)"
    fi
    log "decide"; "$0" "$B" decide
    log "report"; "$0" "$B" report
    log "done: open the review page with ./tables_r3.sh $B review --no-login --reviewer T" ;;
  review) if [ "$B" = all ]; then "${UVT[@]}" --with fastapi --with uvicorn python -m ocrsaai.tables.r3_hub "$@"
          else "${UVT[@]}" --with fastapi --with uvicorn python -m ocrsaai.tables.r3_review "$B" "$@"; fi ;;
  export) if [[ " $* " == *" --batches "* ]]; then "${UV[@]}" python -m ocrsaai.tables.r3_export "$@"
          else "${UV[@]}" python -m ocrsaai.tables.r3_export --batches "$B" "$@"; fi ;;
  check)  "${UV[@]}" python -m ocrsaai.tables.r3_check "$@" ;;
  collect) if [ "$B" = all ] || [[ " $* " == *" --batches "* ]]; then "${UV[@]}" --with fastapi python -m ocrsaai.tables.r3_collect "$@"
           else "${UV[@]}" --with fastapi python -m ocrsaai.tables.r3_collect --batches "$B" "$@"; fi ;;
  pagetext) "${UVT[@]}" python -m ocrsaai.tables.r3_pagetext "$B" "$@" ;;
  photopack) "${UV[@]}" --with pillow python -m ocrsaai.tables.r3_photos pack "$B" "$@" ;;
  photos) "${UV[@]}" --with pillow python -m ocrsaai.tables.r3_photos intake "$B" "$@" ;;
  augment) if [ "$B" = all ]; then "${UV[@]}" --with fastapi --with pillow python -m ocrsaai.tables.r3_augment "$@"
           else "${UV[@]}" --with fastapi --with pillow python -m ocrsaai.tables.r3_augment --batches "$B" "$@"; fi ;;
  hf) "${UV[@]}" --with datasets --with pillow --with huggingface_hub python -m ocrsaai.tables.r3_hf_push "$@" ;;
  *) echo "unknown step $STEP" >&2; exit 1 ;;
esac
