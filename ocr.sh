#!/usr/bin/env bash
# OCRsaai driver. Everything runs in Docker; this script only calls docker compose.
# vlm_pass <service> <stage> starts one model server, runs the pass and always stops the server,
# so the GPU is free for the next model. Run ./ocr.sh with no arguments to see all commands.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

[[ -f .env ]] || { echo "Missing .env: cp .env.example .env and fill it in." >&2; exit 1; }
set -a; source .env; set +a
export HOST_UID HOST_GID
HOST_UID=$(id -u); HOST_GID=$(id -g)
mkdir -p "$DATA_ROOT"/{home,hf,models,cache,out,reports,gold}

DC=(docker compose)
core()   { "${DC[@]}" run --rm core   python -m ocrsaai "$@"; }
paddle() { "${DC[@]}" run --rm paddle python -m ocrsaai "$@"; }
serve()  { "${DC[@]}" --profile "$1" up -d "$1"; }
stop()   { "${DC[@]}" --profile "$1" stop "$1" >/dev/null 2>&1 || true
           "${DC[@]}" --profile "$1" rm -f "$1" >/dev/null 2>&1 || true; }

vlm_pass() {
  local svc=$1 stage=$2 rc=0; shift 2
  serve "$svc"
  trap 'stop '"$svc"'; exit 130' INT TERM
  echo "[$svc] waiting for server + running pass $stage (first start downloads the model; logs: ./ocr.sh logs $svc)"
  core pass "$stage" "$@" || rc=$?
  stop "$svc"
  trap - INT TERM
  return $rc
}

usage() {
  cat <<'EOF'
Usage: ./ocr.sh <command>
  build                 build ocrsaai images + pull vLLM image
  selftest              check GPU + Paddle models in the paddle container
  test                  run unit tests (core + paddle containers)
  ingest <file|dir>     render/dedup pages into the state DB
  pass1 [--max-pages N] detection (2 detectors) + layout (paddle, GPU)
  passA [--max-pages N] voter A (Nuqta-Arabic-OCR-4B via vLLM)
  passB [--max-pages N] voter B (AIN-7B via vLLM), drops pages where A != B
  passC [--max-pages N] voter C (Qwen3.5-9B via vLLM), drops pages where A != C
  write                 write ACCEPTED pages to Parquet in DATA_ROOT/out/hf
  run                   pass1 -> passA -> passB -> passC -> write
  status                page counts per state + drop reasons + QA
  drops [--reason R]    show why pages were dropped (first failing line)
  qa                    QA review UI on http://127.0.0.1:7860
  push [--force]        upload new Parquet + dataset card to Hugging Face (QA-gated)
  requeue [--reason R]  move DROPPED pages back so they are re-processed
  logs <nuqta|ain|qwen35|candidate>
  bakeoff init [--n N] | bakeoff run --voter A|B|C|ppocr|<candidate> | bakeoff report
  bakeoff-serve <hf-model-id>   serve a bakeoff candidate on :8004 (stop with: ./ocr.sh stop candidate)
  serve <nuqta|ain|qwen35>     start one vLLM server (e.g. for bakeoff)
  stop <nuqta|ain|qwen35|candidate>
EOF
}

cmd=${1:-}; shift || true
case "$cmd" in
  build)    "${DC[@]}" --profile tools build
            "${DC[@]}" --profile nuqta pull nuqta ;;
  selftest) paddle selftest-paddle ;;
  test)     "${DC[@]}" run --rm core   python -m pytest -q -p no:cacheprovider /app/tests
            "${DC[@]}" run --rm paddle python -m pytest -q -p no:cacheprovider /app/tests/test_paddle.py ;;
  ingest)   [[ $# -ge 1 ]] || { usage; exit 1; }
            src=$(readlink -f "$1")
            if [[ -d $src ]]; then
              "${DC[@]}" run --rm -v "$src":/input:ro core python -m ocrsaai ingest /input --root /input
            else
              "${DC[@]}" run --rm -v "$(dirname "$src")":/input:ro core \
                python -m ocrsaai ingest "/input/$(basename "$src")" --root /input
            fi ;;
  pass1)    paddle pass1 "$@" ;;
  passA)    vlm_pass nuqta A "$@" ;;
  passB)    vlm_pass ain B "$@" ;;
  passC)    vlm_pass qwen35 C "$@" ;;
  write)    core write ;;
  run)      paddle pass1; vlm_pass nuqta A; vlm_pass ain B; vlm_pass qwen35 C; core write; core status ;;
  status)   core status ;;
  drops)    core drops "$@" ;;
  qa)       core qa ;;
  qa-report) core qa-report ;;
  push)     core push "$@" ;;
  requeue)  core requeue "$@" ;;
  logs)     "${DC[@]}" --profile "$1" logs -f "$1" ;;
  serve)    serve "$1" ;;
  stop)     stop "$1" ;;
  bakeoff)  if [[ ${1:-} == run && ${3:-} == ppocr ]]; then paddle bakeoff "$@"; else core bakeoff "$@"; fi ;;
  bakeoff-serve) export VLLM_CANDIDATE="$1"; serve candidate ;;
  *)        usage ;;
esac
