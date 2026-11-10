#!/usr/bin/env bash
# Serves each comparison model with vLLM on port 8004, reads every detected box with it
# (read_all_boxes.py) and stops the server. Answers go to DATA_ROOT/reports/diag_<name>.json and
# server logs to DATA_ROOT/reports/logs/. A model whose answers already exist is skipped.
#
#   experiments/run_models.sh              all models
#   experiments/run_models.sh ain qari     only these
#
# Nuqta-4B is not in the list: its readings are voter A's text from the normal pipeline run.
# Falcon-OCR has its own architecture and runs from TII's image instead of vLLM.
# Chandra 2 answers in HTML, so it gets a fixed limit of 1,024 tokens; the default limit (based on
# the length of Nuqta's text) cut off 270 of its answers. The Chandra prompt is the OCR prompt from
# datalab-to/chandra (chandra/prompts.py). The other prompts come from each model card, or the
# general prompt GEN when the card has none.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
set -a; source .env; set +a
export HOST_UID=$(id -u) HOST_GID=$(id -g)
LOGS=$DATA_ROOT/reports/logs
mkdir -p "$LOGS"

GEN="Transcribe the text in this image exactly as written, including diacritics and punctuation. Output only the text. If there is no text, output nothing."
QWEN3VL="Transcribe the text in this image exactly as written, including diacritics and punctuation. Output only the text."
NUQTA="Transcribe the Arabic text in this image exactly as written. Include only the diacritics (tashkeel) that are visible in the image."
QARI="Below is the image of one page of a document, as well as some raw textual content that was previously extracted for it. Just return the plain text representation of this document as if you were reading it naturally. Do not hallucinate."
NOTHINK='{"chat_template_kwargs":{"enable_thinking":false}}'
read -r -d '' CHANDRA <<'EOF'
OCR this image to HTML.

Only use these tags ['math', 'br', 'i', 'b', 'u', 'del', 'sup', 'sub', 'table', 'tr', 'td', 'p', 'th', 'div', 'pre', 'h1', 'h2', 'h3', 'h4', 'h5', 'ul', 'ol', 'li', 'input', 'a', 'span', 'img', 'hr', 'tbody', 'small', 'caption', 'strong', 'thead', 'big', 'code', 'chem'], and these attributes ['class', 'colspan', 'rowspan', 'display', 'checked', 'type', 'border', 'value', 'style', 'href', 'alt', 'align', 'data-bbox', 'data-label'].

Guidelines:
* Inline math: Surround math with <math>...</math> tags. Math expressions should be rendered in KaTeX-compatible LaTeX. Use display for block math.
* Tables: Use colspan and rowspan attributes to match table structure.
* Formatting: Maintain consistent formatting with the image, including spacing, indentation, subscripts/superscripts, and special characters.
* Images: Include a description of any images in the alt attribute of an <img> tag. Do not fill out the src property. Describe in detail inside the div tag. Also convert charts to high fidelity data, and convert diagrams to mermaid.
* Forms: Mark checkboxes and radio buttons properly.
* Text: join lines together properly into paragraphs using <p>...</p> tags.  Use <br> tags for line breaks within paragraphs, but only when absolutely necessary to maintain meaning.
* Chemistry: Use <chem>...</chem> tags for chemical formulas with reactive SMILES.
* Lists: Preserve indents and proper list markers.
* Use the simplest possible HTML structure that accurately represents the content of the block.
* Make sure the text is accurate and easy for a human to read and interpret.  Reading order should be correct and natural.
EOF

voter_json() {
  python3 -c 'import json, sys
model, served, url, prompt, extra, fixed = sys.argv[1:7]
d = {"type": "vllm", "model": model, "served_name": served, "base_url": url, "prompt": prompt, "concurrency": 32}
if extra: d["extra_body"] = json.loads(extra)
if fixed: d["max_tokens_fixed"] = int(fixed)
print(json.dumps(d))' "$@"
}

wait_ready() {
  for _ in $(seq 1 720); do
    eval "$2" && return 0
    if ! docker ps -q -f name=diagcand | grep -q .; then
      echo "[$1] server stopped"; docker logs diagcand 2>&1 | grep -iE 'error' | tail -5; return 1
    fi
    sleep 5
  done
  echo "[$1] server not ready in time"; return 1
}

read_and_stop() {
  experiments/core.sh read_all_boxes.py "$1" "$2" 2>&1 | tail -1
  docker logs diagcand > "$LOGS/$1.log" 2>&1
  docker rm -f diagcand >/dev/null 2>&1
  echo "[$1] done $(date +%T)"
}

serve_vllm() {
  local name=$1 model=$2 prompt=$3 extra=$4 fixed=$5; shift 5
  echo "[$name] serving $model $(date +%T)"
  docker rm -f diagcand >/dev/null 2>&1
  docker run -d --name diagcand --gpus all --network host --ipc host -u "$HOST_UID:$HOST_GID" \
    -v "$DATA_ROOT:/data" -e HOME=/data/home -e HF_HOME=/data/hf -e XDG_CACHE_HOME=/data/home/.cache \
    -e VLLM_CACHE_ROOT=/data/home/.cache/vllm -e TRITON_CACHE_DIR=/data/home/.cache/triton \
    --entrypoint vllm vllm/vllm-openai:v0.32.0 serve "$model" --served-model-name candidate --trust-remote-code \
    --host 127.0.0.1 --port 8004 --gpu-memory-utilization 0.88 --max-model-len 8192 --max-num-seqs 32 \
    --limit-mm-per-prompt '{"image": 1}' "$@" >/dev/null
  wait_ready "$name" 'docker logs diagcand 2>&1 | grep -q "Application startup complete"' \
    || { docker rm -f diagcand >/dev/null 2>&1; return; }
  read_and_stop "$name" "$(voter_json "$model" candidate http://127.0.0.1:8004/v1 "$prompt" "$extra" "$fixed")"
}

serve_falcon() {
  echo "[falcon] serving tiiuae/Falcon-OCR $(date +%T)"
  docker rm -f diagcand >/dev/null 2>&1
  docker run -d --name diagcand --gpus all -e EXPOSED_GPU_IDS=0 -e VLLM_GPU=0 -e PIPELINE_GPU=0 \
    -e VLLM_GPU_MEM_UTIL=0.80 -e HF_HOME=/hf -v "$DATA_ROOT/hf:/hf" -p 127.0.0.1:8004:8000 \
    ghcr.io/tiiuae/falcon-ocr:latest >/dev/null || { echo "[falcon] could not start the image"; return; }
  wait_ready falcon 'curl -sf http://127.0.0.1:8004/health >/dev/null' || { docker rm -f diagcand >/dev/null 2>&1; return; }
  read_and_stop falcon "$(voter_json tiiuae/Falcon-OCR falcon-ocr http://127.0.0.1:8004/v1 \
    $'Extract the text content from this image.\n<|OCR_PLAIN|>' "" "")"
}

run() {
  if [[ -s $DATA_ROOT/reports/diag_$1.json ]]; then echo "[$1] already done"; return; fi
  case $1 in
    qwen3vl)   serve_vllm qwen3vl   Qwen/Qwen3-VL-8B-Instruct-FP8            "$QWEN3VL" "" "" ;;
    nuqta08)   serve_vllm nuqta08   SalahALHaismawi/Nuqta-Arabic-OCR-0.8B    "$NUQTA" "$NOTHINK" "" ;;
    ain)       serve_vllm ain       MBZUAI/AIN                               "$GEN" "" "" --quantization fp8 ;;
    qwen35_9b) serve_vllm qwen35_9b Qwen/Qwen3.5-9B                          "$GEN" "$NOTHINK" "" --quantization fp8 ;;
    paddlevl)  serve_vllm paddlevl  PaddlePaddle/PaddleOCR-VL-1.6            "OCR:" "" "" ;;
    qari)      serve_vllm qari      NAMAA-Space/Qari-OCR-v0.3-VL-2B-Instruct "$QARI" "" "" ;;
    chandra2)  serve_vllm chandra2  datalab-to/chandra-ocr-2                 "$CHANDRA" "$NOTHINK" 1024 ;;
    surya2)    serve_vllm surya2    datalab-to/surya-ocr-2                   "OCR this block image to HTML." "$NOTHINK" "" ;;
    glmocr)    serve_vllm glmocr    zai-org/GLM-OCR                          "Text Recognition:" "" "" ;;
    qwen2vl)   serve_vllm qwen2vl   Qwen/Qwen2-VL-7B-Instruct                "$GEN" "" "" --quantization fp8 ;;
    falcon)    serve_falcon ;;
    *)         echo "unknown model: $1" ;;
  esac
}

models=("$@")
[[ ${#models[@]} -gt 0 ]] || models=(qwen3vl nuqta08 ain qwen35_9b paddlevl qari chandra2 surya2 glmocr qwen2vl falcon)
for m in "${models[@]}"; do run "$m"; done
