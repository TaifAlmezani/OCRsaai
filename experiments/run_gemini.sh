#!/usr/bin/env bash
# Reads every detected box with Gemini models through Google's OpenAI-compatible endpoint.
# Needs GEMINI_API_KEY in .env. This sends every line crop of the document to Google.
#
#   experiments/run_gemini.sh <name>:<model>:<reasoning_effort> ...
#   e.g. experiments/run_gemini.sh gemini25flash:gemini-2.5-flash:none gemini25pro:gemini-2.5-pro:low
#
# The script first prints the Gemini models the key can use. Answers go to
# DATA_ROOT/reports/diag_<name>.json, the same format as run_models.sh.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
set -a; source .env; set +a
BASE=https://generativelanguage.googleapis.com/v1beta/openai
[[ -n "${GEMINI_API_KEY:-}" ]] || { echo "GEMINI_API_KEY is missing in .env"; exit 1; }

echo "Gemini models available to this key:"
curl -s -H "Authorization: Bearer $GEMINI_API_KEY" "$BASE/models" | python3 -c 'import json, sys
d = json.load(sys.stdin)
for m in d.get("data", []):
    if "gemini" in m["id"]:
        print("  ", m["id"])
if "data" not in d:
    print(d)'

GEN="Transcribe the text in this image exactly as written, including diacritics and punctuation. Output only the text. If there is no text, output nothing."
for spec in "$@"; do
  IFS=: read -r name model effort <<<"$spec"
  if [[ -s $DATA_ROOT/reports/diag_$name.json ]]; then echo "[$name] already done"; continue; fi
  echo "[$name] $model (reasoning_effort=$effort) $(date +%T)"
  vj=$(python3 -c 'import json, sys
model, base, prompt, effort = sys.argv[1:5]
print(json.dumps({"type": "vllm", "model": model, "served_name": model, "base_url": base,
                  "api_key_env": "GEMINI_API_KEY", "prompt": prompt, "concurrency": 8,
                  "extra_body": {"max_tokens": 4096, "reasoning_effort": effort}}))' "$model" "$BASE" "$GEN" "$effort")
  experiments/core.sh read_all_boxes.py "$name" "$vj" 2>&1 | grep -vE 'httpx|^$' | tail -2
done
