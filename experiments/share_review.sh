#!/usr/bin/env bash
# Shares the review screen (review_judge.py) over the internet through ngrok. The free ngrok account's
# fixed domain is used, so the address stays the same between restarts. Both run detached, so they keep
# going after the terminal closes; they stop when the PC sleeps or shuts down. Logins come from
# REVIEW_USERS in .env.
#
#   experiments/share_review.sh start <test folder>[,<test folder>...] <judge> [<second judge>]
#       e.g. experiments/share_review.sh start doc3_aub,doc4_aub gemma4_31b argon
#       (pages of all the folders go in one queue)
#   experiments/share_review.sh url      print the public address
#   experiments/share_review.sh stop
#
# Needs ngrok in ~/.local/bin with the account token saved (ngrok config add-authtoken <token>).
# Cloudflare quick tunnels do not work on the office network (the connection is reset).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
set -a; source .env; set +a
export HOST_UID=$(id -u) HOST_GID=$(id -g)
NGROK=${NGROK:-$HOME/.local/bin/ngrok}
LOG=$DATA_ROOT/reports/ngrok.log

url() {
  curl -s http://127.0.0.1:4040/api/tunnels 2>/dev/null |
    python3 -c "import sys, json; t = json.load(sys.stdin)['tunnels']; print(t[0]['public_url'] if t else '')" 2>/dev/null
}

case "${1:-}" in
  start)
    [[ $# -ge 3 ]] || { sed -n '2,15p' "$0"; exit 1; }
    [[ -n ${REVIEW_USERS:-} ]] || { echo "Set REVIEW_USERS in .env first (name:password,...)" >&2; exit 1; }
    IFS=, read -ra folders <<<"$2"; judge=$3 second=${4:-}
    configs=(); for f in "${folders[@]}"; do configs+=("/data/$f/config.yaml"); done
    docker rm -f ocr-review >/dev/null 2>&1 || true
    docker compose run -d --rm --name ocr-review -e OCR_CONFIG="${configs[0]}" core \
      python /app/experiments/review_judge.py "$judge" ${second:+--second "$second"} --config "${configs[@]}" >/dev/null
    for _ in $(seq 150); do curl -s -o /dev/null http://127.0.0.1:7860/ && break; sleep 2; done
    if [[ -z $(url) ]]; then
      nohup setsid "$NGROK" http 7860 --log stdout >"$LOG" 2>&1 </dev/null &
      for _ in $(seq 30); do [[ -n $(url) ]] && break; sleep 1; done
    fi
    echo "Review screen: $(url)" ;;
  url)  url ;;
  stop) pkill -x ngrok || true
        docker rm -f ocr-review >/dev/null 2>&1 || true
        echo stopped ;;
  *)    sed -n '2,15p' "$0"; exit 1 ;;
esac
