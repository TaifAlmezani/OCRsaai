#!/usr/bin/env bash
# Runs a script from experiments/ inside the core container, e.g. experiments/core.sh analyze.py agreement
# docs/ is mounted writable so make_samples.py can write docs/samples.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
set -a; source .env; set +a
export HOST_UID=$(id -u) HOST_GID=$(id -g)
script=$1; shift
docker compose run --rm -T -v "$PWD/docs:/app/docs" core python "/app/experiments/$script" "$@"
