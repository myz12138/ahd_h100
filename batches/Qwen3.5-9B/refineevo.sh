#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../sequence.sh" "Qwen3.5-9B/refineevo" "$@"
