#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../sequence.sh" "Llama3.2-1B/refineevo" "$@"
