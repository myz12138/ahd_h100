#!/usr/bin/env bash
# 由 run_first.sh 依次调用。每条命令接收相同的显卡和并发参数。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# ReEvo，依次为 BPP + MKP、FSSP + JSSP、CVRP + VRPTW
./first.sh 01 "$@"
./first.sh 02 "$@"
./first.sh 03 "$@"
# Hercules
./first.sh 04 "$@"
./first.sh 05 "$@"
./first.sh 06 "$@"
# EoH
./first.sh 07 "$@"
./first.sh 08 "$@"
./first.sh 09 "$@"
# RefineEvo
./first.sh 10 "$@"
./first.sh 11 "$@"
./first.sh 12 "$@"
