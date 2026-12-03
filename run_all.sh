#!/usr/bin/env bash
# The whole experiment in one command, from a fresh clone:
#   TABPFN_TOKEN=<Prior Labs API key> bash run_all.sh
# Two fits per task: TabPFN-4 through the Prior Labs API on the full training set, and the open
# TabPFN-3.5 weights on 1M rows, its limit (wants a GPU with 80 GB). One model only:
#   bash run_all.sh tabpfn4
# Options after -- go to run.py, e.g. token estimates without fitting:
#   bash run_all.sh tabpfn4 -- --dry-run
set -euo pipefail
cd "$(dirname "$0")"
MODELS=() EXTRA=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then shift; EXTRA=("$@"); break; fi
  MODELS+=("$1"); shift
done
[ ${#MODELS[@]} -eq 0 ] && MODELS=(tabpfn4 tabpfn35)
for m in "${MODELS[@]}"; do
  if [ "$m" != hgb ] && [ -z "${TABPFN_TOKEN:-}" ]; then
    echo "TABPFN_TOKEN is not set: $m needs a Prior Labs key (the API, or the weights licence for tabpfn35)" >&2
    exit 1
  fi
done
[ -n "${IN_DOCKER:-}" ] || pip install -q -r requirements.txt
python data.py motor
python data.py hot
python data.py higgs
for MODEL in "${MODELS[@]}"; do
  case "$MODEL" in
    tabpfn35|tabpfn35api) SIZE=1000000 ;;  # TabPFN-3.5's row limit
    *) SIZE=10000000 ;;  # TabPFN-4's row limit: all rows, except 10M of HIGGS's 10.5M
  esac
  for TASK in motor_tnn hot_gearbox hot_power hot_stop higgs; do
    python run.py --task "$TASK" --model "$MODEL" --sizes "$SIZE" ${EXTRA[@]+"${EXTRA[@]}"}
  done
done
python plot.py
