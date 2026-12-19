#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=/root/autodl-tmp/venv-ctr-infer/bin/python
name=joint_reliable_state15
log=logs/$name.log
if (( $# > 1 )) || [[ $# == 1 && "$1" != "--shutdown" ]]; then
  echo "Usage: bash $0 [--shutdown]" >&2
  exit 2
fi
command -v screen >/dev/null
[[ -x "$py" ]] || { echo "Missing $py" >&2; exit 1; }
if [[ -e work_dir/${name}_both.json ]]; then
  echo "Already completed. See work_dir/${name}_both.json"
  exit 0
fi
for file in work_dir/joint_asu_formal15_both.json \
  work_dir/{ntu60/xsub,ntu120/xset}/joint_asu_formal15/{verified.json,predictions.npz,summary.csv} \
  data/ntu/NTU60_CS.npz data/ntu120/NTU120_CSub_frame300.npz; do
  [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
if screen -ls | grep -Eq "[0-9]+[.]$name[[:space:]]"; then
  echo "Existing session. See $log"
  exit 0
fi
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
screen -dmS "$name" bash -c '
  py=$1
  log=$2
  shift 2
  exec "$py" -u tools/run_joint_reliable.py --device 0 "$@" >> "$log" 2>&1
' _ "$py" "$log" "$@"
echo "Screen requested. Follow with tail -F $log"
