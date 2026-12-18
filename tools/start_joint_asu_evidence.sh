#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=/root/autodl-tmp/venv-ctr-infer/bin/python
root=work_dir/ntu60/xsub
name=joint_asu_single_evidence8
log=logs/$name.log
if (( $# > 1 )) || [[ $# == 1 && "$1" != "--shutdown" ]]; then
  echo "Usage: bash $0 [--shutdown]" >&2
  exit 2
fi
command -v screen >/dev/null
[[ -x "$py" ]] || { echo "Missing $py" >&2; exit 1; }
if [[ -e "$root/$name/verified.json" ]]; then
  echo "Already verified. See $root/$name/primary.csv"
  exit 0
fi
for file in data/ntu/NTU60_CS.npz "$root"/joint_asu_pilot8/{standard.pt,full.pt} \
  "$root"/joint_asu_v3_pilot8/features.pt "$root"/joint_asu_v4_pilot8/{single.pt,full.pt} \
  "$root"/{joint_asu_pilot8,joint_asu_v3_pilot8,joint_asu_v4_pilot8}/{settings.json,verified.json,predictions.npz,drift_source_ids.npy}; do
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
  exec "$py" -u tools/run_joint_asu_evidence.py --device 0 "$@" >> "$log" 2>&1
' _ "$py" "$log" "$@"
echo "Screen requested. Follow with tail -F $log"
