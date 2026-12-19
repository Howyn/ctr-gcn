#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=/root/autodl-tmp/venv-ctr-infer/bin/python
root=work_dir/ntu60/xsub
name=joint_complement_pilot8
log=logs/$name.log
if (( $# > 1 )) || [[ $# == 1 && "$1" != --shutdown ]]; then
  echo "Usage: bash tools/start_joint_complement.sh [--shutdown]" >&2
  exit 2
fi
if [[ -e "$root/$name/verified.json" ]]; then
  echo "Already complete. See $root/$name/paired.csv"
  exit 0
fi
command -v screen >/dev/null
[[ -x "$py" ]] || { echo "Missing $py" >&2; exit 1; }
for file in data/ntu/NTU60_CS.npz \
    "$root"/joint_asu_pilot8/{settings.json,verified.json,standard.pt,predictions.npz} \
    "$root"/joint_visible_pilot8/{settings.json,verified.json,visible.pt,visible_epochs.csv,predictions.npz}; do
  [[ -s "$file" ]] || { echo "Missing $file. Restore the 8-epoch pilot files." >&2; exit 1; }
done
if screen -ls | grep -Eq "[0-9]+[.]$name[[:space:]]"; then
  echo "Already running. See $log"
  exit 0
fi
"$py" -c 'import torch; assert torch.cuda.is_available(), "Start AutoDL in GPU mode."; print(torch.cuda.get_device_name(0))'
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
screen -dmS "$name" bash -c '
  py=$1
  log=$2
  shift 2
  exec "$py" -u tools/run_joint_complement.py --device 0 "$@" >> "$log" 2>&1
' _ "$py" "$log" "$@"
echo "Submitted $name ${1:-without shutdown}. Follow with tail -F $log"
