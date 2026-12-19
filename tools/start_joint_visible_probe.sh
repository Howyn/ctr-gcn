#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=/root/autodl-tmp/venv-ctr-infer/bin/python
root=work_dir/ntu60/xsub
name=joint_visible_probe8
log=logs/$name.log
if (( $# )); then
  echo "Usage: bash tools/start_joint_visible_probe.sh (inference only, no shutdown)" >&2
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
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
screen -dmS "$name" bash -c '
  exec "$1" -u tools/run_joint_visible_probe.py --device 0 >> "$2" 2>&1
' _ "$py" "$log"
echo "Submitted $name. Inference only, no shutdown. Follow with tail -F $log"
