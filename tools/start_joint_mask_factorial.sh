#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py=/root/autodl-tmp/venv-ctr-infer/bin/python
root=work_dir/ntu60/xsub
name=joint_mask_factorial8
log=logs/$name.log
if (( $# )); then
  echo "Usage: bash tools/start_joint_mask_factorial.sh (inference only, no shutdown)" >&2
  exit 2
fi
if [[ -e "$root/$name/verified.json" ]]; then
  echo "Already complete. See $root/$name/focus.csv"
  exit 0
fi
command -v screen >/dev/null
[[ -x "$py" ]] || { echo "Missing $py" >&2; exit 1; }
for file in data/ntu/NTU60_CS.npz \
    "$root"/joint_visible_pilot8/{settings.json,verified.json,visible.pt,visible_epochs.csv} \
    "$root"/joint_complement_pilot8/{settings.json,verified.json,matched.pt,matched_epochs.csv,predictions.npz}; do
  [[ -s "$file" ]] || { echo "Missing $file. Restore the original pilot files." >&2; exit 1; }
done
if screen -ls | grep -Eq "[0-9]+[.]$name[[:space:]]"; then
  echo "Already running. See $log"
  exit 0
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -c 'import torch,sys; sys.exit("Start AutoDL in GPU mode.") if not torch.cuda.is_available() else print(torch.cuda.get_device_name(0))'
mkdir -p logs
screen -dmS "$name" bash -c '
  exec "$1" -u tools/run_joint_mask_factorial.py --device 0 >> "$2" 2>&1
' _ "$py" "$log"
echo "Submitted $name. Inference only, no shutdown. Follow with tail -F $log"
