#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
name=joint_part15
log=logs/$name.log
py=/root/autodl-tmp/venv-ctr-infer/bin/python
if (( $# > 1 )) || [[ $# == 1 && "$1" != --shutdown && "$1" != --dev-only ]]; then
  echo "Usage: bash $0 [--shutdown | --dev-only]" >&2
  exit 2
fi
if [[ -f work_dir/${name}_both.json ]]; then
  echo "Already complete. No training or shutdown."
  exit 0
fi
command -v screen >/dev/null
if screen -ls | grep -Eq "[0-9]+[.]$name[[:space:]]"; then
  echo "Already running. Options unchanged. See $log"
  exit 0
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ -x "$py" ]] || { echo "Missing $py" >&2; exit 1; }
"$py" -c 'import sys, torch, mamba_ssm, causal_conv1d
if not torch.cuda.is_available(): sys.exit("Start AutoDL with a GPU.")
print(torch.cuda.get_device_name(0))'
root=work_dir/ntu60/xsub
files=(data/ntu/NTU60_CS.npz)
if [[ ! -f "$root/${name}_dev/verified.json" ]]; then
  files+=("$root"/joint_visible_pilot8/{settings.json,verified.json,visible.pt,visible_epochs.csv}
          "$root"/joint_complement_pilot8/{settings.json,verified.json,matched.pt,matched_epochs.csv,predictions.npz})
fi
if [[ ${1:-} != --dev-only ]]; then
  files+=(data/ntu120/NTU120_CSub_frame300.npz
          work_dir/{ntu60/xsub,ntu120/xset}/joint_asu_formal15/{settings.json,verified.json,standard.pt,standard_epochs.csv,predictions.npz})
fi
for file in "${files[@]}"; do
  [[ -s "$file" ]] || { echo "Restore missing file: $file" >&2; exit 1; }
done
mkdir -p logs
screen -dmS "$name" bash -c '
  py=$1
  log=$2
  shift 2
  exec "$py" -u tools/run_joint_part15.py --device 0 "$@" >> "$log" 2>&1
' _ "$py" "$log" "$@"
echo "Submitted $name ${1:-without shutdown}. Follow with tail -F $log"
