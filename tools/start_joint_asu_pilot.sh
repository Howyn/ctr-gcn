#!/usr/bin/env bash
# AutoDL launcher. Always run from this checked-out repository.
set -euo pipefail
cd "$(dirname "$0")/.."
py=/root/autodl-tmp/venv-ctr-infer/bin/python
out=work_dir/ntu60/xsub/joint_asu_pilot8
name=joint_asu_pilot8
log="logs/$name.log"
if [[ ! -x "$py" || ! -s data/ntu/NTU60_CS.npz ]]; then
  echo "Missing $py or data/ntu/NTU60_CS.npz" >&2
  exit 1
fi
if [[ -e "$out/verified.json" ]]; then
  echo "Already verified. See $out/summary.csv"
  exit 0
fi
if screen -ls | grep -Eq "[0-9]+[.]$name[[:space:]]"; then
  echo "Existing session. See $log"
  exit 0
fi
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
screen -dmS "$name" bash -c '
  exec "$1" -u tools/run_joint_asu_pilot.py --device 0 --shutdown >> "$2" 2>&1
' _ "$py" "$log"
echo "Screen requested. Follow with tail -F $log"
