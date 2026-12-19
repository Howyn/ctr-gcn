#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/ctr-gcn
name=frame300_paper_controls
py=/root/autodl-tmp/venv-ctr-infer/bin/python
log=logs/$name.log
if (( $# > 1 )) || [[ $# == 1 && "$1" != --shutdown ]]; then
  echo "Usage: bash tools/start_frame300_paper_controls.sh [--shutdown]" >&2
  exit 2
fi
if [[ -f work_dir/${name}_both.json ]]; then
  echo "Already completed. No new work or shutdown."
  exit 0
fi
command -v screen >/dev/null
if screen -ls | grep -Eq "[0-9]+[.]$name[[:space:]]"; then
  echo "Already running. Follow with tail -F $log"
  exit 0
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -c 'import sys, torch, mamba_ssm, causal_conv1d, yaml
if not torch.cuda.is_available(): sys.exit("Start AutoDL with a GPU.")
print(torch.cuda.get_device_name(0))'
for f in data/ntu/NTU60_CS.npz data/ntu120/NTU120_CSub_frame300.npz \
  work_dir/{ntu60/xsub,ntu120/xset}/frame300_parallel30/{suite.json,summary.csv,comparison.csv,windows.npz,gap_repair/weights.pt,visible_evidence/weights.pt}; do
  [[ -s "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
mkdir -p logs
screen -dmS "$name" bash -c '
  py=$1
  log=$2
  shift 2
  exec "$py" -u tools/run_frame300_paper_controls.py --device 0 "$@" >> "$log" 2>&1
' _ "$py" "$log" "$@"
echo "Submitted $name ${1:-without shutdown}. Follow with tail -F $log"
