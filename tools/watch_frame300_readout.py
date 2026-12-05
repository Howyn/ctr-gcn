"""Wait for the running 18-epoch readout job and request shutdown after evaluation."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import SHUTDOWN, verify_report


def verified_readout_results(out):
    train = out / 'train'
    report = out / 'results'
    receipt = json.loads((train / 'completed.json').read_text(encoding='utf-8'))
    result = verify_report(report, receipt)
    if (receipt['epoch'] != 18 or result['scores']['model'] != 'reliable-readout-local'
            or result['mask_policy'] != 'all_copies'
            or result['frame_counts'] != [0, 10, 20, 30, 40, 50]
            or 'source_windows_sha256' not in result):
        raise ValueError('Expected the completed 18-epoch local readout and its matched six-level evaluation.')
    checkpoint = (train / Path(receipt['checkpoint']).name).resolve(strict=True)
    if checkpoint.parent != train.resolve() or digest(checkpoint) != receipt['checkpoint_sha256']:
        raise ValueError('The final checkpoint does not match the saved training receipt.')
    return report / 'summary.csv'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if not sys.platform.startswith('linux'):
        parser.error('Run the watcher in the Linux AutoDL instance.')
    import fcntl

    out = args.out.resolve(strict=True)
    check_shutdown_command(SHUTDOWN)
    with (out / 'run.lock').open('r+') as experiment, (out / 'shutdown_after_eval.lock').open('a') as watcher:
        fcntl.flock(watcher, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f'Armed: waiting for training and evaluation in {out}', flush=True)
        fcntl.flock(experiment, fcntl.LOCK_EX)
        summary = verified_readout_results(out)
        print(f'Verified checkpoint and evaluation: {summary}', flush=True)
        os.sync()
        request_shutdown(SHUTDOWN)


if __name__ == '__main__':
    main()
