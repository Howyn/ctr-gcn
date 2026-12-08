"""Train three matched NTU60 models for eight epochs and evaluate saved windows."""

import argparse
from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.autodl_shutdown import check_shutdown_command, digest, request_shutdown
from tools.run_frame300_baseline import (
    CTRGCN_24, DEFAULT_OUT, SHUTDOWN, evaluate, json_write, load_completed_evaluation,
    read_config, smoke, train, verify_all_copies_report, verify_report,
)
from tools.run_frame_occlusion import write_csv


MODELS = ('ctrgcn', 'parallel_mamba', 'reliable_readout')
FRAME_COUNTS = (0, 30, 50)
EPOCHS = 8
BATCH_SIZE = 32
TRAIN_TIMEOUT = 3600


def suite_config(args, variant):
    settings = SimpleNamespace(out=args.out / variant, data=args.data, device=args.device,
                               batch_size=BATCH_SIZE, preset=CTRGCN_24)
    config = read_config(settings)
    config.update(num_epoch=EPOCHS, warm_up_epoch=1, step=[5, 7])
    if variant != 'ctrgcn':
        config['model'] = 'model.ctrgcn_mamba_parallel.Model'
        config['model_args']['use_reliability'] = variant == 'reliable_readout'
    return config


def run(args):
    if args.shutdown:
        check_shutdown_command(SHUTDOWN)

    print(f'Verifying NTU60 and the fixed reference windows in {args.reference_run}.', flush=True)
    data_sha256 = digest(args.data, show_progress=True)
    source = SimpleNamespace(out=args.reference_run, data=args.data, device=args.device, batch_size=None)
    reference_config, receipt, _, _ = load_completed_evaluation(source, data_sha256=data_sha256)
    reference_report = args.reference_run / 'results'
    reference = verify_all_copies_report(reference_report, receipt)
    if (reference_config['model'] != 'model.ctrgcn.Model' or receipt['epoch'] != 24
            or reference['scores']['model'] != CTRGCN_24):
        raise ValueError('Expected the saved matched 24-epoch CTR-GCN as the window reference.')
    windows = reference_report / 'windows.npz'
    windows_sha256 = reference['artifacts']['windows.npz']
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()

    # Preflight each new model before putting any full training on the queue.
    configs = {variant: suite_config(args, variant) for variant in MODELS}
    for variant, config in configs.items():
        work = Path(config['work_dir'])
        if (work / 'completed.json').is_file():
            continue
        if work.exists():
            raise RuntimeError(f'Incomplete training found at {work}. Preserve it separately before retrying.')
        print(f'CUDA preflight: {variant}, batch size {BATCH_SIZE}.', flush=True)
        subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                        '--smoke-model', variant, '--device', str(args.device)], cwd=ROOT, check=True)

    reports = {}
    for variant, config in configs.items():
        stage = args.out / variant
        stage.mkdir(exist_ok=True)
        print(f'Running {variant}: {EPOCHS} epochs from scratch, then evaluation {FRAME_COUNTS}.', flush=True)
        try:
            trained = train(config, data_sha256, revision, preset=variant, run_smoke=False, timeout=TRAIN_TIMEOUT)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f'{variant} exceeded the one-hour training budget. See {stage / "train"}.') from error
        report_path = stage / 'results'
        if not report_path.exists():
            evaluate(config, trained, report_path, preset=variant, mask_all_copies=True, reference_windows=windows,
                     frame_counts=FRAME_COUNTS, model_name=variant)
        report = verify_report(report_path, trained)
        if (report['source_windows_sha256'] != windows_sha256 or report['mask_policy'] != 'all_copies'
                or tuple(report['frame_counts']) != FRAME_COUNTS or report['mask_seeds'] != reference['mask_seeds']
                or report['scores']['model'] != variant or report['samples'] != reference['samples']):
            raise ValueError(f'Mismatched evaluation provenance for {variant}: {report_path}')
        reports[variant] = report

    rows = []
    for frames in FRAME_COUNTS:
        key = f'frames_{frames}'
        pure, mamba, reliable = (reports[variant]['scores'][key] for variant in MODELS)
        rows.append(dict(frames=frames, ctrgcn_top1=pure, mamba_top1=mamba, reliable_top1=reliable,
                         mamba_vs_ctrgcn_pp=mamba - pure, reliable_vs_mamba_pp=reliable - mamba))
    comparison = args.out / 'comparison.csv'
    write_csv(comparison, rows)
    json_write(args.out / 'suite.json', dict(
        git_commit=revision, epoch=EPOCHS, batch_size=BATCH_SIZE, data_sha256=data_sha256,
        source_windows_sha256=windows_sha256, reference_run=str(args.reference_run), frame_counts=FRAME_COUNTS,
        comparison_sha256=digest(comparison), models=reports))
    print(f'All three checkpoints and results verified. Comparison: {comparison}', flush=True)
    for row in rows:
        print(f'{row["frames"]} frames: CTR-GCN {row["ctrgcn_top1"]:.3f}%, Mamba {row["mamba_top1"]:.3f}%, '
              f'reliable {row["reliable_top1"]:.3f}%.', flush=True)
    if args.shutdown:
        os.sync()
        print('Results saved. Requesting AutoDL shutdown.', flush=True)
        request_shutdown(SHUTDOWN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ntu/NTU60_CS.npz')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT.parent / 'frame300_parallel8')
    parser.add_argument('--reference-run', type=Path, default=DEFAULT_OUT.with_name('ctrgcn_frame300_clean24'))
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--shutdown', action='store_true')
    parser.add_argument('--smoke-model', choices=MODELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not sys.platform.startswith('linux'):
        parser.error('Run this experiment in the Linux CUDA environment.')
    if args.device < 0:
        parser.error('Device must be nonnegative.')
    if args.smoke_model:
        smoke(suite_config(args, args.smoke_model))
        return

    args.data = args.data.resolve(strict=True)
    args.reference_run = args.reference_run.resolve(strict=True)
    args.out = args.out.resolve()
    if args.out == args.reference_run or args.reference_run in args.out.parents:
        parser.error('Use an output directory outside the saved reference run.')
    args.out.mkdir(parents=True, exist_ok=True)

    import fcntl

    with (args.out / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f'An experiment already holds the run lock in {args.out}\n')
        run(args)


if __name__ == '__main__':
    main()
