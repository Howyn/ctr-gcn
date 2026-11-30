"""Diagnose and ablate the existing NTU60 repair screening run."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

import ntu_reliable_repair as screen
from tools.autodl_shutdown import check_shutdown_command, request_shutdown, required_file


ROOT = Path(__file__).resolve().parent
OUT = Path("work_dir/ntu60/xsub/reliable_repair_screen_s1")
CONFIG = Path("config/nturgbd-cross-subject/ctrgcn_mamba_fast128.yaml")
SHUTDOWN = Path("/usr/bin/shutdown")
EPOCHS = 10
SEED = 1


def diagnose():
    from feeders.feeder_ntu import Feeder
    from tools.evaluate_occlusion import make_joint_masks

    split = json.loads(required_file(OUT / "split.json").read_text(encoding="utf-8"))
    identity = split["identity"]
    if (identity["epochs"], identity["seed"]) != (EPOCHS, SEED):
        raise ValueError("Expected the completed 10-epoch, seed-1 screening run.")
    args = SimpleNamespace(**identity, config=CONFIG, data=None, val_indices=None)
    config, data, signature = screen.config_for(args)
    labels = screen.load_training_labels(data)
    training, validation, mode = screen.choose_validation(args, labels)
    if (split["validation_indices"] != validation.tolist() or split["validation_count"] != len(validation)
            or split["train_count"] != len(training) or split["mode"] != mode
            or screen.trial_identity(args, config, signature, validation) != identity):
        raise ValueError("The saved screening split, data or source code does not match.")

    screen.init_torch()
    torch = screen.torch
    if not torch.cuda.is_available():
        raise RuntimeError("Use the screening run's CUDA AutoDL environment.")
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda", 0)

    # Match the screening validation transform while loading only official training data.
    feeder_args = {**config["train_feeder_args"], "random_rot": False,
                   "p_interval": config["test_feeder_args"]["p_interval"]}
    dataset = Feeder(**feeder_args)
    if not np.array_equal(np.asarray(dataset.label), labels):
        raise ValueError("Feeder training samples are out of order.")
    masks = make_joint_masks(len(labels), rate=0.2, seed=args.mask_seed).astype(np.int64)
    rows = []
    for variant, controls in (("a", ("a", "interp")), ("bc", ("bc", "bc_off"))):
        base, refiner, neighbors = screen.make_model(config, variant, device)
        checkpoint = required_file(OUT / variant / "last.pt")
        state = screen.restore_trained(checkpoint, base, refiner, identity, variant)
        if state["epoch"] != EPOCHS:
            raise ValueError(f"Expected epoch {EPOCHS} in {checkpoint}.")
        del state
        for control in controls:
            metrics = screen.evaluate(base, refiner if control == variant else None, neighbors, control,
                                      dataset, validation, args, device, masks, screen.TRIAL_CONDITIONS)
            row = screen.checkpoint_row(control, EPOCHS, metrics)
            rows.append(row)
            print(json.dumps(row), flush=True)
        del base, refiner, neighbors
    table = OUT / "validation_diagnostic.csv"
    screen.write_csv(table, rows)
    print(f"Saved epoch-{EPOCHS} diagnostics: {table}", flush=True)


def verify_ablations():
    with required_file(OUT / "validation.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 5 or {row["model"] for row in rows} != {"teacher", "a", "b", "c", "bc"}:
        raise ValueError("The validation table must include Teacher, A, B, C and BC.")

    final_rows = []
    for variant in ("a", "b", "c", "bc"):
        run = OUT / variant
        complete = json.loads(required_file(run / "complete.json").read_text(encoding="utf-8"))
        history = json.loads(required_file(run / "history.json").read_text(encoding="utf-8"))
        if (complete["variant"] != variant or complete["epochs"] != EPOCHS
                or [record["epoch"] for record in history] != list(range(1, EPOCHS + 1))):
            raise ValueError(f"Incomplete training history: {run}")
        for name in ("best.pt", "last.pt"):
            required_file(run / name)
        final_rows.append(screen.checkpoint_row(variant, EPOCHS, {
            condition: history[-1][condition] for condition in screen.TRIAL_CONDITIONS
        }))
    table = OUT / "ablation_epoch10.csv"
    screen.write_csv(table, final_rows)
    print(f"Ablation results verified: {table}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("diagnose", "run"))
    parser.add_argument("--shutdown", action="store_true", help="shut down after a verified run")
    args = parser.parse_args()
    if args.shutdown and args.action != "run":
        parser.error("--shutdown requires run.")
    os.chdir(ROOT)
    if args.action == "diagnose":
        diagnose()
        return

    required_file(OUT / "split.json")
    with (OUT / "autodl-workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.shutdown:
            check_shutdown_command(SHUTDOWN)
        python = [sys.executable, "-u"]
        subprocess.run([*python, __file__, "diagnose"], check=True)
        subprocess.run([*python, "ntu_reliable_repair.py", "train", "--repo", str(ROOT), "--out", str(OUT),
                        "--epochs", str(EPOCHS), "--seed", str(SEED), "--variants", "b", "c", "--resume"],
                       check=True)
        verify_ablations()
        if args.shutdown:
            print("Requesting AutoDL shutdown after syncing results.", flush=True)
            os.sync()
            request_shutdown(SHUTDOWN)


if __name__ == "__main__":
    main()
