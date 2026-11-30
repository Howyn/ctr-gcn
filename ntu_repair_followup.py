"""Diagnose, ablate, and replicate the NTU60 repair screening run."""

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from statistics import mean, stdev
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
PRIOR_CONDITIONS = (*screen.TRIAL_CONDITIONS, "left_arm", "right_arm")


def run_dir(seed):
    return OUT if seed == SEED else OUT.with_name(f"reliable_repair_screen_s{seed}")


def load_validation(out, seed):
    from feeders.feeder_ntu import Feeder

    split = json.loads(required_file(out / "split.json").read_text(encoding="utf-8"))
    identity = split["identity"]
    if (identity["epochs"], identity["seed"]) != (EPOCHS, seed):
        raise ValueError(f"Expected the completed {EPOCHS}-epoch, seed-{seed} run: {out}")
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
    return identity, args, config, dataset, validation, device


def validation_diagnostics(out, seed, variants, conditions, filename):
    from tools.evaluate_occlusion import make_joint_masks

    identity, args, config, dataset, validation, device = load_validation(out, seed)
    masks = make_joint_masks(len(dataset), rate=0.2, seed=args.mask_seed).astype(np.int64)
    rows = []
    for variant, controls in variants:
        base, refiner, neighbors = screen.make_model(config, variant, device)
        checkpoint = required_file(out / variant / "last.pt")
        state = screen.restore_trained(checkpoint, base, refiner, identity, variant)
        if state["epoch"] != EPOCHS:
            raise ValueError(f"Expected epoch {EPOCHS} in {checkpoint}.")
        del state
        for label, evaluation_mode, learned_repair in controls:
            print(f"Evaluating {label} from seed {seed}, epoch {EPOCHS}", flush=True)
            metrics = screen.evaluate(base, refiner if learned_repair else None, neighbors, evaluation_mode,
                                      dataset, validation, args, device, masks, conditions)
            row = screen.checkpoint_row(label, EPOCHS, metrics)
            rows.append(row)
            print(json.dumps(row), flush=True)
        del base, refiner, neighbors
    table = out / filename
    screen.write_csv(table, rows)
    print(f"Saved epoch-{EPOCHS} diagnostics: {table}", flush=True)


def diagnose():
    variants = (
        ("a", (("a", "a", False), ("interp", "interp", False))),
        ("bc", (("bc", "bc", True), ("bc_off", "bc_off", False))),
    )
    validation_diagnostics(OUT, SEED, variants, screen.TRIAL_CONDITIONS, "validation_diagnostic.csv")


def completed_history(out, variant):
    run = out / variant
    complete = json.loads(required_file(run / "complete.json").read_text(encoding="utf-8"))
    history = json.loads(required_file(run / "history.json").read_text(encoding="utf-8"))
    if (complete["variant"] != variant or complete["epochs"] != EPOCHS
            or [record["epoch"] for record in history] != list(range(1, EPOCHS + 1))):
        raise ValueError(f"Incomplete training history: {run}")
    for name in ("best.pt", "last.pt"):
        required_file(run / name)
    return history


def history_row(variant, record):
    return screen.checkpoint_row(variant, record["epoch"], {
        condition: record[condition] for condition in screen.TRIAL_CONDITIONS
    })


def verify_ablations():
    with required_file(OUT / "validation.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 5 or {row["model"] for row in rows} != {"teacher", "a", "b", "c", "bc"}:
        raise ValueError("The validation table must include Teacher, A, B, C and BC.")

    final_rows = [history_row(variant, completed_history(OUT, variant)[-1])
                  for variant in ("a", "b", "c", "bc")]
    table = OUT / "ablation_epoch10.csv"
    screen.write_csv(table, final_rows)
    print(f"Ablation results verified: {table}", flush=True)


def diagnose_prior(seed):
    out = run_dir(seed)
    recent = [history_row(variant, record) for variant in ("a", "b")
              for record in completed_history(out, variant)[-3:]]
    # Evaluation mode b with no refiner applies the full fixed time-and-space prior.
    variants = (
        ("a", (("a", "a", False), ("a_fixed", "b", False))),
        ("b", (("b_fixed", "b", False), ("b", "b", True))),
    )
    validation_diagnostics(out, seed, variants, PRIOR_CONDITIONS, "repair_prior_diagnostic.csv")
    screen.write_csv(out / "repair_prior_epochs8_10.csv", recent)


def train_variants(out, seed, variants):
    subprocess.run([sys.executable, "-u", "ntu_reliable_repair.py", "train", "--repo", str(ROOT),
                    "--out", str(out), "--epochs", str(EPOCHS), "--seed", str(seed),
                    "--variants", *variants, "--resume"], check=True)


def read_prior_results(out):
    table = required_file(out / "repair_prior_diagnostic.csv")
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    results = {row["model"]: row for row in rows}
    if len(rows) != 4 or set(results) != {"a", "a_fixed", "b_fixed", "b"}:
        raise ValueError(f"Incomplete fixed-fill comparison: {table}")
    if any(int(row["selected_epoch"]) != EPOCHS
           or any(not 0 <= float(row[f"{condition}_top1"]) <= 100 for condition in PRIOR_CONDITIONS)
           for row in rows):
        raise ValueError(f"Invalid fixed-fill metrics or checkpoint epoch: {table}")
    return results


def replicate():
    baseline = json.loads(required_file(OUT / "split.json").read_text(encoding="utf-8"))
    results = [read_prior_results(OUT)]
    for seed in (2, 3):
        out = run_dir(seed)
        print(f"Replicating A and B with seed {seed}: {out}", flush=True)
        train_variants(out, seed, ("a", "b"))
        split = json.loads(required_file(out / "split.json").read_text(encoding="utf-8"))
        expected = {**baseline, "identity": {**baseline["identity"], "seed": seed}}
        if split != expected:
            raise ValueError(f"Expected only the training seed to differ: {out}")
        subprocess.run([sys.executable, "-u", __file__, "prior", "--seed", str(seed)], check=True)
        results.append(read_prior_results(out))

    summary = []
    for baseline_model in ("a", "a_fixed", "b_fixed"):
        for condition in PRIOR_CONDITIONS:
            metric = f"{condition}_top1"
            gains = [float(rows["b"][metric]) - float(rows[baseline_model][metric]) for rows in results]
            summary.append({"comparison": f"b_minus_{baseline_model}", "condition": condition,
                            "seed1_pp": gains[0], "seed2_pp": gains[1], "seed3_pp": gains[2],
                            "mean_pp": mean(gains), "sample_sd_pp": stdev(gains)})
    table = OUT / "repair_prior_seed_summary.csv"
    screen.write_csv(table, summary)
    print(f"Replications verified: {table}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("diagnose", "run", "prior", "replicate"))
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), default=SEED, help="checkpoint seed for prior")
    parser.add_argument("--shutdown", action="store_true", help="shut down after a verified run")
    args = parser.parse_args()
    if args.shutdown and args.action not in ("run", "replicate"):
        parser.error("--shutdown requires run or replicate.")
    if args.seed != SEED and args.action != "prior":
        parser.error("--seed applies only to prior.")
    os.chdir(ROOT)
    if args.action == "diagnose":
        diagnose()
        return
    if args.action == "prior":
        diagnose_prior(args.seed)
        return

    required_file(OUT / "split.json")
    with (OUT / "autodl-workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.shutdown:
            check_shutdown_command(SHUTDOWN)
        if args.action == "run":
            subprocess.run([sys.executable, "-u", __file__, "diagnose"], check=True)
            train_variants(OUT, SEED, ("b", "c"))
            verify_ablations()
        else:
            replicate()
        if args.shutdown:
            print("Requesting AutoDL shutdown after syncing results.", flush=True)
            os.sync()
            request_shutdown(SHUTDOWN)


if __name__ == "__main__":
    main()
