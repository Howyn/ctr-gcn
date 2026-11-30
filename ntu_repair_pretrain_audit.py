"""Audit the existing A and B checkpoints on the held-out NTU60 training split."""

import argparse
import fcntl
import os
from time import monotonic

import numpy as np

import ntu_reliable_repair as screen
from ntu_repair_followup import EPOCHS, OUT, ROOT, SEED, SHUTDOWN, completed_history, load_validation
from tools.autodl_shutdown import check_shutdown_command, request_shutdown, required_file


MODES = ("a", "a_fixed", "a_neighbor_mean", "b_off", "b_fixed", "b")
SUPPORT_FIELDS = ("target_count", "temporal_pct", "visible_neighbor_pct", "supported_pct",
                  "mean_weighted_neighbors", "zero_error", "fixed_error", "learned_error")


def mask_cases(count, frames, seed):
    from tools.evaluate_occlusion import make_joint_masks

    random_joints = {k: make_joint_masks(count, rate=k / 25, seed=seed) for k in (3, 5, 8)}
    short = max(1, round(frames * 0.2))
    medium = max(1, round(frames * 0.4))
    short_starts = np.random.default_rng(seed + 2).integers(0, frames - short + 1, size=count)
    cases = {
        "burst20": (random_joints[5], short, (frames - short) // 2),
        "burst20_shifted": (random_joints[5], short, short_starts),
        "burst40": (random_joints[5], medium, (frames - medium) // 2),
        "random12": (random_joints[3], frames, 0),
        "random20": (random_joints[5], frames, 0),
        "random20_alt": (make_joint_masks(count, rate=0.2, seed=seed + 1), frames, 0),
        "random32": (random_joints[8], frames, 0),
    }
    for arm in ("left_arm", "right_arm"):
        # Use the existing six-joint group and omit its terminal thumb for the matched five-joint case.
        arm_joints = np.array(screen.PARTS[arm]) - 1
        for k in (5, 6):
            cases[f"{arm}_{k}"] = (np.broadcast_to(arm_joints[:k], (count, k)), frames, 0)
    return cases


def build_mask(ids, frames, case):
    joints, length, starts = case
    if isinstance(starts, np.ndarray):
        starts = starts[ids]
    starts = np.asarray(starts)[..., None]
    time = np.arange(frames)
    active_frames = (time >= starts) & (time < starts + length)
    active_joints = np.zeros((len(ids), 25), dtype=bool)
    active_joints[np.arange(len(ids))[:, None], joints[ids]] = True
    return active_frames[..., None] & active_joints[:, None, :]


def repair_inputs(inputs, mask, neighbors, refiner, interpolate):
    torch = screen.torch
    masked, missing = screen.model_input(inputs, mask)
    x, prior, supported, temporal, degree = screen.repair_prior(masked.float(), missing, neighbors)
    fixed = torch.where(supported[..., None], prior, x).permute(0, 4, 3, 2, 1).contiguous()
    # The existing fallback shrinks the spatial mean by 0.25. Audit the unshrunk mean too.
    neighbor_mean = torch.where(temporal[..., None], prior, 4 * prior)
    neighbor_mean = torch.where(supported[..., None], neighbor_mean, x).permute(0, 4, 3, 2, 1).contiguous()
    learned, _ = screen.apply_repair(masked, missing, neighbors, refiner)
    views = [masked, fixed, neighbor_mean, masked, fixed, learned]
    if interpolate:
        interp = torch.where((supported & temporal)[..., None], prior, x)
        views.append(interp.permute(0, 4, 3, 2, 1).contiguous())

    # Use original coordinates only after preparing model inputs, to score originally observed targets.
    target = missing & inputs.ne(0).any(dim=1)
    ordered = target.permute(0, 3, 2, 1)
    errors = [((view - inputs).norm(dim=1) * target).sum() for view in (masked, fixed, learned)]
    support = torch.stack((target.sum(), (temporal & ordered).sum(), ((degree > 0) & ordered).sum(),
                           (supported & ordered).sum(), (degree * ordered).sum(), *errors))
    return views, support


def add_hits(hits, name, modes, logits, labels):
    scores = logits.float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite logits in {name}.")
    order = scores.argsort(axis=-1)[..., -5:]
    correct = order == labels[None, :, None]
    for i, mode in enumerate(modes):
        hits[name, mode] += (correct[i, :, -1].sum(), correct[i].any(axis=-1).sum())


def write_reports(hits, support, count, cases, identity):
    metrics = [{"condition": condition, "model": mode, "count": count,
                "top1": 100 * top1 / count, "top5": 100 * top5 / count}
               for (condition, mode), (top1, top5) in hits.items()]
    if any(not 0 <= row["top1"] <= row["top5"] <= 100 for row in metrics):
        raise ValueError("Invalid Top-1 or Top-5 counts.")
    summary = []
    for name in ("clean", *cases):
        top1 = {f"{mode}_top1": 100 * hits[name, mode][0] / count if (name, mode) in hits else ""
                for mode in (*MODES, "a_interp")}
        if name == "clean":
            # Prediction-equivalent clean controls reuse the corresponding backbone result.
            for mode in ("a_fixed", "a_neighbor_mean", "a_interp", "b_off", "b_fixed"):
                top1[f"{mode}_top1"] = top1[f"{mode[0]}_top1"]
            target_count, values = 0, ()
        else:
            target_count, *values = support[name]
            if not target_count or not np.isfinite(values).all():
                raise ValueError(f"Invalid support values for {name}.")
        stats = {"target_count": int(target_count)}
        stats.update({key: (values[i] * (100 if i < 3 else 1) / target_count) if target_count else ""
                      for i, key in enumerate(SUPPORT_FIELDS[1:])})
        summary.append({"condition": name, **top1,
                        "b_minus_a_pp": top1["b_top1"] - top1["a_top1"],
                        "b_minus_a_fixed_pp": top1["b_top1"] - top1["a_fixed_top1"],
                        "b_minus_a_neighbor_mean_pp": top1["b_top1"] - top1["a_neighbor_mean_top1"],
                        "b_minus_b_off_pp": top1["b_top1"] - top1["b_off_top1"],
                        "b_minus_b_fixed_pp": top1["b_top1"] - top1["b_fixed_top1"], **stats})

    screen.write_csv(OUT / "pretrain_audit_metrics.csv", metrics)
    screen.write_csv(OUT / "pretrain_audit_summary.csv", summary)
    screen.write_json(OUT / "pretrain_audit_protocol.json", {
        "seed": SEED, "epoch": EPOCHS, "validation_count": count,
        "validation_hash": identity["val_hash"], "mask_seed": identity["mask_seed"],
        "conditions": {name: {"joints": joints.shape[1], "frames": length}
                       for name, (joints, length, _) in cases.items()},
        "coordinate_error_units": "normalized skeleton coordinates",
        "scored_targets": "originally observed joint frames hidden by the synthetic mask",
    })
    for name in ("metrics.csv", "summary.csv", "protocol.json"):
        required_file(OUT / f"pretrain_audit_{name}")
    print(f"Audit verified: {OUT / 'pretrain_audit_summary.csv'}", flush=True)


def audit():
    for variant in ("a", "b"):
        completed_history(OUT, variant)
    identity, args, config, dataset, validation, device = load_validation(OUT, SEED)
    torch = screen.torch
    a, _, a_graph = screen.make_model(config, "a", device)
    b, refiner, graph = screen.make_model(config, "b", device)
    if not torch.equal(a_graph, graph):
        raise ValueError("The A and B skeleton graphs differ.")
    for name, base, repair in (("a", a, None), ("b", b, refiner)):
        path = OUT / name / "last.pt"
        if screen.restore_trained(path, base, repair, identity, name)["epoch"] != EPOCHS:
            raise ValueError(f"Expected epoch {EPOCHS} in {path}.")
        base.eval()
    refiner.eval()

    frames = config["test_feeder_args"]["window_size"]
    cases = mask_cases(len(dataset), frames, args.mask_seed)
    modes = {name: (*MODES, "a_interp") if name.startswith("burst") else MODES for name in cases}
    hits = {(name, mode): np.zeros(2, dtype=np.int64) for name, group in modes.items() for mode in group}
    hits.update({("clean", mode): np.zeros(2, dtype=np.int64) for mode in ("a", "b")})
    support = {name: torch.zeros(len(SUPPORT_FIELDS), dtype=torch.float64, device=device) for name in cases}
    loader = screen.make_loader(dataset, validation, args, args.mask_seed)
    count = 0
    timer = monotonic()
    last_progress = timer
    print(f"Evaluating {len(validation)} clips, {len(hits)} model/condition combinations, "
          f"{len(loader)} batches.", flush=True)
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, 1):
            inputs, labels, ids = screen.batch_on_gpu(batch, device)
            ids, labels = np.asarray(ids), labels.cpu().numpy()
            if inputs.shape[2] != frames:
                raise ValueError("Unexpected validation clip length.")
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                clean = torch.stack((a(inputs), b(inputs)))
            add_hits(hits, "clean", ("a", "b"), clean, labels)
            for name, case in cases.items():
                group = modes[name]
                views, evidence = repair_inputs(inputs, build_mask(ids, frames, case), graph, refiner,
                                               interpolate="a_interp" in group)
                support[name] += evidence
                with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                    scores = torch.stack([
                        (a if mode.startswith("a") else b)(view)
                        for mode, view in zip(group, views, strict=True)
                    ])
                add_hits(hits, name, group, scores, labels)
            count += len(labels)
            now = monotonic()
            if batch_number == 1:
                timer = now
            if batch_number in (1, 3, len(loader)) or now - last_progress >= 30:
                remaining = (now - timer) / max(1, batch_number - 1) * (len(loader) - batch_number) / 60
                eta = "warming up" if batch_number == 1 else f"ETA {remaining:.1f} min"
                print(f"Audit {batch_number}/{len(loader)} batches, {count}/{len(validation)} clips, {eta}", flush=True)
                last_progress = now
    if count != len(validation):
        raise ValueError(f"Expected {len(validation)} evaluation samples, got {count}.")
    write_reports(hits, {name: values.cpu().tolist() for name, values in support.items()}, count, cases, identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shutdown", action="store_true", help="power off AutoDL after the audit is verified")
    args = parser.parse_args()
    os.chdir(ROOT)
    required_file(OUT / "split.json")
    with (OUT / "autodl-workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.shutdown:
            check_shutdown_command(SHUTDOWN)
        audit()
        if args.shutdown:
            print("Requesting AutoDL shutdown after syncing results.", flush=True)
            os.sync()
            request_shutdown(SHUTDOWN)


if __name__ == "__main__":
    main()
