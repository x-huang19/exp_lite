"""Matched self-slot and same-frame report heads on frozen line queries."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from scripts import direct_line_query_control as control
from scripts import direct_line_query_ranking as ranking
from scripts import direct_line_query_switch as switch
from scripts.single_band_scale_train import BATCH, checkpoint, gpu_utilization, publish_json
from src.model.direct_line_query import readout, report_bce_by_view
from src.model.direct_line_report_context import SameFrameReportResidual, sample_decoder

ARMS = ("self", "frame")
START = "d9476ed108ebd60990a3ac1da44a580f18eed313c153523e4cdd1e6828bf5c76"
CAP = 28002
PROTECTED = dict(near_synthetic=64, isolated=8100, doubles=73700)
EPOCHS = 8


def lock_validation(args, protocol):
    split = args.data / "data/validation"
    assert ranking.sha(split / "manifest.json") == protocol["validation"]
    records = ranking.read(split / "manifest.json")
    keys = [r["key"] for r in records]
    assert len(keys) == len(set(keys)) == 4640
    return split, records, keys


def audited_hits(split, records, hz, keep, scored):
    hits = {key: set() for key in (*PROTECTED, "near_real")}
    n_double = 0
    recordings = {}
    for i, record in enumerate(records):
        row = scored[i]
        key = record["key"]
        assert key == row["key"]
        known = not control.frame.trial_is_unknown(record)
        size = record["request"]["line_count"]
        if known and size == 2:
            sample = control.baseline.label(split, record)
            both, matched = switch.double_hit_frames(sample, hz[i], keep[i])
            n_double += int(both.sum())
            hits["doubles"].update((key, int(t)) for t in matched)
        if record["request"]["group"] == "natural":
            group = "near_" + record["background"]
            if group == "near_real":
                recordings[key] = record["recording"]["path"]
        elif known and size == 1:
            group = "isolated"
        else:
            continue
        before = len(hits[group])
        hits[group].update((key, int(t), 0) for t in row["protected_frames"])
        assert len(hits[group]) - before == len(row["protected_frames"])
    assert n_double == 113445
    return hits, recordings


def freeze(args):
    protocol = ranking.read(args.ranking / "protocol.json")
    split, records, keys = lock_validation(args, protocol)
    reference = args.ranking / "ranking"
    head = reference / "step-10176.pt"
    assert ranking.sha(head) == START == head.with_suffix(".pt.sha256").read_text().strip()
    assert START == ranking.sha(args.reference_archive / "step-10176/ranking.pt")
    for file in ("result.json", "readout.json"):
        assert ranking.sha(reference / file) == ranking.sha(args.reference_archive / "validation/ranking" / file)
    result, hz, keep, rows = switch.checked_query(reference, keys, protocol["validation"])
    assert result["head"] == START and result["budget"] == CAP
    assert result["b"]["scores"]["overall"]["duplicates"] == 21090
    hits, _ = audited_hits(split, records, hz, keep, rows)
    assert {k: len(hits[k]) for k in PROTECTED} == PROTECTED and not hits["near_real"]
    ranking.publish_json(args.out / "protection.json", dict(
        head=START, threshold=result["threshold"], manifest=protocol["validation"],
        readout=result["readout_sha256"], row_sha256=ranking.sha(reference / "direct-rows.json"),
        prior_protocol=ranking.sha(args.ranking / "protocol.json"), reference_duplicates=21090,
        hits={k: sorted(hits[k]) for k in PROTECTED},
    ))
    print("Locked", PROTECTED, "reference duplicates", 21090, flush=True)


def load_start(args, protocol):
    detector, model = ranking.load_model(args, protocol)
    ckpt = torch.load(args.ranking / "ranking/step-10176.pt", map_location="cpu")
    assert ckpt["identity"]["protocol"] == ranking.sha(args.ranking / "protocol.json")
    assert ckpt["update"] == 10176
    assert ckpt["stream"] == ranking.read(args.ranking / "training.json")["actual_order"]
    point = torch.nn.Linear(96, 1).cuda().eval().requires_grad_(False)
    point.load_state_dict(ckpt["weights"])
    return detector, model, point


def heads(channels):
    torch.manual_seed(42)
    own = SameFrameReportResidual(channels, same_frame=False).cuda()
    peer = deepcopy(own)
    peer.same_frame = True
    return dict(zip(ARMS, (own, peer)))


@torch.inference_mode()
def features_from(detector, model, mixture):
    with torch.autocast("cuda", dtype=torch.float16):
        decoded = detector(mixture, return_features=True)["decoder_features"]
        output = model(decoded, return_report_features=True)
    hz, _, state = readout(output)
    return output, hz, state, sample_decoder(decoded, hz)


def report(head, point, features, hz, local):
    with torch.autocast("cuda", dtype=torch.float16):
        return ranking.arm_logits(point, features) + head(features, hz, local)


@torch.inference_mode()
def probe(args, split, records, detector, model, point):
    reference = args.ranking / "ranking"
    files = [split / r["views"][0]["file"] for r in records[:BATCH]]
    assert all(ranking.sha(f) == r["views"][0]["sha256"] for f, r in zip(files, records))
    mixture = torch.from_numpy(np.stack([control.frame.load_arrays(f, ("mixture",))[0] for f in files])).cuda()
    out, hz, state, local = features_from(detector, model, mixture)
    latent = out["report_features"]
    arms = heads(local.shape[-1])
    with np.load(reference / "readout.npz", allow_pickle=False) as saved:
        assert np.array_equal(hz.cpu().numpy(), saved["hz"][:BATCH])
        assert np.array_equal(state.cpu().numpy(), saved["state"][:BATCH])
        for head in arms.values():
            prob = report(head, point, latent, hz, local).sigmoid().cpu().numpy()
            assert np.array_equal(prob, saved["prob"][:BATCH])
    # Exercise patch interpolation and both boundaries with a known linear spectrum.
    toy = torch.arange(256, device="cuda", dtype=torch.float16).reshape(1, 1, 1, 256)
    coords = torch.tensor([[[29.75], [30.25], [284.5], [286.]]], device="cuda")
    assert sample_decoder(toy, coords).flatten().tolist() == [0., .25, 254.5, 255.]
    for head in arms.values():
        head.output.weight[0, 32:] = torch.linspace(-.4, .4, 32, device="cuda")
    delta = latent.clone()
    delta[0, 1, 77] += 2.
    differences = {}
    for arm, head in arms.items():
        first = report(head, point, latent, hz, local)
        second = report(head, point, delta, hz, local)
        assert torch.equal(first[1:], second[1:])
        mask = torch.arange(first.shape[-1], device="cuda") != 77
        assert torch.equal(first[0, :, mask], second[0, :, mask])
        differences[arm] = float((first - second)[0, 0, 77].abs())
    assert differences["self"] == 0 and differences["frame"] > 0
    counts = {arm: sum(p.numel() for p in head.parameters()) for arm, head in arms.items()}
    assert counts["self"] == counts["frame"]
    ranking.publish_json(args.out / "initial-check.json", dict(
        keys=[r["key"] for r in records[:BATCH]], scores_bitwise=True, centers_bitwise=True,
        states_bitwise=True, interpolation=True, other_slot_delta=differences, parameters=counts,
        other_frames_and_views_unchanged=True, channels=local.shape[-1],
    ))
    print("Zero-residual readout, interpolation and slot isolation verified", counts, differences, flush=True)


@torch.inference_mode()
def prepare(args, protocol, ds, detector, model, point):
    split, records, _ = lock_validation(args, protocol)
    probe(args, split, records, detector, model, point)
    old = args.ranking / "features"
    receipt = ranking.read(old / "receipt.json")
    assert receipt["source"] == ranking.B_HEAD and receipt["protocol"] == ranking.sha(args.ranking / "protocol.json")
    for name in ("feature.npy", "masks.npy"):
        assert ranking.sha(old / name) == receipt["files"][name]
    latent = np.load(old / "feature.npy", mmap_mode="r")
    mask = np.load(old / "masks.npy", mmap_mode="r")
    views = protocol["unique"]
    assert len(latent) == len(mask) == len(views) == 17932
    channels = ranking.read(args.out / "initial-check.json")["channels"]
    centers = np.lib.format.open_memmap(args.out / "centers.npy", mode="w+", dtype=np.float32,
                                       shape=latent.shape[:-1])
    local_features = None
    started = monotonic()
    for start in range(0, len(views), BATCH):
        rows = views[start:start + BATCH]
        batch = control.gpu_batch([ranking.get_view(ds, row) for row in rows])
        out, hz, _, local = features_from(detector, model, batch["mixture"])
        if local_features is None:
            local_features = np.lib.format.open_memmap(
                args.out / "local.npy", mode="w+", dtype=local.cpu().numpy().dtype,
                shape=(*latent.shape[:-1], channels))
        take = slice(start, start + len(rows))
        assert np.array_equal(out["report_features"].cpu().numpy(), latent[take]), start
        pos, neg, _, _ = ranking.mask_geometry(out, batch)
        packed = np.packbits(torch.stack((pos, neg), 1).cpu().numpy(), axis=-1)
        assert np.array_equal(packed, mask[take]), start
        centers[take] = hz.cpu().numpy()
        local_features[take] = local.cpu().numpy()
        if start % 2048 == 0:
            print("verified and sampled", take.stop, "/", len(views), flush=True)
    centers.flush()
    local_features.flush()
    local_files = {name: ranking.sha(args.out / name) for name in ("centers.npy", "local.npy")}
    ranking.publish_json(args.out / "input-receipt.json", dict(
        prior=receipt, added=local_files, checked_views=len(views), seconds=monotonic() - started,
        masks_bitwise=True, frozen_features_bitwise=True,
    ))


def fit(args, protocol, point):
    receipt = ranking.read(args.out / "input-receipt.json")
    assert all(ranking.sha(args.out / f) == h for f, h in receipt["added"].items())
    assert receipt["checked_views"] == 17932 and receipt["masks_bitwise"]
    old = args.ranking / "features"
    arrays = [np.load(folder / name, mmap_mode="r") for folder, name in (
        (old, "feature.npy"), (args.out, "centers.npy"), (args.out, "local.npy"), (old, "masks.npy"))]
    arms = heads(arrays[2].shape[-1])
    optim = {arm: torch.optim.AdamW(head.parameters(), lr=1e-4) for arm, head in arms.items()}
    for arm in ARMS:
        (args.out / arm).mkdir()
    identity = dict(start=START, inputs=ranking.sha(args.out / "input-receipt.json"),
                    protocol=receipt["prior"]["protocol"], seed=42, batch=BATCH, lr=1e-4,
                    protection=ranking.sha(args.out / "protection.json"))
    order = protocol["order"]
    per_epoch = len(order) // (EPOCHS * BATCH)
    exposure = hashlib.sha256()
    auxiliary, losses, epochs = 0, [], []
    clocks = dict(feed=0., update=0.)
    start = monotonic()
    for offset in range(0, len(order), BATCH):
        feed_start = monotonic()
        planned = order[offset:offset + BATCH]
        primary, extra = zip(*planned)
        mothers = [i for i, x in enumerate(extra) if x >= 0]
        indices = list(primary) + [extra[i] for i in mothers]
        latent, hz, local = (torch.from_numpy(data[indices]).cuda() for data in arrays[:3])
        pos, neg = torch.from_numpy(np.unpackbits(arrays[3][indices], axis=-1).astype(bool)).cuda().unbind(1)
        clocks["feed"] += monotonic() - feed_start
        update_start = monotonic()
        batch_loss = []
        for arm, head in arms.items():
            logits = report(head, point, latent, hz, local)
            by_view = sum(report_bce_by_view(logits, pos, neg))
            pooled = by_view[:BATCH].clone()
            if mothers:
                pooled[mothers] = (pooled[mothers] + by_view[BATCH:]) / 2
            loss = pooled.mean()
            assert torch.isfinite(loss)
            optim[arm].zero_grad(set_to_none=True)
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in head.parameters())
            optim[arm].step()
            batch_loss.append(float(loss.detach()))
        clocks["update"] += monotonic() - update_start
        exposure.update(np.asarray(planned, dtype="<i4").tobytes())
        auxiliary += len(mothers)
        losses.append(batch_loss)
        step = offset // BATCH + 1
        if step == 1 or step % 200 == 0:
            print(step, "BCE", np.mean(losses[-200:], axis=0).tolist(), "extra", auxiliary,
                  "gpu", gpu_utilization() if step == 1 else None, flush=True)
        if step % per_epoch == 0:
            for arm in ARMS:
                checkpoint(args.out / arm, dict(update=step, weights=arms[arm].state_dict(),
                    optimizer=optim[arm].state_dict(), identity=identity, stream=exposure.hexdigest()))
            epochs.append(dict(step=step, auxiliary=auxiliary, stream=exposure.hexdigest(),
                               bce=np.mean(losses[-per_epoch:], axis=0).tolist(), gpu=gpu_utilization()))
    assert (step, len(order), auxiliary) == (10176, 81408, 376)
    assert exposure.hexdigest() == ranking.read(args.ranking / "training.json")["actual_order"]
    ranking.publish_json(args.out / "training.json", dict(
        identity=identity, arms=ARMS, updates=step, main_views=len(order), auxiliary_views=auxiliary,
        actual_order=exposure.hexdigest(), epochs=epochs, clocks=clocks, seconds=monotonic() - start,
        view_s=(len(order) + auxiliary) / (monotonic() - start),
        peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    ))


@torch.inference_mode()
def export(args, protocol, detector, model, point):
    training = ranking.read(args.out / "training.json")
    arms = heads(ranking.read(args.out / "initial-check.json")["channels"])
    weights = {}
    for arm, head in arms.items():
        path = args.out / arm / "step-10176.pt"
        weights[arm] = ranking.sha(path)
        assert weights[arm] == path.with_suffix(".pt.sha256").read_text().strip()
        ckpt = torch.load(path, map_location="cpu")
        assert ckpt["identity"] == training["identity"] and ckpt["stream"] == training["actual_order"]
        head.load_state_dict(ckpt["weights"])
        head.eval()
    split, records, keys = lock_validation(args, protocol)
    reference = args.ranking / "ranking"
    receipt = ranking.read(reference / "readout.json")
    lock = ranking.read(args.out / "protection.json")
    assert ranking.sha(reference / "readout.npz") == lock["readout"] == receipt["sha256"]
    assert keys == receipt["keys"]
    with np.load(reference / "readout.npz", allow_pickle=False) as saved:
        hz, p, state = (saved[name] for name in ("hz", "prob", "state"))
    result = {arm: np.empty_like(p) for arm in ARMS}
    for start in range(0, len(keys), BATCH):
        rows = records[start:start + BATCH]
        files = [split / r["views"][0]["file"] for r in rows]
        assert all(ranking.sha(f) == r["views"][0]["sha256"] for f, r in zip(files, rows))
        mixture = torch.from_numpy(np.stack([control.frame.load_arrays(f, ("mixture",))[0] for f in files])).cuda()
        out, center, states, local = features_from(detector, model, mixture)
        take = slice(start, start + len(rows))
        assert np.array_equal(center.cpu().numpy(), hz[take]) and np.array_equal(states.cpu().numpy(), state[take])
        latent = out["report_features"]
        assert np.array_equal(ranking.arm_logits(point, latent).sigmoid().cpu().numpy(), p[take])
        for arm, head in arms.items():
            result[arm][take] = report(head, point, latent, center, local).sigmoid().cpu().numpy()
        if start % 1024 == 0:
            print("frozen validation", take.stop, "/", len(keys), flush=True)
    for arm in ARMS:
        path = args.out / arm / "readout.npz"
        assert np.isfinite(result[arm]).all()
        with path.open("xb") as file:
            np.savez(file, hz=hz, prob=result[arm], state=state)
        ranking.publish_json(path.with_suffix(".json"), dict(
            sha256=ranking.sha(path), head=weights[arm], manifest=protocol["validation"], keys=keys))


def evaluate(args, protocol):
    split, records, keys = lock_validation(args, protocol)
    lock = ranking.read(args.out / "protection.json")
    assert lock["manifest"] == protocol["validation"] and lock["head"] == START
    assert ranking.sha(args.out / "protection.json") == ranking.read(args.out / "training.json")["identity"]["protection"]
    original = {g: set(map(tuple, rows)) for g, rows in lock["hits"].items()}
    outcomes = {}
    for arm in ARMS:
        arm_dir = args.out / arm
        if not (arm_dir / "result.json").exists():
            control.score(SimpleNamespace(**dict(vars(args), out=arm_dir, source_report=True,
                                                 num_queries=32, expanded=True)))
        result, hz, keep, scored = switch.checked_query(arm_dir, keys, protocol["validation"])
        hits, recordings = audited_hits(split, records, hz, keep, scored)
        scores = result["b"]["scores"]
        overall = scores["overall"]
        deltas = {g: dict(retained=len(original[g] & hits[g]), lost=sorted(original[g] - hits[g]),
                           new=sorted(hits[g] - original[g]), total=len(hits[g])) for g in PROTECTED}
        assert len(hits["near_real"]) == scores["near_real"]["hit"]
        assert all(len(hits[g]) == scores[g]["hit"] for g in ("near_synthetic", "isolated"))
        real_mothers = {k for k, *_ in hits["near_real"]}
        assert overall["fp"] <= CAP and scores["near_real"]["points"] == 140
        success = overall["duplicates"] < lock["reference_duplicates"] and not any(g["lost"] for g in deltas.values())
        outcomes[arm] = dict(threshold=result["threshold"], overall=overall, protected=deltas,
            real=dict(hit=len(hits["near_real"]), denominator=140, mothers=len(real_mothers),
                      recordings=len({recordings[k] for k in real_mothers}), keys=sorted(hits["near_real"])),
            synthetic_pass=success)
    own, peer = (outcomes[arm] for arm in ARMS)
    reference = ranking.read(args.ranking / "ranking/result.json")["b"]["scores"]["overall"]
    ranking.publish_json(args.out / "comparison.json", dict(
        protection=ranking.sha(args.out / "protection.json"), budget=CAP, reference=reference,
        doubles_denominator=113445, outcomes=outcomes,
        contextual_gain=peer["synthetic_pass"] and peer["overall"]["duplicates"] < own["overall"]["duplicates"],
        duplicate_deltas=dict(self_vs_reference=own["overall"]["duplicates"] - reference["duplicates"],
            frame_vs_reference=peer["overall"]["duplicates"] - reference["duplicates"],
            frame_vs_self=peer["overall"]["duplicates"] - own["overall"]["duplicates"]),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "prepare", "fit", "export", "evaluate"))
    for arg in ("data", "wide", "switch", "prior", "out", "job", "tracker", "lock", "a-rows",
                "off-audit", "ranking", "reference-archive"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "freeze":
        freeze(args)
        return
    protocol = ranking.read(args.ranking / "protocol.json")
    assert ranking.sha(args.ranking / "protocol.json") == ranking.read(args.out / "protection.json")["prior_protocol"]
    if args.mode == "evaluate":
        evaluate(args, protocol)
        return
    ds = ranking.datasets(args)
    views, order, _ = ranking.schedule(ds)
    assert protocol["unique"] == views and protocol["order"] == [list(x) for x in order]
    assert protocol["primary_stream"] == control.view_stream(ds, len(ds)) == control.FULL_ORDER
    if args.mode == "fit":
        path = args.ranking / "ranking/step-10176.pt"
        assert ranking.sha(path) == START
        ckpt = torch.load(path, map_location="cpu")
        point = torch.nn.Linear(96, 1).cuda().eval().requires_grad_(False)
        point.load_state_dict(ckpt["weights"])
        fit(args, protocol, point)
        return
    detector, model, point = load_start(args, protocol)
    if args.mode == "prepare":
        prepare(args, protocol, ds, detector, model, point)
    else:
        export(args, protocol, detector, model, point)


if __name__ == "__main__":
    main()
