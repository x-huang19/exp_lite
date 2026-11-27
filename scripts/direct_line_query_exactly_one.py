"""Matched point versus exactly-one supervision for the two-path report head."""

import argparse
import hashlib
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from scripts import direct_line_query_context as context
from scripts import direct_line_query_control as control
from scripts import direct_line_query_ranking as ranking
from scripts import direct_line_query_switch as switch
from scripts.single_band_scale_train import BATCH, checkpoint, gpu_utilization
from src.model.direct_line_query import matched_sources, report_bce_by_view, report_labels
from src.model.direct_line_report_exactly_one import (
    COUNT_SOURCES, SpectralReportResidual, exactly_one_by_view, sample_profile, source_owners,
    temporal_profile,
)

ARMS = ("point", "exactly_one")
START = "2207237e1bc86c7d8c465e66b9283b43443b8b48ecf46671995fc03ea21b55fe"
READOUT = "61734b860ca42e74a66ee3635486e7a367c2213ff98e97cb1eac6e661cc908b0"
CUT = 0.9764482975006104
REF_DOUBLES = 84222
REF_DUPLICATES = 16452
read, sha, publish = ranking.read, ranking.sha, ranking.publish_json


def double_duplicates(split, records, hz, keep):
    """Use the ordinary dual match. Extra reports in the union count once."""
    duplicates = {}
    eligible = 0
    for i, r in enumerate(records):
        if control.frame.trial_is_unknown(r) or r["request"]["line_count"] != 2:
            continue
        labels = control.baseline.label(split, r)
        both, matched = switch.double_hit_frames(labels, hz[i], keep[i])
        eligible += int(both.sum())
        h = hz[i][:, matched]
        inside = (h >= 30) & (h <= 285)
        near = (abs(h[None] - labels["f_hz"][:, None, matched]) <= control.frame.TOLERANCE_HZ).any(0)
        extra = (near & inside & keep[i][:, matched]).sum(0) - 2
        assert (extra >= 0).all()
        duplicates.update({(r["key"], int(t)): int(n) for t, n in zip(matched, extra)})
    assert eligible == 113445
    return duplicates


def near_keys(records, scores, background):
    return {(r["key"], t, 0) for r, row in zip(records, scores)
            if r["background"] == background and r["request"]["group"] == "natural"
            for t in row["protected_frames"]}


def freeze(args, protocol):
    path = args.previous / "frame/step-10176.pt"
    assert sha(path) == START == sha(args.previous_archive / "step-10176/frame.pt")
    split, records, keys = context.lock_validation(args, protocol)
    previous = args.previous / "frame"
    for file in ("readout.json", "result.json"):
        assert sha(previous / file) == sha(args.previous_archive / "validation/frame" / file)
    ref, hz, keep, rows = switch.checked_query(previous, keys, protocol["validation"])
    meta = read(args.previous / "initial-check.json")
    assert ref["head"] == START and ref["readout_sha256"] == READOUT and ref["threshold"] == CUT
    assert (ref["budget"], ref["b"]["scores"]["overall"]["duplicates"]) == (context.CAP, 21064)
    old = read(args.previous_archive / "validation/protection.json")["hits"]
    diff = read(args.previous_archive / "validation/comparison.json")["outcomes"]["frame"]["protected"]
    expected = {key: (set(map(tuple, old[key])) - set(map(tuple, diff[key]["lost"])))
                | set(map(tuple, diff[key]["new"])) for key in ("near_synthetic", "doubles")}
    doubles = double_duplicates(split, records, hz, keep)
    assert set(doubles) == expected["doubles"]
    assert (len(doubles), sum(doubles.values()), sum(n == 0 for n in doubles.values())) == (
        REF_DOUBLES, REF_DUPLICATES, 67770)
    assert near_keys(records, rows, "synthetic") == expected["near_synthetic"]
    assert len(expected["near_synthetic"]) == 70 and not near_keys(records, rows, "real")
    publish(args.out / "protection.json", dict(
        head=START, readout=READOUT, threshold=CUT, validation=protocol["validation"],
        protocol=sha(args.ranking / "protocol.json"), channels=meta["channels"],
        near=sorted(expected["near_synthetic"]), doubles=[(*k, n) for k, n in sorted(doubles.items())],
    ))
    print("Locked", len(expected["near_synthetic"]), len(doubles), sum(doubles.values()), flush=True)


def make_heads(args):
    lock = read(args.out / "protection.json")
    path = args.previous / "frame/step-10176.pt"
    assert sha(path) == lock["head"] == START
    ckpt = torch.load(path, map_location="cpu")
    assert ckpt["update"] == 10176 and ckpt["stream"] == read(args.previous / "training.json")["actual_order"]
    torch.manual_seed(42)
    head = SpectralReportResidual(lock["channels"], ckpt["weights"]).cuda()
    return {ARMS[0]: head, ARMS[1]: deepcopy(head)}


def report(head, base, latent, hz, local, profiles):
    with torch.autocast("cuda", dtype=torch.float16):
        return ranking.arm_logits(base, latent) + head(latent, hz, local, profiles)


@torch.inference_mode()
def observations(detector, model, mixture):
    out, hz, state, local = context.features_from(detector, model, mixture)
    with torch.autocast("cuda", dtype=torch.float16):
        bands = detector.backbone.input_adapter(mixture.float())
    assert bands.shape == (len(mixture), 2, 256, 256)
    return out, hz, state, local, sample_profile(bands.float(), hz)


def load_mixtures(files):
    return torch.from_numpy(np.stack([control.frame.load_arrays(f, ("mixture",))[0] for f in files])).cuda()


@torch.inference_mode()
def probe(args, protocol, detector, model, base):
    split, records, keys = context.lock_validation(args, protocol)
    files = [split / r["views"][0]["file"] for r in records[:BATCH]]
    assert all(sha(f) == r["views"][0]["sha256"] for f, r in zip(files, records))
    out, hz, state, local, profiles = observations(detector, model, load_mixtures(files))
    assert profiles.isfinite().all()
    heads = make_heads(args)
    with np.load(args.previous / "frame/readout.npz", allow_pickle=False) as raw:
        assert np.array_equal(hz.cpu().numpy(), raw["hz"][:BATCH])
        assert np.array_equal(state.cpu().numpy(), raw["state"][:BATCH])
        for head in heads.values():
            p = report(head, base, out["report_features"], hz, local, temporal_profile(profiles)).sigmoid()
            assert np.array_equal(p.cpu().numpy(), raw["prob"][:BATCH])
    counts = {arm: sum(p.numel() for p in head.parameters()) for arm, head in heads.items()}
    assert counts[ARMS[0]] == counts[ARMS[1]]
    publish(args.out / "initial-check.json", dict(
        keys=keys[:BATCH], initial_probabilities_bitwise=True, centers_bitwise=True, states_bitwise=True,
        patch_shape=[3, 17, 2], parameters=counts, prefix=str(args.previous),
    ))
    print("Initial centers, states and scores equal fifth-round reference", counts, flush=True)


def training_groups(out, hz, batch):
    assignment, _, _, reliable, _, active = matched_sources(out, batch, expanded=True)
    assert reliable.shape[1] <= COUNT_SOURCES
    pos, reasons = report_labels(out, batch, reliable, active, assignment)
    owners, raw = source_owners(hz, batch, reliable, active, reasons[2])
    src = torch.arange(reliable.shape[1], device=hz.device)
    groups = owners[:, :, None] == src[None, None, :, None]
    count = groups.sum(1)
    identity = (groups & pos[:, :, None]).any(1)
    valid = (count > 1) | ((count == 1) & ~identity)
    return pos, torch.stack(reasons).any(0), owners, dict(
        reliable=reliable, geometry_missing=reliable & ~raw, eligible_missing=reliable & (count == 0),
        without_matched_positive=(count > 0) & ~identity, novel=valid, audited_off=reasons[0],
        off_strong=(count[:, 1] > 0) & batch["audited_off"][:, 0] if count.shape[1] > 1
                   else torch.zeros_like(batch["audited_off"][:, 0]),
        on_both=(count[:, :2] > 0).all(1) & batch["audited_ref"][:, 0] if count.shape[1] > 1
                else torch.zeros_like(batch["audited_ref"][:, 0]),
    )


@torch.inference_mode()
def prepare(args, protocol, ds, detector, model, base):
    probe(args, protocol, detector, model, base)
    previous = args.previous
    old = args.ranking / "features"
    input_receipt = read(previous / "input-receipt.json")
    previous_receipt_file = previous / "input-receipt.json"
    assert sha(previous_receipt_file) == sha(args.previous_archive / "validation/input-receipt.json")
    receipt = read(old / "receipt.json")
    assert receipt == input_receipt["prior"] and receipt["protocol"] == sha(args.ranking / "protocol.json")
    for name in ("feature.npy", "masks.npy"):
        assert sha(old / name) == receipt["files"][name]
    for name in ("centers.npy", "local.npy"):
        assert sha(previous / name) == input_receipt["added"][name]
    prior = [np.load(root / name, mmap_mode="r") for root, name in (
        (old, "feature.npy"), (old, "masks.npy"), (previous, "centers.npy"), (previous, "local.npy"))]
    views = protocol["unique"]
    assert len(views) == 17932 and all(len(x) == len(views) for x in prior)
    shape = prior[2].shape
    profiles = np.lib.format.open_memmap(args.out / "profiles.npy", mode="w+", dtype=np.float32, shape=(*shape, 34))
    owners = np.lib.format.open_memmap(args.out / "owners.npy", mode="w+", dtype=np.int8, shape=shape)
    audit = defaultdict(Counter)
    by_mother = defaultdict(dict)
    started = monotonic()
    for start in range(0, len(views), BATCH):
        rows = views[start:start + BATCH]
        batch = control.gpu_batch([ranking.get_view(ds, row) for row in rows])
        out, hz, _, local, patches = observations(detector, model, batch["mixture"])
        pos, neg, group, geometry = training_groups(out, hz, batch)
        pack = np.packbits(torch.stack((pos, neg), 1).cpu().numpy(), axis=-1)
        take = slice(start, start + len(rows))
        current = out["report_features"].cpu().numpy(), pack, hz.cpu().numpy(), local.cpu().numpy()
        assert all(np.array_equal(value, prev[take]) for value, prev in zip(current, prior)), start
        assert patches.isfinite().all() and not (group < -1).any()
        assert not ((group >= 0) & geometry["audited_off"]).any()
        profiles[take] = patches.cpu().numpy()
        owners[take] = group.cpu().numpy().astype(np.int8)
        valid = geometry["novel"].any(1).cpu().numpy()
        counts = {name: mask.flatten(1).sum(1).cpu().tolist() for name, mask in geometry.items()}
        real = batch["native_background_unknown"].cpu().tolist()
        for i, (row, unknown) in enumerate(zip(rows, real)):
            background = "real" if unknown else "synthetic"
            packed = by_mother[background].setdefault(row["key"], np.zeros(256, dtype=bool))
            packed |= valid[i]
            audit[background].update({name: values[i] for name, values in counts.items()})
            audit[background].update(views=1, supported_views=int(valid[i].any()), view_frames=int(valid[i].sum()))
        if start % 2048 == 0:
            print("verified original inputs and prepared spectra/groups", take.stop, "/", len(views), flush=True)
    profiles.flush()
    owners.flush()
    for bg, mothers in by_mother.items():
        audit[bg].update(mothers=len(mothers), supported_mothers=sum(int(x.any()) for x in mothers.values()),
                         mother_frames=sum(int(x.sum()) for x in mothers.values()))
    assert sum(g["mothers"] for g in audit.values()) == 10176
    assert sum(g["novel"] for g in audit.values()) > 0, "no learnable source groups"
    assert sum(g["off_strong"] for g in audit.values()) and sum(g["on_both"] for g in audit.values())
    publish(args.out / "group-audit.json", audit)
    publish(args.out / "input-receipt.json", dict(
        added={f: sha(args.out / f) for f in ("profiles.npy", "owners.npy")}, prior=receipt,
        previous=sha(previous_receipt_file), checked_views=len(views),
        previous_inputs_bitwise=True, seconds=monotonic() - started,
    ))


def by_mother(values, auxiliary, valid=None):
    valid = torch.ones_like(values) if valid is None else valid.to(values.dtype)
    weighted = values * valid
    sums, count = weighted[:BATCH].clone(), valid[:BATCH].clone()
    if auxiliary:
        sums[auxiliary] += weighted[BATCH:]
        count[auxiliary] += valid[BATCH:]
    return (sums / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)


def fit(args, protocol, base):
    receipt = read(args.out / "input-receipt.json")
    assert receipt["previous_inputs_bitwise"] and receipt["checked_views"] == 17932
    for f, h in receipt["added"].items():
        assert sha(args.out / f) == h
    heads = make_heads(args)
    optim = {arm: torch.optim.AdamW(head.parameters(), lr=1e-4) for arm, head in heads.items()}
    for arm in ARMS:
        (args.out / arm).mkdir()
    old, previous = args.ranking / "features", args.previous
    arrays = [np.load(root / name, mmap_mode="r") for root, name in (
        (old, "feature.npy"), (previous, "centers.npy"), (previous, "local.npy"),
        (args.out, "profiles.npy"), (old, "masks.npy"), (args.out, "owners.npy"),
    )]
    order = protocol["order"]
    identity = dict(start=START, protocol=receipt["prior"]["protocol"], seed=42, batch=BATCH, lr=1e-4,
                    inputs=sha(args.out / "input-receipt.json"), protection=sha(args.out / "protection.json"))
    digest = hashlib.sha256()
    start, data_seconds, extra, supported_updates = monotonic(), 0., 0, 0
    losses, epochs = [], []
    per_epoch = len(order) // (context.EPOCHS * BATCH)
    for offset in range(0, len(order), BATCH):
        load_start = monotonic()
        planned = order[offset:offset + BATCH]
        primary, supplement = zip(*planned)
        coupled = [i for i, index in enumerate(supplement) if index >= 0]
        indices = list(primary) + [supplement[i] for i in coupled]
        latent, hz, local, patches = (torch.from_numpy(a[indices]).cuda() for a in arrays[:4])
        pos, neg = torch.from_numpy(np.unpackbits(arrays[4][indices], axis=-1).astype(bool)).cuda().unbind(1)
        owners = torch.from_numpy(arrays[5][indices]).cuda()
        profile = temporal_profile(patches)
        data_seconds += monotonic() - load_start
        values = []
        for arm, head in heads.items():
            logits = report(head, base, latent, hz, local, profile)
            bce = by_mother(sum(report_bce_by_view(logits, pos, neg)), coupled)
            loss = bce
            values.append(float(bce.detach()))
            if arm == "exactly_one":
                groups, support = exactly_one_by_view(logits, owners, pos)
                nll = by_mother(groups, coupled, support)
                loss = loss + nll
                supported_updates += int(support.any())
                values.append(float(nll.detach()))
            assert torch.isfinite(loss)
            optim[arm].zero_grad(set_to_none=True)
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in head.parameters())
            optim[arm].step()
        extra += len(coupled)
        digest.update(np.asarray(planned, dtype="<i4").tobytes())
        losses.append(values)
        step = offset // BATCH + 1
        if step == 1 or step % 200 == 0:
            print(step, "point BCE, exactly-one BCE and NLL", np.mean(losses[-200:], axis=0).tolist(),
                  "extra", extra, "gpu", gpu_utilization() if step == 1 else None, flush=True)
        if step % per_epoch == 0:
            for arm in ARMS:
                checkpoint(args.out / arm, dict(update=step, weights=heads[arm].state_dict(),
                    optimizer=optim[arm].state_dict(), identity=identity, stream=digest.hexdigest()))
            epochs.append(dict(step=step, losses=np.mean(losses[-per_epoch:], axis=0).tolist(), extra=extra,
                               stream=digest.hexdigest(), gpu=gpu_utilization()))
    assert (step, len(order), extra) == (10176, 81408, 376)
    assert digest.hexdigest() == read(args.previous / "training.json")["actual_order"]
    assert supported_updates > 0
    publish(args.out / "training.json", dict(
        identity=identity, arms=ARMS, updates=step, main_views=len(order), auxiliary_views=extra,
        mothers=sum(g["mothers"] for g in read(args.out / "group-audit.json").values()),
        actual_order=digest.hexdigest(), epochs=epochs, data_seconds=data_seconds,
        seconds=monotonic() - start, view_s=(len(order) + extra) / (monotonic() - start),
        peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        supported_updates=supported_updates,
    ))


@torch.inference_mode()
def predict(files, detector, model, base, initial, heads, frozen, verify):
    hz, p, state = frozen
    results = {arm: np.empty_like(p) for arm in ARMS}
    for start in range(0, len(files), BATCH):
        rows = files[start:start + BATCH]
        sl = slice(start, start + len(rows))
        out, centers, states, local, patches = observations(detector, model, load_mixtures(rows))
        latent = out["report_features"]
        profile = temporal_profile(patches)
        assert np.array_equal(centers.cpu().numpy(), hz[sl])
        if state is not None:
            assert np.array_equal(states.cpu().numpy(), state[sl])
        reloaded = (report(initial, base, latent, centers, local, profile) if verify
                    else out["report"])
        assert np.array_equal(reloaded.sigmoid().cpu().numpy(), p[sl])
        for arm, head in heads.items():
            pred = report(head, base, latent, centers, local, profile).sigmoid()
            assert pred.isfinite().all()
            results[arm][sl] = pred.cpu().numpy()
        if start % 1024 == 0:
            print("frozen validation views", sl.stop, "/", len(files), flush=True)
    return results


@torch.inference_mode()
def export(args, protocol, detector, model, base):
    heads = make_heads(args)
    initial = deepcopy(heads[ARMS[0]]).eval()
    training = read(args.out / "training.json")
    weights = {}
    for arm, head in heads.items():
        path = args.out / arm / "step-10176.pt"
        weights[arm] = sha(path)
        assert weights[arm] == path.with_suffix(".pt.sha256").read_text().strip()
        check = torch.load(path, map_location="cpu")
        assert check["identity"] == training["identity"] and check["stream"] == training["actual_order"]
        head.load_state_dict(check["weights"])
        head.eval()
    split, records, keys = context.lock_validation(args, protocol)
    files = [split / r["views"][0]["file"] for r in records]
    assert all(sha(f) == r["views"][0]["sha256"] for f, r in zip(files, records))
    reference = args.previous / "frame/readout.npz"
    assert sha(reference) == READOUT == read(args.out / "protection.json")["readout"]
    assert keys == read(reference.with_suffix(".json"))["keys"]
    with np.load(reference, allow_pickle=False) as data:
        hz, p, state = (data[k] for k in ("hz", "prob", "state"))
    for arm, prob in predict(files, detector, model, base, initial, heads, (hz, p, state), True).items():
        path = args.out / arm / "readout.npz"
        with path.open("xb") as f:
            np.savez(f, hz=hz, prob=prob, state=state)
        publish(path.with_suffix(".json"), dict(sha256=sha(path), head=weights[arm],
                manifest=protocol["validation"], keys=keys))
    inputs = switch.switch_inputs(args.switch)
    paths = [args.switch / view["file"] for row, _ in inputs for view in row["views"]]
    cache = args.prior / "switch-b.npz"
    assert sha(cache) == read(args.prior / "switch-b.json")["raw"]
    with np.load(cache, allow_pickle=False) as data:
        hz, p, keys = (data[k] for k in ("hz", "prob", "keys"))
    assert keys.tolist() == [row["key"] for row, _ in inputs]
    for arm, prob in predict(paths, detector, model, base, initial, heads, (hz, p, None), False).items():
        path = args.out / arm / "switch.npz"
        with path.open("xb") as f:
            np.savez(f, hz=hz, prob=prob, keys=keys)
        publish(path.with_suffix(".json"), dict(sha256=sha(path), head=weights[arm],
                manifest=protocol["switch_manifest"], keys=keys.tolist()))


def recovery_counts(scored):
    events = [r["recovery"] for r in scored if r["recovery"] is not None]
    result = {}
    for name, rows in (("all", events), ("four_anchors", [e for e in events if e["shared_four_anchor_subset"]])):
        counts = Counter(e["outcome"] for e in rows)
        result[name] = dict(denominator=len(rows), anchored=sum(e["prediction_row"] is not None for e in rows),
                           **{k: counts[k] for k in ("correct", "wrong_neighbor", "lost", "abstain")})
    assert (result["all"]["denominator"], result["four_anchors"]["denominator"]) == (601, 578)
    return result


def evaluate(args, protocol, lock):
    split, records, keys = context.lock_validation(args, protocol)
    reference_keys = set(map(tuple, lock["near"]))
    reference = {(k, t): n for k, t, n in lock["doubles"]}
    archived = read(args.previous / "frame/direct-rows.json")
    ref_recovery = recovery_counts(archived)
    shared = set(reference)
    outcomes, dup, switch_results = {}, {}, {}
    inputs = switch.switch_inputs(args.switch)
    for arm in ARMS:
        dest = args.out / arm
        if not (dest / "result.json").exists():
            control.score(SimpleNamespace(**dict(vars(args), out=dest, source_report=True,
                                                 num_queries=32, expanded=True)))
        result, hz, keep, scored = switch.checked_query(dest, keys, protocol["validation"])
        assert result["b"]["scores"]["overall"]["fp"] <= context.CAP
        dup[arm] = double_duplicates(split, records, hz, keep)
        own = set(dup[arm])
        shared &= own
        near = near_keys(records, scored, "synthetic")
        real = near_keys(records, scored, "real")
        scores = result["b"]["scores"]
        assert (len(near), len(real), scores["near_real"]["points"]) == (
            scores["near_synthetic"]["hit"], scores["near_real"]["hit"], 140)
        district = {r["key"]: r["recording"]["path"] for r in records if r["recording"]}
        real_mothers = {k for k, _, _ in real}
        outcomes[arm] = dict(
            threshold=result["threshold"], overall=scores["overall"],
            doubles=dict(total=len(own), duplicates=sum(dup[arm].values()),
                         retained=len(reference.keys() & own), lost=sorted(reference.keys() - own),
                         new=sorted(own - reference.keys())),
            near=dict(total=len(near), retained=len(reference_keys & near), lost=sorted(reference_keys - near),
                      new=sorted(near - reference_keys)),
            real=dict(denominator=140, hit=len(real), mothers=len(real_mothers), keys=sorted(real),
                      recordings=len({district[k] for k in real_mothers})), recovery=recovery_counts(scored),
        )
        switch_results[arm] = ranking.switch_score(args, arm, result, inputs)
    common = {name: sum(values[k] for k in shared) for name, values in {"reference": reference, **dup}.items()}
    p, q = (outcomes[arm]["doubles"] for arm in ARMS)
    success = bool(shared and common["exactly_one"] < common["point"]
                   and not outcomes["exactly_one"]["near"]["lost"]
                   and q["retained"] >= p["retained"] and q["total"] >= p["total"])
    publish(args.out / "comparison.json", dict(
        reference=dict(doubles=len(reference), duplicates=sum(reference.values()), recovery=ref_recovery),
        doubles_denominator=113445, budget=context.CAP, outcomes=outcomes, common=dict(
            frames=len(shared), duplicates=common, fewer=common["point"] - common["exactly_one"]),
        synthetic_pass=success, real_recovered={name: x["real"]["hit"] > 0 for name, x in outcomes.items()},
        switch=switch_results, switch_paired=ranking.paired_switch(
            switch_results["point"]["rows"], switch_results["exactly_one"]["rows"]),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "prepare", "fit", "export", "evaluate"))
    for arg in ("data", "wide", "switch", "prior", "out", "job", "tracker", "lock", "a-rows",
                "off-audit", "ranking", "reference-archive", "previous", "previous-archive"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = read(args.ranking / "protocol.json")
    if args.mode == "freeze":
        freeze(args, protocol)
        return
    lock = read(args.out / "protection.json")
    assert lock["protocol"] == sha(args.ranking / "protocol.json") and lock["validation"] == protocol["validation"]
    if args.mode == "evaluate":
        evaluate(args, protocol, lock)
        return
    ds = ranking.datasets(args)
    views, order, _ = ranking.schedule(ds)
    assert protocol["unique"] == views and protocol["order"] == [list(x) for x in order]
    assert protocol["primary_stream"] == control.view_stream(ds, len(ds)) == control.FULL_ORDER
    if args.mode == "fit":
        path = args.ranking / "ranking/step-10176.pt"
        assert sha(path) == context.START
        base = torch.nn.Linear(96, 1).cuda().eval().requires_grad_(False)
        base.load_state_dict(torch.load(path, map_location="cpu")["weights"])
        fit(args, protocol, base)
        return
    detector, model, base = context.load_start(args, protocol)
    if args.mode == "prepare":
        prepare(args, protocol, ds, detector, model, base)
    else:
        export(args, protocol, detector, model, base)


if __name__ == "__main__":
    main()
