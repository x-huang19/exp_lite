"""Round seven. Compare two matched live-query models with one owner-loss difference."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from scripts import direct_line_query_context as context
from scripts import direct_line_query_control as control
from scripts import direct_line_query_exactly_one as prior_round
from scripts import direct_line_query_ranking as ranking
from scripts import direct_line_query_switch as switch
from scripts.direct_line_query_owner_io import FrozenInputReader, bitwise_equal
from scripts.single_band_scale_train import BATCH, checkpoint, gpu_utilization
from src.model.direct_line_query import independent_sources, readout
from src.model.direct_line_query_owner import RefinedLineQuery, losses_by_view
from src.model.direct_line_report_exactly_one import SpectralReportResidual

ARMS = ("A", "B")
START = "f5749cb4dea5dceb1e64a2f751639a34b9f06de3b133db66bbade49511d7564c"
READOUT = "0fb00d2e9e79cce31534e1967190a0f00bbb1bcb3a94d7806844fef0d7bf5479"
REF_CUT = 0.3811008036136627
NEAR = ("natural", "visible", "merged")
read, sha, publish = ranking.read, ranking.sha, ranking.publish_json


def near_visible(split, records, hz, keep):
    """Keep per-frame truth ownership and raw coverage for the frozen natural groups."""
    rows = defaultdict(dict)
    for i, rec in enumerate(records):
        if rec["request"]["group"] != "natural" or not rec["event"].get("visible"):
            continue
        labels = control.baseline.label(split, rec)
        active = labels["activity"] & labels["position_valid"]
        for t in rec["event"]["visible"]:
            assert active.shape[0] == 2 and active[:, t].all()
            h = hz[i, :, t]
            d = abs(labels["f_hz"][:, t, None].astype(np.float64) - h)
            present = (h >= 30.) & (h <= 285.)
            raw = control.frame.match_frame(np.where(present, d, np.inf)) >= 0
            hits = control.frame.match_frame(np.where(present & keep[i, :, t], d, np.inf)) >= 0
            key = rec["key"], t
            score = dict(raw_weak=bool(raw[0]), raw_strong=bool(raw[1]), raw_both=bool(raw.all()),
                         weak=bool(hits[0]), strong=bool(hits[1]), both=bool(hits.all()),
                         recording=(rec.get("recording") or {}).get("path"))
            assert key not in rows[rec["background"]]
            rows[rec["background"]][key] = score
    assert (len(rows["synthetic"]), len(rows["real"])) == (84, 140)
    return rows


def freeze(args, protocol):
    split, records, keys = context.lock_validation(args, protocol)
    paths = ((args.prior / "step-10176.pt", "direct-line-query-switch-20261123a", "step-10176.pt", ranking.B_HEAD),
             (args.ranking / "ranking/step-10176.pt", "direct-line-query-ranking-20261123a",
              "ranking.pt", context.START),
             (args.previous / "exactly_one/step-10176.pt", args.previous.name, "exactly_one.pt", START))
    weights = {}
    for local, folder, name, digest in paths:
        archived = args.previous_archive.parent / folder / "step-10176" / name
        assert sha(local) == digest == sha(archived), archived
        weights[name] = digest
    ref_dir = args.previous / "exactly_one"
    for name in ("result.json", "readout.json"):
        assert sha(ref_dir / name) == sha(args.previous_archive / "validation/exactly_one" / name)
    result, hz, keep, rows = switch.checked_query(ref_dir, keys, protocol["validation"])
    assert (result["head"], result["readout_sha256"], result["threshold"]) == (START, READOUT, REF_CUT)
    expected = result["b"]["scores"]
    near = near_visible(split, records, hz, keep)
    real = near["real"].values()
    assert tuple(sum(x[k] for x in real) for k in ("weak", "strong", "both", "raw_both")) == (55, 93, 31, 120)
    assert sum(x["weak"] for x in near["synthetic"].values()) == 73
    assert (expected["isolated"]["hit"], expected["isolated"]["duplicates"]) == (8106, 106)
    doubles = prior_round.double_duplicates(split, records, hz, keep)
    assert (len(doubles), sum(doubles.values())) == (109137, 9136)
    assert len(prior_round.near_keys(records, rows, "synthetic")) == 73
    publish(args.out / "protection.json", dict(
        weights=weights, detector=protocol["shared_base"], readout=READOUT, validation=protocol["validation"],
        protocol=sha(args.ranking / "protocol.json"), threshold=REF_CUT,
        near={bg: [(k, t, x) for (k, t), x in sorted(items.items())] for bg, items in near.items()},
        doubles=[(*key, n) for key, n in sorted(doubles.items())],
    ))
    print("Locked native grid, round-six head, 31 reported / 120 geometric real doubles", flush=True)


def model_setup(args, protocol):
    torch.manual_seed(42)
    detector, query, base = context.load_start(args, protocol)
    weights = args.previous / "exactly_one/step-10176.pt"
    assert sha(weights) == START
    checkpoint_data = torch.load(weights, map_location="cpu")
    assert checkpoint_data["update"] == 10176
    assert checkpoint_data["stream"] == read(args.previous / "training.json")["actual_order"]
    state = checkpoint_data["weights"]
    residual = SpectralReportResidual(detector.backbone.decoder.out_channels,
                                      {k: v for k, v in state.items() if k != "spectral.weight"})
    residual.load_state_dict(state)
    model = RefinedLineQuery(query, base, residual).cuda().eval()
    assert not any(p.requires_grad for p in detector.parameters())
    return detector, model


@torch.no_grad()
def feature_pair(detector, mixture):
    with torch.autocast("cuda", dtype=torch.float16):
        decoded = detector(mixture, return_features=True)["decoder_features"]
        bands = detector.backbone.input_adapter(mixture.float()).float()
    assert decoded.shape[:2] == (len(mixture), detector.backbone.decoder.out_channels)
    assert bands.shape == (len(mixture), 2, 256, 256)
    return decoded, bands


def forward(model, decoded, bands):
    with torch.autocast("cuda", dtype=torch.float16):
        return model(decoded, bands)


@torch.no_grad()
def initial_validation(args, protocol, detector, model):
    split, records, keys = context.lock_validation(args, protocol)
    files = [split / rec["views"][0]["file"] for rec in records[:BATCH]]
    assert all(sha(f) == r["views"][0]["sha256"] for f, r in zip(files, records))
    feat = feature_pair(detector, prior_round.load_mixtures(files))
    hz, prob, state = (v.cpu().numpy() for v in readout(forward(model, *feat)))
    with np.load(args.previous / "exactly_one/readout.npz", allow_pickle=False) as ref:
        assert np.array_equal(hz, ref["hz"][:BATCH])
        assert np.array_equal(prob, ref["prob"][:BATCH])
        assert np.array_equal(state, ref["state"][:BATCH])
    return keys[:BATCH]


def labels_and_mixture(ds, recipe, row):
    item = ranking.get_view(ds, row)
    group = recipe[row["directory"], row["key"]]
    item["owner_sources"] = np.isin(item["physical_id"], (0, 1)) & (group in NEAR)
    if group in NEAR:
        assert tuple(item["physical_id"][:2]) == (0, 1)
    item["group"] = group
    return item


def buffered(work, batches, workers, capacity):
    """Read ahead in order and keep a bounded number of host batches."""
    batches = iter(batches)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(work, batch) for batch in islice(batches, capacity))
        while pending:
            result = pending.popleft().result()
            following = next(batches, None)
            if following is not None:
                pending.append(pool.submit(work, following))
            yield result


def reduce_parts(basic, auxiliary):
    return tuple(prior_round.by_mother(value, auxiliary, valid) for value, valid in basic)


def gradient_probe(model, batch, decoded, bands):
    a = forward(model, decoded, bands)
    basic, _, _ = losses_by_view(a, batch, False)
    b = forward(model, decoded, bands)
    base, extra, frames = losses_by_view(b, batch, True)
    assert all(torch.equal(x,y) for x,y in zip(reduce_parts(basic, []), reduce_parts(base, [])))
    parts = (*reduce_parts(base, []), prior_round.by_mother(extra[0], [], extra[1]))
    total = sum(parts)
    assert torch.isfinite(total)
    total.backward()
    variables = {name: p for name,p in model.named_parameters() if p.requires_grad}
    assert {n for n, p in variables.items() if p.grad is None} == set()
    assert all(p.grad.isfinite().all() for p in variables.values())
    assert model.refine.weight.grad.count_nonzero() > 0
    assert model.query.center.weight.grad.count_nonzero() > 0
    assert model.base.weight.grad is None and decoded.grad is None and bands.grad is None
    model.zero_grad(set_to_none=True)
    return dict(basic_losses=[float(x.detach()) for x in parts[:-1]], owner=float(parts[-1].detach()),
                frames=frames.cpu().tolist(), parameters=sum(p.numel() for p in variables.values()),
                trainable=list(variables), owner_frames=int(frames[:, 1:].sum()))


def prepare(args, protocol, ds, detector, model):
    keys = initial_validation(args, protocol, detector, model)
    recipe = {(str(directory), row["key"]): row["request"]["group"]
              for directory in (args.data / "data/train", args.wide)
              for row in read(directory / "manifest.json")}
    views = protocol["unique"]
    assert len(views) == 17932
    labels = []
    banks = None
    potential = Counter()
    audits = defaultdict(set)
    probe = None
    started = monotonic()
    waiting = 0.
    def load(start):
        rows = views[start:start + BATCH]
        items = [labels_and_mixture(ds, recipe, r) for r in rows]
        return start, rows, items, torch.from_numpy(np.stack([it["mixture"] for it in items])).pin_memory()

    clock = monotonic()
    for start, rows, items, host in buffered(load, range(0, len(views), BATCH), workers=3, capacity=5):
        waiting += monotonic() - clock
        mixture = host.cuda(non_blocking=True)
        decoded, bands = feature_pair(detector, mixture)
        arrays = (decoded.cpu().numpy(), bands.cpu().numpy())
        if banks is None:
            banks = [np.lib.format.open_memmap(args.out / name, mode="w+", dtype=x.dtype,
                                              shape=(len(views), *x.shape[1:]))
                     for x, name in zip(arrays, ("decoded.npy", "bands.npy"))]
        assert decoded.isfinite().all() and bands.isfinite().all()
        take = slice(start, start + len(items))
        for bank, x in zip(banks, arrays):
            bank[take] = x
        if any(it["owner_sources"].any() for it in items):
            batch = control.gpu_batch(items, include_mixture=False)
            active = batch["activity"] & batch["present"][..., None]
            reliable, _ = independent_sources(batch, active)
            before = (reliable & batch["before"][:, None]).sum(-1) >= 2
            during = reliable & ~batch["before"][:, None] & ~batch["after"][:, None]
            after = (reliable & batch["after"][:, None]).sum(-1) >= 2
            eligible = batch["owner_sources"] & before & (during.any(-1) | after)
            for r, it, count in zip(rows, items, eligible.sum(1).cpu().tolist()):
                tag = ("real/" if it["native_background_unknown"] else "synthetic/") + it["group"]
                if count:
                    potential[tag] += int(count)
                    audits[tag].add(r["key"])
            if (probe is None or not probe["owner_frames"]) and eligible.any():
                probe = gradient_probe(model, batch, decoded, bands)
                print("Finite live-query batch", probe["parameters"], "owner frames", probe["owner_frames"], flush=True)
        for it in items:
            del it["mixture"]
            labels.append(it)
        if start % 2048 == 0:
            print("cached only shared frozen observations", take.stop, "/", len(views), flush=True)
        clock = monotonic()
    assert probe is not None and probe["owner_frames"] > 0 and sum(potential.values()) > 0
    assert not any(p.grad is not None for p in detector.parameters())
    for bank in banks:
        bank.flush()
    torch.save(labels, args.out / "labels.pt")
    receipt = {name: sha(args.out / name) for name in ("decoded.npy", "bands.npy", "labels.pt")}
    publish(args.out / "initial-check.json", dict(keys=keys, centers_bitwise=True, scores_bitwise=True,
        states_bitwise=True, matching_base_losses=True, frozen_backbone_without_gradient=True, **probe))
    publish(args.out / "input-receipt.json", dict(
        files=receipt, views=len(views), frozen_detector=protocol["shared_base"],
        sources_by_group=dict(potential), mothers_by_group={k: len(v) for k, v in audits.items()},
        extraction_seconds=monotonic() - started,
        host_wait_seconds=waiting,
        policy="Only frozen decoder input features, two input spectra and static labels were cached.",
    ))


def training_data(args, *, native_labels=None):
    receipt = read(args.out / "input-receipt.json")
    assert receipt["views"] == 17932 and sum(receipt["mothers_by_group"].values()) > 0
    data = [np.load(args.out / r, mmap_mode="r") for r in ("decoded.npy", "bands.npy")]
    labels = torch.load(args.out / "labels.pt", map_location="cpu")
    assert len(labels) == len(data[0]) == len(data[1]) == receipt["views"]
    if native_labels is not None:
        overlay = control.NativeLabels(native_labels, "train", control.MANIFESTS[0])
        if overlay.audit_sha256 != control.OFF_AUDIT:
            raise ValueError("native ownership and cached weak-off audit differ")
        for sample in labels:
            key, kind, digest = sample["order_key"]
            overlay.apply(key, {"kind": kind, "sha256": digest}, sample)
    return data, labels


def profile_input(args, protocol, model):
    """Time two matched forward/backward passes without optimizer updates."""
    data, labels = training_data(args)
    order = protocol["order"]
    # Reuse the same representative positions and order for every trial.
    starts = (np.linspace(0, 1270, 24, dtype=int) * BATCH).tolist()
    plans = [order[start:start + BATCH] for start in starts]
    cold = FrozenInputReader(data, labels, order)
    before = monotonic()
    fast = FrozenInputReader(data, labels, order, cache_gib=12)
    cache_seconds = monotonic() - before
    sample = next(planned for planned in plans
                  if 0 < sum(i in fast.place for row in planned for i in row if i >= 0)
                  < sum(i >= 0 for row in planned for i in row))
    a, b = cold.synchronous(sample), next(fast.queued([sample], buffered, workers=2))
    assert a[:2] == b[:2] and all(bitwise_equal(a[3][k], b[3][k]) for k in a[3])
    assert all(bitwise_equal(x, y) for x, y in zip(a[4], b[4]))
    del a, b

    def measure(reader):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = wait_started = monotonic()
        waited = 0.
        views = hits = 0
        for attached, indices, _, batch, inputs, cached in reader:
            waited += monotonic() - wait_started
            output = forward(model, *inputs)
            basic, owner, _ = losses_by_view(output, batch, True)
            terms = (*reduce_parts(basic, attached), prior_round.by_mother(owner[0], attached, owner[1]))
            loss = sum(terms)
            assert torch.isfinite(loss)
            loss.backward()
            model.zero_grad(set_to_none=True)
            views += len(indices)
            hits += cached
            wait_started = monotonic()
        torch.cuda.synchronize()
        elapsed = monotonic() - started
        return dict(views=views, seconds=elapsed, views_per_second=views/elapsed, host_wait_seconds=waited,
                    cache_hits=hits, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    gpu=gpu_utilization())

    # Brief warm-up of both providers followed by two timed blocks, in reverse order.
    readers = {"serial": lambda values: map(cold.synchronous, values),
               "prefetch": lambda values: cold.queued(values, buffered, workers=2),
               "staged": lambda values: fast.queued(values, buffered, workers=2)}
    for load in readers.values():
        loader = load(plans[:2])
        measure(loader)
    trials = {name: [] for name in readers}
    for name in ("staged", "prefetch", "serial", "serial", "prefetch", "staged"):
        trials[name].append(measure(readers[name](plans)))
    medians = {name: float(np.median([x["views_per_second"] for x in xs])) for name, xs in trials.items()}
    winner = max(medians, key=medians.get)
    if medians[winner] <= 1.01 * medians["serial"]:
        winner = "serial"
    speedup = medians[winner] / medians["serial"]
    selected = dict(prefetch_workers=0 if winner == "serial" else 2, cache_gib=12 if winner == "staged" else 0)
    publish(args.out / "throughput.json", dict(
        trials=trials, median_views_per_second=medians, speedup=speedup, selection=selected, winner=winner,
        cache_mib=fast.cache_bytes/2**20, cache_fill_seconds=cache_seconds, comparison_bitwise=True,
        measured_updates_per_trial=len(plans), mode="forward_backward_no_updates",
    ))
    print("Matched input/gradient profile", medians, "selected", selected, flush=True)


def fit(args, protocol, model, arm, *, input_root=None, prepared=None):
    source = input_root or args.out
    data, labels = prepared if prepared is not None else training_data(SimpleNamespace(out=source))
    speed = read(source / "throughput.json")
    assert speed["comparison_bitwise"]
    selected = speed["selection"]
    start_cache = monotonic()
    order = protocol["order"]
    input_reader = FrozenInputReader(data, labels, order, selected["cache_gib"])
    cache_seconds = monotonic() - start_cache
    out = args.out / arm
    out.mkdir()
    optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler(init_scale=256.)
    step_per_epoch = len(order) // (8 * BATCH)
    digest = hashlib.sha256()
    counts = defaultdict(Counter)
    used = defaultdict(set)
    seen, retries, cache_hits = set(), 0, 0
    losses, epochs = [], []
    data_seconds = 0.
    started = monotonic()
    identity = dict(arm=arm, start=START, cache=sha(source / "input-receipt.json"),
                    protocol=sha(args.ranking / "protocol.json"), seed=42, batch=BATCH, lr=1e-4,
                    throughput_profile=sha(source / "throughput.json"))
    content = hashlib.sha256() if prepared is not None else None
    if content is not None:
        identity["content_order"] = read(source / "input-receipt.json")["content_order"]
    torch.cuda.reset_peak_memory_stats()
    plans = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    workers = selected["prefetch_workers"]
    loader = input_reader.queued(plans, buffered, workers) if workers else map(input_reader.synchronous, plans)
    waiting = monotonic()
    for step, (planned, loaded) in enumerate(zip(plans, loader), 1):
        attached, indices, items, batch, features, hits = loaded
        data_seconds += monotonic() - waiting
        cache_hits += hits
        for _ in range(8):
            optim.zero_grad(set_to_none=True)
            output = forward(model, *features)
            basic, owner, frames = losses_by_view(output, batch, arm == "B", score_aligned=arm == "aligned")
            parts = reduce_parts(basic, attached)
            if owner is not None:
                parts += (prior_round.by_mother(owner[0], attached, owner[1]),)
            loss = sum(parts)
            assert torch.isfinite(loss), step
            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                break
            retries += 1
        else:
            raise RuntimeError(f"AMP repeatedly overflowed at {step}")
        losses.append([float(x.detach()) for x in parts])
        digest.update(np.asarray(planned, dtype="<i4").tobytes())
        if content is not None:
            for item in items:
                content.update((json.dumps(item["order_key"], separators=(",", ":")) + "\n").encode())
        scene_keys = [protocol["unique"][i]["key"] for i in indices]
        seen.update(scene_keys)
        if frames is not None:
            for key, it, (sources, pullback, contest) in zip(scene_keys, items, frames.cpu().tolist()):
                group = ("real/" if it["native_background_unknown"] else "synthetic/") + it["group"]
                counts[group].update(source_views=sources, event_views=int(sources > 0),
                                     pullback_source_frames=pullback, contention_source_frames=contest)
                if sources:
                    used[group, "supported"].add(key)
                if pullback:
                    used[group, "pullback"].add(key)
                if contest:
                    used[group, "contention"].add(key)
        if step == 1 or step % 200 == 0:
            print(arm, step, "mean loss", np.mean(losses[-200:], 0).tolist(),
                  "seconds", round(monotonic()-started, 1), "data wait", round(data_seconds, 1),
                  "cache hits", cache_hits, "gpu", gpu_utilization(), flush=True)
        if step % step_per_epoch == 0:
            checkpoint(out, dict(update=step, weights=model.state_dict(), optimizer=optim.state_dict(),
                                 scaler=scaler.state_dict(), stream=digest.hexdigest(), identity=identity))
            epochs.append(dict(step=step, mean_loss=np.mean(losses[-step_per_epoch:], 0).tolist(),
                               stream=digest.hexdigest()))
        waiting = monotonic()
    assert step == 10176 and len(seen) == 10176 and len(order) == 81408
    assert digest.hexdigest() == read(args.previous / "training.json")["actual_order"]
    if content is not None:
        assert content.hexdigest() == identity["content_order"]
    assert sum(j >= 0 for _, j in order) == 376
    elapsed = monotonic() - started
    groups = {g: dict(report, **{k+"_mothers": len(used[g,k])
                                 for k in ("supported", "pullback", "contention")}) for g, report in counts.items()}
    publish(out / "training.json", dict(
        identity=identity, updates=step, mothers=len(seen), main_views=len(order), auxiliary_views=376,
        actual_order=digest.hexdigest(), epochs=epochs, owner_support=groups, amp_retries=retries,
        seconds=elapsed, views_per_second=(len(order)+376)/elapsed, data_seconds=data_seconds,
        cache_mib=input_reader.cache_bytes/2**20, cache_fill_seconds=cache_seconds, cache_hits=cache_hits,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, gpu=gpu_utilization(),
    ))


@torch.inference_mode()
def export(args, protocol, detector, model, arm):
    root = args.out / arm
    ckpt = root / "step-10176.pt"
    digest = sha(ckpt)
    assert digest == ckpt.with_suffix(".pt.sha256").read_text().strip()
    data = torch.load(ckpt, map_location="cpu")
    train = read(root / "training.json")
    assert data["stream"] == train["actual_order"] and data["identity"] == train["identity"]
    assert torch.equal(model.base.weight.cpu(), data["weights"]["base.weight"])
    assert torch.equal(model.base.bias.cpu(), data["weights"]["base.bias"])
    model.load_state_dict(data["weights"])
    split, records, keys = context.lock_validation(args, protocol)
    files = [split / r["views"][0]["file"] for r in records]
    assert all(sha(f) == r["views"][0]["sha256"] for f, r in zip(files, records))

    def predict(paths):
        outputs = []
        for i in range(0, len(paths), BATCH):
            mixture = prior_round.load_mixtures(paths[i:i+BATCH])
            result = readout(forward(model, *feature_pair(detector, mixture)))
            assert result[0].isfinite().all() and result[1].isfinite().all()
            outputs.append([v.cpu().numpy() for v in result])
            if i % 1024 == 0:
                print(arm, "frozen evaluation views", i + len(mixture), "/", len(paths), flush=True)
        return [np.concatenate(stream) for stream in zip(*outputs)]

    hz, prob, state = predict(files)
    path = root / "readout.npz"
    with path.open("xb") as file:
        np.savez(file, hz=hz, prob=prob, state=state)
    publish(path.with_suffix(".json"), dict(sha256=sha(path), head=digest, manifest=protocol["validation"], keys=keys))
    inputs = switch.switch_inputs(args.switch)
    paths = [args.switch / view["file"] for row, _ in inputs for view in row["views"]]
    hz, prob, _ = predict(paths)
    keys = [row["key"] for row, _ in inputs]
    path = root / "switch.npz"
    with path.open("xb") as file:
        np.savez(file, hz=hz, prob=prob, keys=keys)
    publish(path.with_suffix(".json"), dict(sha256=sha(path), head=digest,
                                           manifest=protocol["switch_manifest"], keys=keys))


def near_summary(data):
    result = {k: sum(x[k] for x in data.values())
              for k in ("weak", "strong", "both", "raw_weak", "raw_strong", "raw_both")}
    result["denominator"] = len(data)
    for k in ("weak", "strong", "both", "raw_both"):
        selected = [key for key, x in data.items() if x[k]]
        result[k+"_mothers"] = len({m for m, t in selected})
        result[k+"_recordings"] = len({data[key]["recording"] for key in selected if data[key]["recording"]})
    return result


def changes(old, new):
    return dict(retained=len(old & new), lost=sorted(old - new), new=sorted(new - old))


def switch_summary(result):
    groups = {}
    for bg, group in result["counts"].items():
        rows = [f for row in result["rows"] if row["background"] == bg for f in row["frames"]]
        groups[bg] = dict(group, on_both=sum(not f["on_weak_miss"] and not f["on_strong_miss"] for f in rows))
    return groups


def evaluate(args, protocol):
    split, records, keys = context.lock_validation(args, protocol)
    lock = read(args.out / "protection.json")
    prior = args.previous / "exactly_one"
    old = read(prior / "result.json")
    ref = {bg: {(k, t): v for k, t, v in rows} for bg, rows in lock["near"].items()}
    ref_dup = {(k, t): n for k, t, n in lock["doubles"]}
    ref_switch = read(args.previous / "comparison.json")["switch"]["exactly_one"]
    reference = dict(near={bg: near_summary(rows) for bg, rows in ref.items()},
                     doubles=dict(total=len(ref_dup), duplicates=sum(ref_dup.values())),
                     scores=old["b"]["scores"], recovery=prior_round.recovery_counts(read(prior / "direct-rows.json")),
                     switch=switch_summary(ref_switch), threshold=old["threshold"])
    outcomes, by_frame, duplicates, switches = {}, {}, {}, {}
    inputs = switch.switch_inputs(args.switch)
    for arm in ARMS:
        root = args.out / arm
        if not (root / "result.json").exists():
            control.score(SimpleNamespace(**dict(vars(args), out=root, source_report=True,
                                                num_queries=32, expanded=True)))
        result, hz, keep, rows = switch.checked_query(root, keys, protocol["validation"])
        actual = near_visible(split, records, hz, keep)
        by_frame[arm] = actual
        for bg in actual:
            assert actual[bg].keys() == ref[bg].keys()
        duplicates[arm] = prior_round.double_duplicates(split, records, hz, keep)
        switches[arm] = ranking.switch_score(args, arm, result, inputs)
        outcomes[arm] = dict(near={bg: near_summary(items) for bg,items in actual.items()},
                             scores=result["b"]["scores"], threshold=result["threshold"],
                             doubles=dict(total=len(duplicates[arm]), duplicates=sum(duplicates[arm].values())),
                             recovery=prior_round.recovery_counts(rows), switch=switch_summary(switches[arm]))
        counts = outcomes[arm]["near"]
        assert counts["real"]["weak"] == result["b"]["scores"]["near_real"]["hit"]
        assert counts["synthetic"]["weak"] == result["b"]["scores"]["near_synthetic"]["hit"]
    comparisons = {}
    for name, left, right in (("A_vs_reference", ref, by_frame["A"]),
                               ("B_vs_reference", ref, by_frame["B"]),
                               ("B_vs_A", by_frame["A"], by_frame["B"])):
        comparisons[name] = {bg: {metric: changes(
            {k for k, f in left[bg].items() if f[metric]},
            {k for k, f in right[bg].items() if f[metric]})
            for metric in ("weak", "strong", "both", "raw_both")} for bg in left}
    common = set(ref_dup).intersection(duplicates["A"], duplicates["B"])
    joint = {name: sum(d[k] for k in common) for name, d in dict(reference=ref_dup, **duplicates).items()}
    a, b = (outcomes[arm] for arm in ARMS)
    gates = dict(
        budget=max(x["scores"]["overall"]["fp"] for x in outcomes.values()) <= context.CAP,
        real_double_hit=b["near"]["real"]["both"] > max(a["near"]["real"]["both"], 31),
        off_real=b["switch"]["real"]["off_weak_extra"] <= 19,
        off_synthetic=b["switch"]["synthetic"]["off_weak_extra"] <= 42,
        isolated_hit=b["scores"]["isolated"]["hit"] >= 8106,
        isolated_duplicates=b["scores"]["isolated"]["duplicates"] <= 106,
    )
    publish(args.out / "comparison.json", dict(
        reference=reference, outcomes=outcomes, changes=comparisons,
        common_doubles=dict(frames=len(common), duplicates=joint), doubles_denominator=113445,
        switch_rows=switches, switch_paired=ranking.paired_switch(switches["A"]["rows"], switches["B"]["rows"]),
        gates=gates, owner_pass=all(gates.values()),
    ))


def add_run_paths(parser):
    for name in ("data", "wide", "switch", "prior", "out", "job", "tracker", "lock", "a-rows",
                 "off-audit", "ranking", "reference-archive", "previous", "previous-archive"):
        parser.add_argument("--" + name, type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "prepare", "profile", "fit", "export", "evaluate"))
    parser.add_argument("--arm", choices=ARMS)
    add_run_paths(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = read(args.ranking / "protocol.json")
    if args.mode in ("freeze", "prepare"):
        ds = ranking.datasets(args)
        views, order, _ = ranking.schedule(ds)
        assert protocol["unique"] == views and protocol["order"] == [list(x) for x in order]
        assert protocol["primary_stream"] == control.view_stream(ds, len(ds)) == control.FULL_ORDER
    if args.mode == "freeze":
        freeze(args, protocol)
        return
    assert read(args.out / "protection.json")["protocol"] == sha(args.ranking / "protocol.json")
    if args.mode == "evaluate":
        evaluate(args, protocol)
        return
    detector, model = model_setup(args, protocol)
    if args.mode == "prepare":
        prepare(args, protocol, ds, detector, model)
    elif args.mode == "profile":
        initial_validation(args, protocol, detector, model)
        profile_input(args, protocol, model)
    elif args.mode == "fit":
        assert args.arm in ARMS
        initial_validation(args, protocol, detector, model)
        fit(args, protocol, model, args.arm)
    else:
        export(args, protocol, detector, model, args.arm)


if __name__ == "__main__":
    main()
