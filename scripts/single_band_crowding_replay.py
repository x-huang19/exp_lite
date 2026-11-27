"""Replay the four archived operating points on the audited crowding challenge."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from scripts import direct_line_query_owner as owner
from scripts import single_band_fldnet_baseline as fldnet
from scripts.audit_single_band_scale_development import publish, sha
from scripts.direct_line_query_switch import grade_pair
from scripts.single_band_crowding import MIN_FRAMES, MIN_MOTHERS, VERSION, VIEWS, read
from scripts.single_band_frame_detection import TOLERANCE_HZ, assign_reports
from scripts.single_band_scale_evaluate import paired_interval
from scripts.single_band_scale_train import BATCH
from src.model.single_band_dense_hann import dense_hann_candidates


METHODS = ("fld", "dense", "A", "aligned")
PAIR_METRICS = ("weak", "both", "raw_both", "off_weak_extra", "switch")


def reports(hz, score, cut):
    keep = np.isfinite(hz) & (hz >= 30) & (hz <= 285)
    return np.where(keep & (score > cut), hz, np.nan)


def load_models(node, archive, lock):
    args = SimpleNamespace(job=node/"single-band-dense-hann-20261122a", prior=node/"direct-line-query-switch-20261123a",
                           ranking=node/"direct-line-query-ranking-20261123a", previous=node/"direct-line-query-exactly-one-20261124a")
    protocol = read(args.ranking / "protocol.json")
    assert protocol["shared_base"] == lock["weights"]["dense"]
    detector, template = owner.model_setup(args, protocol)
    direct = {}
    dirs = dict(A=node/"direct-line-query-owner-20261124a/A",
                aligned=node/"direct-line-query-observability-20261124a/attempt-2/aligned")
    for m, path in dirs.items():
        checkpoint = path / "step-10176.pt"
        receipt = read(path / "result.json")
        assert receipt["head"] == lock["weights"][m] == sha(checkpoint)
        assert receipt["threshold"] == lock["thresholds"][m]
        direct[m] = deepcopy(template)
        direct[m].load_state_dict(torch.load(checkpoint, map_location="cpu")["weights"])
        direct[m].eval()
        assert direct[m].query.query.shape[0] == 32
    checkpoint = archive/"weak-line-paper-fldnet-20261121a/step-2400.pt"
    assert sha(checkpoint) == lock["weights"]["fld"]
    fd = fldnet.build()
    fd.load_state_dict(torch.load(checkpoint, map_location="cpu")["weights"])
    return detector, direct, fd.eval(), dirs, protocol


def query_predictions(detector, models, batch):
    feature = owner.feature_pair(detector, torch.from_numpy(batch).cuda())
    return {name: tuple(v.cpu().numpy() for v in owner.readout(owner.forward(model, *feature))[:2])
            for name, model in models.items()}


def baseline_predictions(detector, fld, sample):
    # Archived FLD and dense candidates used batch one.
    hz, prob, _ = fldnet.predict(fld, [dict(mixture=sample)])[0]
    with torch.autocast("cuda", dtype=torch.float16):
        h, p = dense_hann_candidates(detector(torch.from_numpy(sample[None]).cuda()))
    return dict(fld=(hz, prob), dense=(h[0].cpu().numpy(), p[0].cpu().numpy()))


def verify_replay(node, archive, detector, models, fld, dirs, protocol, cuts):
    split = node / "weak-line-data-scale-formal-20261120a/data/validation"
    manifest = split / "manifest.json"
    assert sha(manifest) == protocol["validation"]
    refs = read(manifest)[:BATCH]
    specs = []
    for row in refs:
        info = row["views"][0]
        path = split / info["file"]
        assert sha(path) == info["sha256"]
        with np.load(path, allow_pickle=False) as z:
            specs.append(z["mixture"])
    output = query_predictions(detector, models, np.stack(specs))
    for m, path in dirs.items():
        with np.load(path/"readout.npz", allow_pickle=False) as z:
            for field, value in zip(("hz", "prob"), output[m]):
                np.testing.assert_array_equal(value, z[field][:BATCH])
    check = archive / "query-case-atlas-20261123a/inputs/ship2_readout.npz"
    with np.load(check, allow_pickle=False) as z:
        base = baseline_predictions(detector, fld, z["spec"][None])
        for m, key in (("fld", "fld"), ("dense", "gap")):
            current = reports(*base[m], cuts[m])
            for a, b in zip(current.T, z[key].T):
                np.testing.assert_array_equal(np.sort(a[np.isfinite(a)]), np.sort(b[np.isfinite(b)]))
    return dict(query=[r["key"] for r in refs], baselines=sha(check))


def sample_arrays(path):
    fields = ("mixture", "f_hz", "activity", "position_valid", "position_interval_hz", "native_background_unknown")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in fields}


def score_view(sample, hz, prob, cut):
    truth = sample["f_hz"]
    visible = sample["activity"] & sample["position_valid"]
    unresolved = sample["activity"] & ~visible
    assert not sample["native_background_unknown"]
    gated = reports(hz, prob, cut)
    raw = reports(hz, prob, -np.inf)
    frames = truth.shape[1]
    hits, raw_both = np.zeros_like(visible), np.zeros(frames, dtype=bool)
    fp, duplicate, ignored = 0, 0, 0
    for t in range(frames):
        hits[:, t], rest = assign_reports(truth[:, t], visible[:, t], gated[:, t])
        raw_hits, _ = assign_reports(truth[:, t], visible[:, t], raw[:, t])
        raw_both[t] = raw_hits[:2].all()
        low, high = sample["position_interval_hz"][unresolved[:, t], t].T
        in_unknown = ((low[:, None] <= rest) & (high[:, None] >= rest)).any(axis=0)
        known = rest[~in_unknown]
        fp += len(known)
        ignored += int(in_unknown.sum())
        duplicate += int((abs(truth[visible[:, t], t, None] - known) <= TOLERANCE_HZ).any(axis=0).sum())
    multi = visible.sum(0) >= 5
    counts = dict(known_fp=fp, duplicates=duplicate, ignored=ignored, frames=frames,
                  sources=int(visible.sum()), hits=int(hits.sum()), multi_frames=int(multi.sum()),
                  all_multi_hits=int(((hits == visible).all(0) & multi).sum()))
    return gated, hits, raw_both, counts


def score_family(row, samples, output, thresholds):
    result = {}
    common = np.asarray(row["common"], dtype=int)
    for method in thresholds:
        result[method] = {}
        for i, name in enumerate(VIEWS):
            on, off = samples[2*i:2*i+2]
            hz_on, prob_on = output[method][2*i]
            hz_off, prob_off = output[method][2*i+1]
            g_on, hits, before, on_counts = score_view(on, hz_on, prob_on, thresholds[method])
            g_off, _, _, off_counts = score_view(off, hz_off, prob_off, thresholds[method])
            grades = grade_pair(g_on, g_off, on["f_hz"], common,
                                on_valid=on["activity"] & on["position_valid"],
                                off_valid=off["activity"] & off["position_valid"])
            result[method][name] = dict(on=on_counts, off=off_counts,
                                       weak=hits[0, common].sum().item(),
                                       both=hits[:2, common].all(0).sum().item(),
                                       raw_both=before[common].sum().item(),
                                       off_weak_extra=sum(k["off_weak_extra"] for k in grades),
                                       switch=sum(k["success"] for k in grades),
                                       common_frames=dict(weak=common[hits[0, common]].tolist(),
                                                          both=common[hits[:2, common].all(0)].tolist(),
                                                          raw_both=common[before[common]].tolist(),
                                                          off_weak_extra=[int(k["frame"]) for k in grades if k["off_weak_extra"]],
                                                          switch=[int(k["frame"]) for k in grades if k["success"]]))
    return result


def summarize(rows):
    joint = [(r["key"], len(r["common"])) for r in rows]
    n = sum(n for _, n in joint)
    passing = n >= MIN_FRAMES and sum(k > 0 for _, k in joint) >= MIN_MOTHERS
    def interval(values, frames):
        return paired_interval((row["key"], value, count)
                               for row, value, count in zip(rows, values, frames))
    def delta(rows_of_metrics, field, new, old):
        return interval([values[new][field] - values[old][field] for values in rows_of_metrics],
                        [size for _, size in joint]) if passing else None
    phy = [len(r["physical"]) for r in rows]
    result = dict(mothers=len(rows), joint_frames=n, joint_mothers=sum(k > 0 for _, k in joint),
                  physical=sum(phy), coverage={k:sum(len(r["available"][k]) for r in rows) for k in VIEWS},
                  coverage_delta={f"{new}-{old}": interval(
                      [len(r["available"][new]) - len(r["available"][old]) for r in rows], phy)
                      for new, old in (("far", "sparse"), ("near", "far"))},
                  gate_passed=passing, methods={})
    for method in METHODS:
        per_mother = [row["metrics"][method] for row in rows]
        metrics = {name:{field:sum(p[name][field] for p in per_mother) for field in PAIR_METRICS}
                   for name in VIEWS}
        for name in VIEWS:
            for state in ("on", "off"):
                keys = per_mother[0][name][state]
                metrics[name][state] = {k:sum(p[name][state][k] for p in per_mother) for k in keys}
        result["methods"][method] = dict(views=metrics, paired={
            f"{new}-{old}": {field:delta(per_mother, field, new, old) for field in PAIR_METRICS}
            for new, old in (("far", "sparse"), ("near", "far"))})
    return result


@torch.inference_mode()
def replay(out, node, archive):
    manifest_path = out / "manifest.json"
    manifest = read(manifest_path)
    assert manifest["version"] == VERSION and manifest["passed"]
    assert sha(out/"plan.json") == manifest["plan_sha256"]
    if (out/"candidates").exists() or (out/"evaluation.json").exists():
        raise FileExistsError("crowding replay already started")
    frozen = archive/"direct-query-four-method-comparison-20261124a/native.json"
    lock = read(frozen)
    t0 = monotonic()
    torch.set_num_threads(1)
    detector, models, fld, dirs, protocol = load_models(node, archive, lock)
    cuts = lock["thresholds"]
    parity = verify_replay(node, archive, detector, models, fld, dirs, protocol, cuts)
    publish(out/"replay-lock.json", dict(frozen_sha256=sha(frozen), weights=lock["weights"], thresholds=cuts,
                                        data_sha256=sha(manifest_path), parity=parity, batch_query=BATCH,
                                        batch_baselines=1, device=torch.cuda.get_device_name(0),
                                        torch_version=torch.__version__))
    print("frozen replay parity passed", parity, flush=True)
    candidates = out / "candidates"
    candidates.mkdir()
    records = manifest["rows"]
    scored = []
    for i in range(0, len(records), 4):
        group = records[i:i+4]
        entries = [view for row in group for view in row["views"]]
        assert len(entries) % BATCH == 0
        samples = []
        for entry in entries:
            path = out / "data" / entry["file"]
            assert sha(path) == entry["sha256"]
            samples.append(sample_arrays(path))
        predictions = {m: [] for m in METHODS}
        for j in range(0, len(samples), BATCH):
            chunk = samples[j:j+BATCH]
            query = query_predictions(detector, models, np.stack([s["mixture"] for s in chunk]))
            for m, (hz, prob) in query.items():
                predictions[m].extend(zip(hz, prob))
            for s in chunk:
                for m, val in baseline_predictions(detector, fld, s["mixture"]).items():
                    predictions[m].append(val)
        for j, row in enumerate(group):
            portion = slice(j*6, (j+1)*6)
            pred = {m: values[portion] for m, values in predictions.items()}
            fields = {f"{m}_{v['kind']}_{v['state']}_{k}": x
                      for m, values in pred.items() for v, pair in zip(row["views"], values)
                      for k, x in zip(("hz", "prob"), pair)}
            path = candidates / f"{row['key']}.npz"
            with path.open("xb") as handle:
                np.savez_compressed(handle, **fields)
            scored.append(dict(row, metrics=score_family(row, samples[portion], pred, cuts),
                               predictions_sha256=sha(path)))
        print("scored mothers", len(scored), "elapsed seconds", round(monotonic()-t0, 1), flush=True)
    groups = {"all": scored}
    for field in ("tier", "core", "near_gap", "background"):
        for label in sorted({r[field] for r in scored}):
            groups[f"{field}/{label}"] = [r for r in scored if r[field] == label]
    for tier in ("5-9", "10-17"):
        for gap in ("tight", "moderate"):
            groups[f"tier/{tier}/{gap}"] = [r for r in scored if r["tier"] == tier and r["near_gap"] == gap]
    publish(out/"evaluation.json", dict(rows=scored, groups={k:summarize(v) for k,v in groups.items()},
                                        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                                        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                                        seconds=monotonic()-t0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "node", "archive"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    replay(args.out, args.node, args.archive)


if __name__ == "__main__":
    main()
