"""One paired pixel evaluation at the FLDNet paper's fixed working point."""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import single_band_fldnet_baseline as fldnet, single_band_gap_tracking
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_four_arms import load_npz
from scripts.single_band_frame_detection import load_arrays, trial_is_unknown
from scripts.single_band_paper_evaluate import load_weights, read
from scripts.single_band_scale_evaluate import data_summary
from scripts.single_band_scale_train import publish_json
from src.metrics import single_band_stages as stages
from src.model.weak_line_single_band import BAND_START_HZ, GRID_HZ


THRESHOLD = .90
WEIGHTS = {
    "fldnet": "f23ed64ac84ebd9948f8f65cb539d63b50676655799df6a7e7c950f119111a05",
    "dense+h": "dc6884e4d1c8240699177a392ef2d52df4194334cfa1c104ea7bc8e395c601a9",
}


def targets(row, sample):
    frequency, active = sample["f_hz"], sample["activity"]
    position = sample["position_valid"]
    count = row["request"]["line_count"]
    if (frequency.shape != (count, 256) or active.shape != frequency.shape
            or position.shape != frequency.shape or sample["valid"].shape != (256, 256)
            or sample["frequency_origin_hz"] != BAND_START_HZ):
        raise ValueError(f"invalid source or grid labels: {row['key']}")
    source, time = np.nonzero(active & position)
    bins = np.rint(frequency[source, time] - BAND_START_HZ).astype(int)
    if ((bins < 0) | (bins >= 256)).any() or not sample["valid"][time, bins].all():
        raise ValueError(f"positive label outside the frozen known grid: {row['key']}")
    truth = np.zeros((256, 256), dtype=bool)
    truth[time, bins] = True

    # The soft-label mask also preserves fractional target wings. A wing
    # within an unresolved interval cannot become negative under binary labels.
    left, right = np.moveaxis(sample["position_interval_hz"], -1, 0)
    unknown = ((active & ~position)[..., None]
               & (left[..., None] <= GRID_HZ) & (GRID_HZ <= right[..., None])).any(axis=0)
    known = truth | (sample["valid"] & ~unknown)
    weak = np.empty((0, 2), dtype=int)
    if row["request"]["group"] == "natural":
        times = np.asarray(row["event"]["visible"], dtype=int)
        weak = np.column_stack((times, np.rint(frequency[0, times] - BAND_START_HZ).astype(int)))
        if not (active[0, times] & position[0, times]).all() or not truth[tuple(weak.T)].all():
            raise ValueError(f"invalid known weak-frame labels: {row['key']}")
    return truth, known, weak


def pixel_counts(probability, truth, known, weak):
    if (probability.shape != truth.shape or not np.isfinite(probability).all()
            or (probability < 0).any() or (probability > 1).any()):
        raise ValueError("expected a finite probability for each native time-frequency cell")
    predicted = (probability > THRESHOLD) & known
    tp = int(np.count_nonzero(predicted & truth))
    return dict(tp=tp, fn=int(np.count_nonzero(truth)) - tp, fp=int(predicted.sum()) - tp,
                ties=int(np.count_nonzero((probability == THRESHOLD) & known)),
                weak_hit=int(predicted[tuple(weak.T)].sum()))


def complete_cohort(manifest, records):
    selected = []
    test = manifest.parent
    if len(records) != 4640 or len({row["key"] for row in records}) != 4640:
        raise ValueError("test manifest differs from the frozen cohort")
    for index, row in enumerate(records):
        view, = row["views"]
        path = test / view["file"]
        unknown, = load_arrays(path, ("native_background_unknown",))
        if bool(unknown) != trial_is_unknown(row):
            raise ValueError(f"unknown-background flag disagrees with manifest: {row['key']}")
        if unknown:
            continue
        if sha(path) != view["sha256"]:
            raise ValueError(f"frozen view checksum mismatch: {path}")
        truth, known, weak = targets(row, load_npz(path))
        selected.append(dict(index=index, key=row["key"], file=view["file"],
                             line_count=row["request"]["line_count"],
                             natural=row["request"]["group"] == "natural",
                             positive=int(truth.sum()), known=int(known.sum()),
                             weak=len(weak), recovery=row["event"].get("recovered_eligible", False)))
    if len(selected) != 2160:
        raise ValueError("expected exactly 2160 complete-annotation mothers")
    return selected


def freeze(manifest, records, weights, tracker):
    selected = complete_cohort(manifest, records)
    return dict(manifest_sha256=sha(manifest), threshold=THRESHOLD, gate=">", weights=weights,
                scorer_sha256=sha(Path(__file__)), tracker_sha256=sha(tracker), selected=selected)


def summarize(rows, left, right, numerator, denominator, row_indices, *, columns=("fldnet", "dense_h")):
    counts = np.array([[[row[arm][numerator], denominator(row, arm)] for arm in (left, right)]
                       for row in rows], dtype=np.int64)
    totals = counts.sum(axis=0)
    a, b = [float(n / d) if d else None for n, d in totals]
    samples = counts[row_indices].sum(axis=1)
    usable = (samples[:, :, 1] > 0).all(axis=1)
    ratios = samples[usable, :, 0] / samples[usable, :, 1]
    arms = {name: dict(numerator=int(n), denominator=int(d), rate=rate)
            for name, (n, d), rate in zip(columns, totals, (a, b))}
    return dict(arms,
                delta=b-a if a is not None and b is not None else None,
                ci95=np.quantile(ratios[:, 1] - ratios[:, 0], [.025, .975]).tolist()
                if len(ratios) else None, usable_resamples=int(usable.sum()))


def evaluate(args, lock, records, training):
    started = monotonic()
    cache = args.dense / "candidates/test/dense+h"
    receipt = read(cache / "receipt.json")
    scores_path = cache / "predictions.npy"
    if (receipt["manifest_sha256"] != lock["manifest_sha256"]
            or receipt["checkpoint_sha256"] != WEIGHTS["dense+h"]
            or receipt["keys"] != [row["key"] for row in records]
            or receipt["candidates_sha256"] != sha(scores_path)):
        raise ValueError("dense response cache fails its frozen identity check")
    dense = np.load(scores_path, mmap_mode="r", allow_pickle=False)
    if dense.shape != (len(records), 2, 256, 256) or dense.dtype != np.float32:
        raise ValueError("dense cache lacks complete frequency-cell responses")
    model = fldnet.build().eval()
    load_weights(model, args.fldnet, 2400, training["identity"], WEIGHTS["fldnet"])
    tracker = read(args.tracker)
    stages.decode = lambda candidate, threshold: single_band_gap_tracking.decode_gap(
        candidate, threshold, tracker["config"])

    result = []
    selected = lock["selected"]
    directory = args.formal / "data/test"
    for start in range(0, len(selected), 8):
        batch = selected[start:start + 8]
        samples = [load_npz(directory / entry["file"]) for entry in batch]
        mixture = torch.as_tensor(np.stack([sample["mixture"] for sample in samples])).cuda()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            output = model(mixture)
        if output["pixel_logits"].shape != (len(batch), 1, 256, 256):
            raise ValueError("FLDNet response grid mismatch")
        probabilities = output["pixel_logits"][:, 0].float().sigmoid().cpu().numpy()
        for i, (entry, sample, fld) in enumerate(zip(batch, samples, probabilities)):
            index = entry["index"]
            row = records[index]
            truth, known, weak = targets(row, sample)
            result_row = dict(entry, fldnet=pixel_counts(fld, truth, known, weak),
                              **{"dense+h": pixel_counts(dense[index, 1].T, truth, known, weak)})
            if entry["recovery"]:
                for arm, candidate in (("fldnet", stages.candidates(output, i)),
                                       ("dense+h", (dense[index, 0], dense[index, 1], True))):
                    result_row[arm]["recovery"] = stages.score(candidate, THRESHOLD, sample, row)["outcome"]
            result.append(result_row)
        if start % 256 == 0:
            print("mothers scored", len(result), "/", len(selected), flush=True)
    return result, dict(seconds=monotonic()-started, gpu=torch.cuda.get_device_name(),
                        dense_receipt_sha256=sha(cache / "receipt.json"))


def report(rows):
    groups = dict(overall=rows, isolated=[r for r in rows if r["line_count"] == 1],
                  natural_neighbor=[r for r in rows if r["natural"]])
    result = {}
    for group, subset in groups.items():
        indices = np.random.default_rng(20261122).integers(len(subset), size=(5000, len(subset)), dtype=np.int32)
        def metric(numerator, denominator):
            return summarize(subset, "fldnet", "dense+h", numerator, denominator, indices)
        measures = dict(mothers=len(subset), empty_mothers=sum(r["line_count"] == 0 for r in subset),
                        known=sum(r["known"] for r in subset),
                        pd=metric("tp", lambda r, arm: r["positive"]),
                        far=metric("fp", lambda r, arm: r[arm]["tp"]+r[arm]["fp"]))
        if group == "natural_neighbor":
            measures["weak_pd"] = metric("weak_hit", lambda r, arm: r["weak"])
            measures["weak_mothers"] = sum(r["weak"] > 0 for r in subset)
        result[group] = measures
    result["threshold_ties"] = {arm: sum(r[arm]["ties"] for r in rows) for arm in WEIGHTS}
    result["recovery"] = dict(eligible=sum(r["recovery"] for r in rows),
                              **{arm: dict(Counter(r[arm]["recovery"] for r in rows if r["recovery"]))
                                 for arm in WEIGHTS})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    for path in ("formal", "fldnet", "dense", "tracker", "out"):
        parser.add_argument("--" + path, type=Path, required=True)
    args = parser.parse_args()
    manifest = args.formal / "data/test/manifest.json"
    validation = data_summary(args.formal, "validation")
    data_summary(args.formal, "test")
    records = read(manifest)
    tracker = read(args.tracker)
    training = read(args.fldnet / "training.json")
    paths = {"fldnet": args.fldnet / "step-2400.pt", "dense+h": args.dense / "arms/dense+h/step-2400.pt"}
    weights = {arm: sha(path) for arm, path in paths.items()}
    if (weights != WEIGHTS or training["identity"]["test"] != sha(manifest)
            or training["identity"]["code"] != sha(Path(fldnet.__file__))
            or tracker["method"] != "gap" or tracker["false_tracks"] > tracker["false_limit"]
            or tracker["validation_manifest_sha256"] != validation["model_manifest_sha256"]
            or tracker["source_sha256"] != sha(Path(single_band_gap_tracking.__file__))):
        raise ValueError("frozen model, training adapter or tracker identity mismatch")
    lock_path = args.out / "cohort.json"
    if args.stage == "freeze":
        publish_json(lock_path, freeze(manifest, records, weights, args.tracker))
        return
    lock = read(lock_path)
    if (lock["scorer_sha256"] != sha(Path(__file__)) or lock["manifest_sha256"] != sha(manifest)
            or lock["weights"] != weights or lock["tracker_sha256"] != sha(args.tracker)
            or lock["threshold"] != THRESHOLD or lock["gate"] != ">"):
        raise ValueError("paper scoring lock drifted before prediction access")
    if (args.out / "result.json").exists() or (args.out / "inference-started").exists():
        raise FileExistsError("the frozen test response pass was already started")
    (args.out / "inference-started").touch(exist_ok=False)
    rows, runtime = evaluate(args, lock, records, training)
    publish_json(args.out / "mother-counts.json", rows)
    publish_json(args.out / "result.json", dict(report(rows), runtime=runtime, cohort_sha256=sha(lock_path)))


if __name__ == "__main__":
    main()
