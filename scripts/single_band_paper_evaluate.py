"""Score additional single-band baselines with the original validation contract."""

import argparse
from collections import defaultdict
from functools import partial
from importlib import import_module
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from scripts import single_band_scale_evaluate as frozen
from scripts.audit_single_band_scale_development import publish, sha
from scripts.single_band_scale_evaluate_fast import ParallelRows, bounded_link
from scripts.single_band_scale_train import checked_data
from src.metrics import single_band_stages as stages


STREAM = "d79463aa440e884b7c5ca36e91cdb69630976798c18a5ea1cc068d5fbf4bcac4"
ARMS = ("fldnet", "mdl")


def read(path):
    return json.loads(path.read_text())


def validation_rank(reference, total, threshold, update):
    return (reference["G"], reference["outcomes"].get("correct", 0),
            -total["false_tracks"], threshold, -update)


def freeze_identity(formal, arm_dir, adapter, tracker):
    _, data = checked_data(formal)
    done = read(arm_dir / "training.json")
    adapter_sha = sha(Path(adapter.__file__))
    required = ("plans", "train", "validation", "test", "seed", "batch", "updates")
    if (done["updates"] != 2400 or done["stream"] != STREAM
            or done["identity"]["code"] != adapter_sha
            or any(done["identity"][key] != data[key] for key in required)):
        raise ValueError("training completion does not match the adapter and original input stream")
    policy = read(tracker)
    if (policy["validation_manifest_sha256"] != data["validation"]
            or policy["false_limit"] != 540):
        raise ValueError("tracker lock did not use the frozen validation budget")
    if policy["method"] == "original":
        stages.link_candidates = bounded_link
        decoder_source = sha(Path(__file__).with_name("single_band_scale_evaluate_fast.py"))
    elif policy["method"] == "gap" and policy["false_tracks"] <= policy["false_limit"]:
        from scripts import single_band_gap_tracking
        decoder_source = sha(Path(single_band_gap_tracking.__file__))
        if policy.get("decoder_sha256", decoder_source) != decoder_source:
            raise ValueError("gap decoder differs from its validation lock")
        stages.decode = partial(single_band_gap_tracking.decode_gap, config=policy["config"])
    else:
        raise ValueError("tracker is neither the original fallback nor a validated gap linker")
    identity = dict(tracker_sha256=sha(tracker), tracker=policy["method"],
                    decoder_sha256=decoder_source, adapter_sha256=adapter_sha,
                    validation_manifest_sha256=data["validation"], test_manifest_sha256=data["test"],
                    stream=STREAM)
    return identity, done["identity"]


def load_weights(model, directory, update, identity, expected=None):
    checkpoint = directory / f"step-{update}.pt"
    digest = sha(checkpoint)
    if (digest != checkpoint.with_suffix(".pt.sha256").read_text().split()[0]
            or (expected is not None and expected != digest)):
        raise ValueError(f"checkpoint digest mismatch: {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu")
    if saved["update"] != update or saved["identity"] != identity:
        raise ValueError(f"checkpoint provenance mismatch: {checkpoint}")
    model.load_state_dict(saved["weights"])
    return digest


def predict(adapter, model, samples):
    """Provide only the mixed spectrogram to each prediction path."""
    predictions = adapter.predict(model, [{"mixture": item["mixture"]} for item in samples])
    if len(predictions) != len(samples) or any(
            not pixel or hz.ndim != 2 or hz.shape != prob.shape or hz.shape[1] != 256
            for hz, prob, pixel in predictions):
        raise ValueError("adapter output must be framewise candidates on the common 256-frame input")
    return predictions


def select(adapter, model, formal, arm_dir, identity, training_identity, pool):
    records, samples = frozen.corpus(formal / "data/validation")
    if sum(not s["native_background_unknown"] for s in samples) != 2160:
        raise ValueError("unexpected complete-label validation count")
    directory = arm_dir / "validation-checkpoints"
    directory.mkdir(exist_ok=True)
    history = []
    for update in frozen.CHECKPOINTS:
        result_path = directory / f"step-{update}.json"
        if result_path.exists():
            cached = read(result_path)
            digest = sha(arm_dir / f"step-{update}.pt")
            if (cached["identity"] != identity or cached["checkpoint_sha256"] != digest
                    or tuple(row["threshold"] for row in cached["history"]) != frozen.THRESHOLDS[::-1]):
                raise ValueError(f"validation cache provenance differs: {result_path}")
            history.extend(cached["history"])
            continue
        digest = load_weights(model, arm_dir, update, training_identity)
        predictions = predict(adapter, model, samples)
        maximum_probability = max(float(np.max(prob, initial=0)) for _, prob, _ in predictions)
        scores = []
        for threshold in reversed(frozen.THRESHOLDS):
            result = dict(update=update, threshold=threshold, checkpoint_sha256=digest)
            rows = pool(predictions, threshold, samples, records, false_limit=540)
            result["budget_pass"] = rows is not None
            if rows is not None:
                reference = frozen.totals([r for r in rows if r["group"] != "challenge"])
                total = frozen.totals(rows)
                result.update(reference=reference, total=total,
                              has_gated_candidates=maximum_probability > threshold)
            scores.append(result)
        publish(result_path, dict(identity=identity, checkpoint_sha256=digest, history=scores))
        history.extend(scores)
        print("validation checkpoint complete", update, flush=True)
    compliant = [row for row in history if row["budget_pass"]]
    if not compliant:
        raise ValueError("no validation operating point passed the false-track budget")
    best = max(compliant, key=lambda row: validation_rank(
        row["reference"], row["total"], row["threshold"], row["update"]))
    publish(arm_dir / "validation.json", history)
    publish(arm_dir / "best.json", {**best, **identity, "false_limit": 540})


def single_fragments(tracks, sample):
    """Count extra disjoint IDs with two unique valid supports on the sole source."""
    truth = sample["f_hz"][0]
    ids, times = np.nonzero(np.isfinite(tracks))
    err = np.abs(tracks[ids, times] - truth[times])
    support = np.flatnonzero((err <= .75) & sample["position_valid"][0, times]
                             & sample["activity"][0, times])
    ordered = support[np.argsort(err[support], kind="stable")]
    first = np.unique(times[ordered], return_index=True)[1]
    n_tracks = int((np.bincount(ids[ordered[first]], minlength=len(tracks)) >= 2).sum())
    return max(0, n_tracks - 1)


def complete_controls(rows, samples=None, predictions=None, threshold=None):
    empty = [r for r in rows if r["group"] == "background" and r["false_tracks"] is not None]
    single = [i for i, r in enumerate(rows) if r["group"] == "single" and r["false_tracks"] is not None]
    result = dict(empty_mothers=len(empty), empty_false_tracks=sum(r["false_tracks"] for r in empty),
                  single_mothers=len(single), single_false_tracks=sum(rows[i]["false_tracks"] for i in single))
    if predictions is not None:
        for i in single:
            rows[i]["single_extra_fragments"] = single_fragments(stages.decode(predictions[i], threshold),
                                                                samples[i])
    if single and all("single_extra_fragments" in rows[i] for i in single):
        splits = [rows[i]["single_extra_fragments"] for i in single]
        result.update(split_mothers=sum(n > 0 for n in splits), extra_fragments=sum(splits))
    return result


def reference_controls(formal, name, rows, manifest):
    arm = formal / "arms" / name
    report = read(arm / "best.json")
    for row, record in zip(rows, manifest):
        if row["group"] != "single" or row["false_tracks"] is None:
            continue
        view = record["views"][0]
        sample_path = formal / "data/test" / view["file"]
        if sha(sample_path) != view["sha256"]:
            raise ValueError(f"control sample digest mismatch: {sample_path}")
        with np.load(sample_path, allow_pickle=False) as sample, np.load(
                arm / "test-candidates" / (row["key"] + ".npz"), allow_pickle=False) as saved:
            prediction = (saved["hz"], saved["prob"], name == "pixel")
            tracks = stages.decode(prediction, report["threshold"])
            row["single_extra_fragments"] = single_fragments(tracks, sample)
    return complete_controls(rows)


def save_candidates(directory, records, predictions):
    directory.mkdir(exist_ok=True)
    for record, (hz, prob, _) in zip(records, predictions):
        destination = directory / (record["key"] + ".npz")
        if destination.is_file():
            with np.load(destination, allow_pickle=False) as saved:
                if not (np.array_equal(saved["hz"], hz, equal_nan=True)
                        and np.array_equal(saved["prob"], prob)):
                    raise ValueError(f"candidate replay differs: {destination}")
            continue
        with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, hz=hz, prob=prob)
        temporary.replace(destination)


def test(adapter, model, formal, arm_dir, identity, training_identity, pool):
    best = read(arm_dir / "best.json")
    if not best["budget_pass"] or any(best[key] != value for key, value in identity.items()):
        raise ValueError("evaluation differs from the validation lock")
    load_weights(model, arm_dir, best["update"], training_identity, best["checkpoint_sha256"])
    records, samples = frozen.corpus(formal / "data/test")
    predictions = predict(adapter, model, samples)
    rows = pool(predictions, best["threshold"], samples, records, diagnostics=True)
    save_candidates(arm_dir / "test-candidates", records, predictions)
    controls = complete_controls(rows, samples, predictions, best["threshold"])
    groups = defaultdict(list)
    for row in rows:
        groups[f'{row["group"]}/{row["background"]}'].append(row)
    total = frozen.totals(rows)
    if total["complete_label_mothers"] != 2160:
        raise ValueError("unexpected complete-label test count")
    publish(arm_dir / "test.json", dict(best=best, test_manifest_sha256=identity["test_manifest_sha256"],
            total=total, budget_pass=total["false_tracks"] <= 540, controls=controls,
            groups={key: frozen.totals(value) for key, value in groups.items()}, rows=rows))


def paired(base_rows, other_rows):
    if [r["key"] for r in base_rows] != [r["key"] for r in other_rows]:
        raise ValueError("cannot pair different or reordered mothers")
    results = {}
    for key in sorted({(r["group"], r["background"]) for r in base_rows}):
        left, right = zip(*[(a, b) for a, b in zip(base_rows, other_rows)
                            if (a["group"], a["background"]) == key])
        if any(a["V"] != b["V"] or a["recording"] != b["recording"]
               or (a["outcome"] is None) != (b["outcome"] is None) for a, b in zip(left, right)):
            raise ValueError("comparison uses different truth exposure")
        unit = lambda r: r["recording"] or r["key"]
        result = dict(base=frozen.totals(left), other=frozen.totals(right))
        for name in ("correct", "wrong_neighbor"):
            result[name] = frozen.paired_interval([
                (unit(a), int(b["outcome"] == name) - int(a["outcome"] == name), 1)
                for a, b in zip(left, right) if a["outcome"] is not None])
        for name in ("C", "G"):
            result[name] = frozen.paired_interval([
                (unit(a), b[name] - a[name], a["V"]) for a, b in zip(left, right)])
        result["false_tracks"] = frozen.paired_interval([
            (unit(a), b["false_tracks"] - a["false_tracks"], 1) for a, b in zip(left, right)
            if a["false_tracks"] is not None and b["false_tracks"] is not None])
        results["/".join(key)] = result
    return results


def report(formal, reports, out):
    digest = frozen.data_summary(formal, "test")["model_manifest_sha256"]
    paths = dict(pixel=formal/"arms/pixel/test.json", hann=formal/"arms/f+h/test.json")
    for name, path in reports:
        if name in paths:
            raise ValueError(f"duplicate report name {name}")
        paths[name] = Path(path)
    results = {name: read(path) for name, path in paths.items()}
    if any(result["test_manifest_sha256"] != digest for result in results.values()):
        raise ValueError("test manifest differs")
    manifest = read(formal/"data/test/manifest.json")
    keys = [row["key"] for row in manifest]
    for name, result in results.items():
        if keys != [row["key"] for row in result["rows"]]:
            raise ValueError(f"test order differs: {name}")
    base, hann = results["pixel"]["rows"], results["hann"]["rows"]
    stages.link_candidates = bounded_link
    controls = dict(pixel=reference_controls(formal, "pixel", base, manifest),
                    hann=reference_controls(formal, "f+h", hann, manifest))
    complete = {name: dict(controls=controls.get(name) or result.get("controls") or
                           complete_controls(result["rows"]), total=frozen.totals(result["rows"]))
                for name, result in results.items()}
    pairs = {"hann_minus_pixel": paired(base, hann)}
    for name, result in results.items():
        if name in ("pixel", "hann"):
            continue
        pairs[f"{name}_minus_pixel"] = paired(base, result["rows"])
        pairs[f"hann_minus_{name}"] = paired(result["rows"], hann)
        if name != "pixel_gap" and "pixel_gap" in results:
            pairs[f"{name}_minus_pixel_gap"] = paired(results["pixel_gap"]["rows"], result["rows"])
    publish(out, dict(test_manifest_sha256=digest, methods=complete, pairs=pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test", "report"))
    parser.add_argument("--formal", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--arm-dir", type=Path)
    parser.add_argument("--tracker-lock", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--report", nargs=2, metavar=("NAME", "PATH"), action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "report":
        if args.out is None or args.out.exists():
            parser.error("report needs a new --out path")
        report(args.formal, args.report, args.out)
        return
    if args.arm is None or args.arm_dir is None or args.tracker_lock is None or args.workers < 1:
        parser.error("evaluation needs --arm, --arm-dir, --tracker-lock and positive workers")
    artifact = args.arm_dir / ("best.json" if args.stage == "select" else "test.json")
    if artifact.exists():
        parser.error(f"stage already completed: {artifact}")
    adapter = import_module(f"scripts.single_band_{args.arm}_baseline")
    identity, training_identity = freeze_identity(args.formal, args.arm_dir, adapter, args.tracker_lock)
    model = adapter.build()
    pool = ParallelRows(args.workers)
    try:
        (select if args.stage == "select" else test)(
            adapter, model, args.formal, args.arm_dir, identity, training_identity, pool)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
