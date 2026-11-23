"""Validation-only operating points and one paired evaluation of the frozen data."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from scripts.audit_single_band_scale_development import publish, sha
from scripts.single_band_four_arms import ARMS, build, corpus, load_npz, predict
from scripts.weak_line_recovery_score_challenge import score_one
from src.metrics.single_band_stages import decode, score, target_support


CHECKPOINTS = (600, 1200, 1800, 2400)
THRESHOLDS = tuple(i / 20 for i in range(1, 21))


def data_summary(run, role):
    directory = run / "data" / role
    summary = json.loads((directory/"summary.json").read_text())
    assert summary["passed"] and summary["role"] == role
    assert sha(run/"data/plans.json") == summary["plan_sha256"]
    assert sha(directory/"manifest.json") == summary["model_manifest_sha256"]
    return summary


def checked_checkpoint(run, arm, update):
    path = run/"arms"/arm/f"step-{update}.pt"
    actual = sha(path)
    assert actual == path.with_suffix(".pt.sha256").read_text().split()[0]
    payload = torch.load(path, map_location="cpu")
    assert payload["arm"] == arm and payload["update"] == update
    completion = json.loads((path.parent/"training.json").read_text())
    assert payload["identity"] == completion["identity"] and completion["updates"] == 2400
    assert payload["identity"]["plans"] == sha(run/"data/plans.json")
    for role in ("train", "validation", "test"):
        assert payload["identity"][role] == sha(run/"data"/role/"manifest.json")
    return payload["weights"], actual


def score_rows(predictions, threshold, samples, records, false_limit=None, *, diagnostics=False):
    if not len(predictions) == len(samples) == len(records):
        raise ValueError("prediction, sample and frozen manifest counts differ")
    rows, false = [], 0
    for pred, sample, record in zip(predictions, samples, records):
        row = score(pred, threshold, sample, record)
        row["background"] = record["background"]
        if sample["native_background_unknown"]:
            row["false_tracks"] = None
        else:
            false += row["false_tracks"]
            if false_limit is not None and false > false_limit:
                return None
        groups = record["recording"]
        row["recording"] = groups["encounter"] if groups else None
        if diagnostics:
            frames = record["event"].get("visible", [])
            hz, probability, _ = pred
            hit = target_support(hz, sample["f_hz"], frames)
            accepted = hit & (probability[:, frames] > threshold)
            error = abs(hz[:, frames] - sample["f_hz"][0, frames]) if frames else accepted
            best = np.where(accepted, error, np.inf).min(axis=0, initial=np.inf)
            row["position_errors_hz"] = {str(frame): float(value) for frame, value in zip(frames, best)
                                          if np.isfinite(value)}
        rows.append(row)
    return rows


def totals(rows):
    values = {k: sum(r[k] for r in rows) for k in ("V", "C", "G", "duplicate_neighbor_frames")}
    known_false = [r["false_tracks"] for r in rows if r["false_tracks"] is not None]
    return dict(values, mothers=len(rows), complete_label_mothers=len(known_false),
                false_tracks=sum(known_false) if known_false else None,
                outcomes=dict(Counter(r["outcome"] for r in rows if r["outcome"] is not None)))


def select(run, arm):
    formal = data_summary(run, "validation")
    data_summary(run, "test")
    records, samples = corpus(run/"data/validation")
    count = sum(not s["native_background_unknown"] for s in samples)
    assert count == formal["false_scoring_denominator"]
    limit = count // 4
    model = build(arm)
    best_rank, best, history = None, None, []
    for update in CHECKPOINTS:
        weights, digest = checked_checkpoint(run, arm, update)
        model.load_state_dict(weights)
        predictions = predict(model, samples)
        for threshold in reversed(THRESHOLDS):
            rows = score_rows(predictions, threshold, samples, records, false_limit=limit)
            if rows is None:
                history.append(dict(update=update, threshold=threshold, budget_pass=False))
                continue
            ordinary = totals([r for r in rows if r["group"] != "challenge"])
            total = totals(rows)
            rank = (ordinary["G"], ordinary["outcomes"].get("correct", 0),
                    -total["false_tracks"], threshold, -update)
            result = dict(update=update, checkpoint_sha256=digest, threshold=threshold,
                          validation_manifest_sha256=formal["model_manifest_sha256"],
                          false_limit=limit, total=total, reference=ordinary, budget_pass=True)
            history.append(result)
            if best_rank is None or rank > best_rank:
                best_rank, best = rank, result
        print(arm, "validation", update, flush=True)
    assert best is not None
    publish(run/"arms"/arm/"validation.json", history)
    publish(run/"arms"/arm/"best.json", best)


def challenge_cases(directory, records):
    for record in records:
        if record["request"]["group"] != "challenge":
            continue
        key = record["key"]
        row = json.loads((directory/"rows"/(key+".json")).read_text())
        matched = row["status"]["challenge"]
        if not matched["passed"]:
            continue
        manifest = json.loads((directory/"challenge_cases"/key/"manifest.json").read_text())
        samples = []
        for condition in ("reference", "move", "swap"):
            view = manifest["files"][condition]
            path = directory/view["file"]
            assert sha(path) == view["sha256"]
            samples.append(load_npz(path))
        p = record["request"]["p"]
        start = min(p["onset_s"], p["move_onset_s"]) - p["fall_s"]
        end = max(p["onset_s"], p["move_onset_s"], p["swap_onset_s"]) + max(
            p["duration_s"]+2, p["move_duration_s"]) + max(p["rise_s"], p["neighbor_rise_s"])
        case = dict(key=key, direction=p["direction"], anchor=np.all(
                    [s["attribution_valid"] for s in samples], axis=0), centers=samples[0]["centers_s"],
                    start=start, end=end, frames=np.array(matched["matched_frames"]), conditions=samples)
        yield case, samples, record


def test_arm(run, arm):
    val = data_summary(run, "validation")
    formal = data_summary(run, "test")
    # Verify and record every validation lock before opening test spectra.
    locks = {name: json.loads((run/"arms"/name/"best.json").read_text()) for name in ARMS}
    training = [json.loads((run/"arms"/name/"training.json").read_text()) for name in ARMS]
    assert len({row["stream"] for row in training}) == 1 and all(row["updates"] == 2400 for row in training)
    assert all(row["identity"] == training[0]["identity"] for row in training)
    assert all(best["validation_manifest_sha256"] == val["model_manifest_sha256"] for best in locks.values())
    assert all(best["total"]["false_tracks"] <= best["false_limit"] for best in locks.values())
    with (run/".operating-points.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish(run/"operating-points.json", locks)
    best = locks[arm]
    weights, digest = checked_checkpoint(run, arm, best["update"])
    assert digest == best["checkpoint_sha256"]
    model = build(arm)
    model.load_state_dict(weights)
    directory = run/"data/test"
    records, samples = corpus(directory)
    threshold = best["threshold"]
    predictions = predict(model, samples)
    rows = score_rows(predictions, threshold, samples, records, diagnostics=True)
    saved = run/"arms"/arm/"test-candidates"
    saved.mkdir(exist_ok=True)
    for record, (hz, prob, _) in zip(records, predictions):
        path = saved/(record["key"]+".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                assert np.array_equal(old["hz"], hz, equal_nan=True) and np.array_equal(old["prob"], prob)
            continue
        with NamedTemporaryFile(dir=saved, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, hz=hz, prob=prob)
        temporary.replace(path)
    cases = []
    for case, views, record in challenge_cases(directory, records):
        res = score_one(case, [decode(x, threshold) for x in predict(model, views)])
        res["background"] = record["background"]
        res["recording"] = record["recording"]["encounter"] if record["recording"] else None
        cases.append(res)
    by_group = defaultdict(list)
    for row in rows:
        by_group[(row["group"], row["background"])].append(row)
    report = dict(best=best, test_manifest_sha256=formal["model_manifest_sha256"],
                  groups={"/".join(k): totals(v) for k, v in by_group.items()}, rows=rows, challenge=cases)
    publish(run/"arms"/arm/"test.json", report)
    print(arm, "test complete", len(rows), len(cases), flush=True)


def paired_interval(items):
    units = defaultdict(lambda: [0., 0.])
    for unit, diff, exposure in items:
        units[unit][0] += diff
        units[unit][1] += exposure
    counts = np.asarray(list(units.values()))
    if len(counts) == 0 or counts[:, 1].sum() == 0:
        return None
    rng = np.random.default_rng(20261120)
    sums = counts[rng.integers(len(counts), size=(5000, len(counts)), dtype=np.int32)].sum(axis=1)
    valid = sums[:, 1] > 0
    return dict(delta=float(counts[:, 0].sum()/counts[:, 1].sum()),
                ci95=np.quantile(sums[valid, 0]/sums[valid, 1], [.025, .975]).tolist(),
                denominator=int(counts[:, 1].sum()), units=len(units))


def paired_report(run):
    reports = {arm: json.loads((run/"arms"/arm/"test.json").read_text()) for arm in ARMS}
    assert len({r["test_manifest_sha256"] for r in reports.values()}) == 1
    pairs = {}
    for base, variant in (("pixel", "f"), ("f", "f+h"), ("f+h", "f+q"), ("pixel", "f+q")):
        left, right = reports[base], reports[variant]
        assert [r["key"] for r in left["rows"]] == [r["key"] for r in right["rows"]]
        groups = defaultdict(list)
        for a, b in zip(left["rows"], right["rows"]):
            if a["group"] != "challenge":
                groups[(a["group"], a["background"])].append((a, b))
        result = {}
        for key, items in groups.items():
            unit = lambda row: row["recording"] or row["key"]
            result["/".join(key)] = {
                "candidate": paired_interval([(unit(a), b["C"]-a["C"], a["V"]) for a, b in items]),
                "gated": paired_interval([(unit(a), b["G"]-a["G"], a["V"]) for a, b in items]),
                "recovery": paired_interval([(unit(a), int(b["outcome"] == "correct")-int(a["outcome"] == "correct"),
                                              int(a["outcome"] is not None)) for a, b in items]),
                "wrong_neighbor": paired_interval([(unit(a), int(b["outcome"] == "wrong_neighbor") -
                                                     int(a["outcome"] == "wrong_neighbor"),
                                                     int(a["outcome"] is not None)) for a, b in items]),
                "false_tracks_per_complete_mother": paired_interval([
                    (unit(a), b["false_tracks"]-a["false_tracks"], 1)
                    for a, b in items if a["false_tracks"] is not None and b["false_tracks"] is not None]),
            }
            position = []
            for a, b in items:
                aa, bb = a["position_errors_hz"], b["position_errors_hz"]
                common = sorted(aa.keys() & bb.keys())
                position.append((unit(a), sum(bb[k]-aa[k] for k in common), len(common)))
            result["/".join(key)]["position_absolute_error_common_frames_hz"] = paired_interval(position)
        assert [r["key"] for r in left["challenge"]] == [r["key"] for r in right["challenge"]]
        for direction in (-1, 1):
            for bg in ("synthetic", "real"):
                items = [(a, b) for a, b in zip(left["challenge"], right["challenge"])
                         if a["direction"] == direction and a["background"] == bg]
                true, fake = [], []
                for a, b in items:
                    common = a["errors_by_frame"].keys() & b["errors_by_frame"].keys()
                    if not common:
                        continue
                    delta = np.mean([np.asarray(b["errors_by_frame"][k])-a["errors_by_frame"][k]
                                     for k in sorted(common)], axis=0)
                    key = a["recording"] or a["key"]
                    true.append((key, float(delta[0]), 1))
                    fake.append((key, float(delta[1]), 1))
                result[f"challenge/{direction}/{bg}"] = dict(
                    truth_mothers=len(items), paired_mothers=len(true),
                    true_absolute_error_hz=paired_interval(true),
                    false_absolute_error_hz=paired_interval(fake))
        pairs[f"{variant} minus {base}"] = result
    publish(run/"paired-report.json", dict(
        arms={arm: data["groups"] for arm, data in reports.items()}, pairs=pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test", "report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "report":
        paired_report(args.run)
    elif args.arm is None:
        parser.error("--arm is required for select or test")
    else:
        (select if args.stage == "select" else test_arm)(args.run, args.arm)


if __name__ == "__main__":
    main()
