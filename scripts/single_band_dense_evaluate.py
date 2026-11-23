"""Select both frame thresholds on validation and evaluate locked dense/four-slot arms."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from scripts import single_band_frame_detection as frame
from scripts.audit_single_band_scale_development import sha
from scripts.single_band_four_arms import build
from scripts.single_band_paper_evaluate import read
from scripts.single_band_scale_evaluate import paired_interval
from scripts.single_band_scale_train import publish_json
from src.model.single_band_dense_hann import DENSE_HANN, dense_hann_candidates
from src.model.single_band_tracks import SLOTS


ARMS = ("f+h", DENSE_HANN)


def checked_training(job, protocol):
    runs = {arm: read(job/"arms"/arm/"training.json") for arm in ARMS}
    for arm, run in runs.items():
        identity = run["identity"]
        if (identity["protocol_sha256"] != sha(job/"protocol.json")
                or any(identity[k] != v for k, v in protocol["roles"].items())
                or (run["updates"], run["seed"], run["batch"]) != (2400, 42, 8)
                or identity["readout"] != arm):
            raise ValueError("training receipt differs from the frozen matched protocol")
    if runs[ARMS[0]]["stream"] != runs[ARMS[1]]["stream"]:
        raise ValueError("models consumed a different sample stream")
    return runs


def checked_weights(job, arm, training):
    path = job/"arms"/arm/"step-2400.pt"
    digest = sha(path)
    if digest != path.with_suffix(".pt.sha256").read_text().strip():
        raise ValueError(f"checkpoint checksum mismatch: {arm}")
    payload = torch.load(path, map_location="cpu")
    if (payload["arm"] != arm or payload["update"] != 2400
            or payload["identity"] != training["identity"] or payload["stream"] != training["stream"]):
        raise ValueError(f"checkpoint identity mismatch: {arm}")
    return digest, payload["weights"]


def predict_once(directory, checkpoint, arm, files, keys, receipt):
    manifest = directory/"receipt.json"
    if not manifest.exists():
        if directory.exists():
            raise FileExistsError(f"partial candidate cache: {directory}")
        started = monotonic()
        directory.mkdir(parents=True)
        model = build(arm).eval()
        model.load_state_dict(checkpoint)
        shape = (len(files), 2, 256 if arm == DENSE_HANN else SLOTS, 256)
        table = np.lib.format.open_memmap(directory/"predictions.npy", mode="w+", dtype=np.float32, shape=shape)
        with torch.inference_mode():
            for start in range(0, len(files), 8):
                mixture = np.stack([frame.load_arrays(path, ("mixture",))[0] for path in files[start:start+8]])
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(torch.from_numpy(mixture).cuda())
                if arm == DENSE_HANN:
                    hz, p = dense_hann_candidates(out)
                else:
                    hz, p = out["f_hz"], out["activity_logits"].sigmoid()
                if not bool(torch.isfinite(hz).all() & torch.isfinite(p).all()):
                    raise ValueError(f"nonfinite predictions at {arm}/{start}")
                table[start:start+len(mixture), 0] = hz.cpu().numpy()
                table[start:start+len(mixture), 1] = p.cpu().numpy()
                if start % 512 == 0:
                    print(arm, directory.parent.name, start + len(mixture), "/", len(files), flush=True)
        table.flush()
        del table, model
        torch.cuda.empty_cache()
        publish_json(manifest, dict(**receipt, keys=keys, seconds=monotonic()-started,
                                    candidates_sha256=sha(directory/"predictions.npy")))
    saved = read(manifest)
    if (any(saved[k] != v for k, v in receipt.items()) or saved["keys"] != keys
            or saved["candidates_sha256"] != sha(directory/"predictions.npy")):
        raise ValueError("candidate cache provenance differs")
    return np.load(directory/"predictions.npy", mmap_mode="r", allow_pickle=False)


def false_point_floor(records, samples, candidates, cap):
    """Below this score, certain unmatched known points alone exceed the cap."""
    biggest = np.empty(0, dtype=np.float32)
    for r, sample, (hz, p) in zip(records, samples, candidates):
        if frame.trial_is_unknown(r):
            continue
        _, _, _, scores, distance, known, _ = frame.prepare(r, sample, hz, p)
        forbidden = known & (distance > frame.TOLERANCE_HZ).all(axis=0)
        biggest = np.concatenate([biggest, scores[forbidden]])
        if len(biggest) > cap + 1:
            biggest = np.partition(biggest, -(cap+1))[-(cap+1):]
    return float(biggest.min()) if len(biggest) == cap+1 else 0.


def standard(run, job, protocol, weights, split, locks):
    records, samples, digest = frame.read_labels(run, split)
    if digest != protocol["roles"][split]:
        raise ValueError("scoring split differs from the protocol")
    paths = [run/"data"/split/r["views"][0]["file"] for r in records]
    keys = [r["key"] for r in records]
    cap = protocol["validation_false_points"] if locks is None else None
    result, all_rows = {}, {}
    for arm, (ckpt, state) in weights.items():
        predictions = predict_once(job/"candidates"/split/arm, state, arm, paths, keys,
                                   dict(checkpoint_sha256=ckpt, manifest_sha256=digest))
        threshold = None if locks is None else locks["arms"][arm]["threshold"]
        floor = (false_point_floor(records, samples, predictions, cap)
                 if locks is None and arm == DENSE_HANN else threshold)
        summary, all_rows[arm] = frame.evaluate(records, samples, predictions, cap=cap,
                                               threshold=threshold, floor=floor)
        # Pruning affects the hypothetical gate-free metric only. All gated
        # statistics use every candidate at any admissible decision threshold.
        for name in frame.COHORTS:
            summary[name].pop("raw_hit")
        result[arm] = dict(summary, checkpoint_sha256=ckpt, minimum_admissible_threshold=floor)
        print(split, arm, summary["threshold"], summary["overall"]["hit"], summary["overall"]["fp"], flush=True)
    return dict(arms=result, paired=frame.paired(records, all_rows["f+h"], all_rows[DENSE_HANN]),
                manifest_sha256=digest)


def multiline(job, protocol, weights, locks):
    directory = job/"multiline-test"
    if sha(directory/"data-audit.json") != protocol["paired_data_sha256"]:
        raise ValueError("multiline acceptance receipt changed")
    data = read(directory/"data-audit.json")
    records, files, labels = [], [], []
    for mother in data["rows"]:
        for view in mother["views"]:
            path = directory/view["file"]
            if sha(path) != view["sha256"]:
                raise ValueError(f"multiline view checksum mismatch: {path}")
            records.append(dict(key=path.stem, family=mother["key"], recipe=mother["recipe"],
                                background="synthetic", request=dict(line_count=view["count"], group="natural"),
                                event=dict(visible=mother["common_all_lines_visible_weak_frames"])))
            files.append(path)
            labels.append(dict(zip((*frame.LABELS, "clean_position_valid"),
                                   frame.load_arrays(path, (*frame.LABELS, "clean_position_valid")))))

    def score(record, sample, candidates, threshold, only_above_four=False):
        hz, p = candidates
        include = np.ones(256, dtype=bool)
        if only_above_four:
            include = (sample["activity"] & sample["position_valid"] & sample["clean_position_valid"]).sum(0) > 4
            sample = dict(sample, position_valid=sample["position_valid"] & include)
            record = dict(record, event=dict(visible=[t for t in record["event"]["visible"] if include[t]]))
            hz = np.where(include, hz, np.nan)
        row = frame.score_scene(frame.prepare(record, sample, hz, p, floor=threshold), threshold)
        return dict(row, frames=int(include.sum()))

    ordinary, crowded = {}, {}
    for arm, (ckpt, state) in weights.items():
        threshold = locks["arms"][arm]["threshold"]
        predictions = predict_once(job/"candidates"/"multiline"/arm, state, arm, files,
                                   [r["key"] for r in records],
                                   dict(checkpoint_sha256=ckpt, data_audit_sha256=protocol["paired_data_sha256"]))
        ordinary[arm] = [score(r,s,c,threshold) for r,s,c in zip(records,labels,predictions)]
        crowded[arm] = [score(r,s,c,threshold,True) for r,s,c in zip(records,labels,predictions)]

    def report(indices, arms):
        aggregate = {}
        for arm, rows in arms.items():
            summary = {k: sum(rows[i][k] for i in indices)
                       for k in ("points","hit","fp","duplicates","weak_points","weak_hit","frames")}
            summary["recall"] = summary["hit"] / summary["points"] if summary["points"] else None
            summary["weak_recall"] = summary["weak_hit"] / summary["weak_points"] if summary["weak_points"] else None
            summary["false_points_per_1000"] = 1000*summary["fp"]/summary["frames"] if summary["frames"] else None
            summary["duplicate_points_per_1000"] = 1000*summary["duplicates"]/summary["frames"] if summary["frames"] else None
            aggregate[arm] = summary
        left, right = arms["f+h"], arms[DENSE_HANN]
        differences = {
            name: paired_interval([(records[i]["family"], right[i][num]-left[i][num], left[i][den])
                                   for i in indices])
            for name,num,den in (("recall","hit","points"),("weak_recall","weak_hit","weak_points"),
                                 ("duplicates_per_frame","duplicates","frames"))}
        return dict(arms=aggregate, dense_minus_slot=differences)

    return dict(all_counts={str(n): report([i for i,r in enumerate(records) if r["request"]["line_count"] == n], ordinary)
                            for n in (2,3,4,5,6)},
                over_four=report(list(range(len(records))), crowded),
                over_four_by_background={name: report([i for i,r in enumerate(records) if r["recipe"] == name], crowded)
                                         for name in ("white","colored","nonstationary")},
                matched_mothers=len(data["rows"]), validation_sha256=sha(job/"validation.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("stage", choices=("validation", "test"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = read(args.job/"protocol.json")
    training = checked_training(args.job, protocol)
    weights = {arm: checked_weights(args.job, arm, training[arm]) for arm in ARMS}
    validation_path = args.job/"validation.json"
    if args.stage == "validation":
        if validation_path.exists():
            raise FileExistsError(validation_path)
        result = standard(args.run, args.job, protocol, weights, "validation", None)
        if any(row["overall"]["fp"] > protocol["validation_false_points"] for row in result["arms"].values()):
            raise ValueError("validation operating point exceeds the budget")
        publish_json(validation_path, dict(result, protocol_sha256=sha(args.job/"protocol.json"),
                                           budget=protocol["validation_false_points"],
                                           training_stream=training["f+h"]["stream"]))
    else:
        locks = read(validation_path)
        if (locks["protocol_sha256"] != sha(args.job/"protocol.json")
                or locks["manifest_sha256"] != protocol["roles"]["validation"]
                or any(locks["arms"][arm]["checkpoint_sha256"] != weights[arm][0] for arm in ARMS)):
            raise ValueError("test scoring requires the matching validation lock")
        if not (args.job/"test.json").exists():
            publish_json(args.job/"test.json", standard(args.run,args.job,protocol,weights,"test",locks))
        if not (args.job/"multiline-test.json").exists():
            publish_json(args.job/"multiline-test.json", multiline(args.job,protocol,weights,locks))


if __name__ == "__main__":
    main()
