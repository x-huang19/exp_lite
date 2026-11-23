"""Pair the final center-loss checkpoint with the frozen dense baseline at p > .90."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts import single_band_fldnet_paper_metrics as paper
from scripts.single_band_dense_evaluate import checked_weights
from scripts.single_band_four_arms import build, load_npz
from src.model.single_band_dense_hann import DENSE_HANN


def counts(probability, targets, edge):
    truth, known, weak = targets
    result = paper.pixel_counts(probability, truth, known, weak)
    reported = probability > paper.THRESHOLD
    hits = reported & truth
    adjacent = np.zeros_like(truth)
    adjacent[:, 1:] |= hits[:, :-1]
    adjacent[:, :-1] |= hits[:, 1:]
    false = reported & known & ~truth
    result.update(edge_fp=int((false & edge).sum()), adjacent_fp=int((false & adjacent).sum()))
    return result


def score_split(job, base, formal, role):
    protocol = paper.read(job / "protocol.json")
    training = paper.read(job / "arms" / DENSE_HANN / "training.json")
    old_training = paper.read(base / "arms" / DENSE_HANN / "training.json")
    if (training["stream"] != old_training["stream"] or training["updates"] != 2400
            or training["identity"]["center_loss"] != "paper_grid_adjacent_negative_average"
            or training["identity"]["protocol_sha256"] != paper.sha(job / "protocol.json")):
        raise ValueError("unexpected training stream or loss identity")
    weights_sha, weights = checked_weights(job, DENSE_HANN, training)
    cohort = formal / "data" / role
    manifest = cohort / "manifest.json"
    records = paper.read(manifest)
    cache = base / "candidates" / role / DENSE_HANN
    receipt = paper.read(cache / "receipt.json")
    manifest_sha = paper.sha(manifest)
    if (manifest_sha != protocol["roles"][role] or manifest_sha != receipt["manifest_sha256"]
            or receipt["keys"] != [r["key"] for r in records]
            or receipt["checkpoint_sha256"] != paper.WEIGHTS[DENSE_HANN]
            or receipt["candidates_sha256"] != paper.sha(cache / "predictions.npy")):
        raise ValueError("reference cache differs from frozen cohort")
    baseline = np.load(cache / "predictions.npy", mmap_mode="r", allow_pickle=False)
    selected = paper.complete_cohort(manifest, records)
    model = build(DENSE_HANN).eval()
    model.load_state_dict(weights)
    rows = []
    for start in range(0, len(selected), 8):
        entries = selected[start:start + 8]
        samples = [load_npz(cohort / e["file"]) for e in entries]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            mixture = torch.from_numpy(np.stack([s["mixture"] for s in samples])).cuda()
            scores = model(mixture)["center_logits"].float().sigmoid().cpu().numpy()
        for e, sample, prob in zip(entries, samples, scores):
            i = e["index"]
            targets = paper.targets(records[i], sample)
            left, right = np.moveaxis(sample["position_interval_hz"], -1, 0)
            unresolved = (sample["activity"] & ~sample["position_valid"])[..., None]
            edge = (unresolved & (left[..., None] <= paper.GRID_HZ + .5)
                    & (right[..., None] >= paper.GRID_HZ - .5)).any(axis=0)
            rows.append(dict(e, original=counts(baseline[i, 1].T, targets, edge),
                             revised=counts(prob, targets, edge)))
    metrics = {}
    for name, subset in (("overall", rows), ("isolated", [r for r in rows if r["line_count"] == 1]),
                         ("natural", [r for r in rows if r["natural"]])):
        indices = np.random.default_rng(20261122).integers(len(subset), size=(5000, len(subset)), dtype=np.int32)
        metrics[name] = {}
        for label, num, denom in (("pd", "tp", lambda r, a: r["positive"]),
                                  ("far", "fp", lambda r, a: r[a]["tp"] + r[a]["fp"]),
                                  ("weak", "weak_hit", lambda r, a: r["weak"])):
            if label == "weak" and name != "natural":
                continue
            metrics[name][label] = paper.summarize(subset, "original", "revised", num, denom, indices,
                                                  columns=("original", "revised"))
    weak = metrics["natural"]["weak"]
    gates = dict(far=metrics["overall"]["far"]["ci95"][1] < protocol["far_upper_ci"],
                 pd=metrics["overall"]["pd"]["delta"] >= -protocol["pd_tolerance"],
                 weak=weak["revised"]["numerator"] >= weak["original"]["numerator"] - protocol["visible_frame_loss_limit"])
    destination = job / role
    destination.mkdir(exist_ok=True)
    paper.publish_json(destination / "mother-counts.json", rows)
    diagnostics = {arm: {name: sum(r[arm][name] for r in rows) for name in ("edge_fp", "adjacent_fp")}
                   for arm in ("original", "revised")}
    result = dict(role=role, threshold=paper.THRESHOLD, mothers=len(rows), manifest_sha256=manifest_sha,
                  weights_sha256=weights_sha, source_sha256=paper.sha(Path(__file__)), metrics=metrics,
                  diagnostics=diagnostics, gates=gates, passed=all(gates.values()))
    paper.publish_json(destination / "result.json", result)
    print(role, metrics["overall"], weak, gates, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("job", "base", "formal"):
        parser.add_argument("--" + path, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = score_split(args.job, args.base, args.formal, "validation")
    if result["passed"]:
        score_split(args.job, args.base, args.formal, "test")
