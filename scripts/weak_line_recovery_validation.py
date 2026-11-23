"""Frozen validation for the two line-recovery supervision arms."""

from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.trajectory_attribution_pilot import link_candidates
from src.metrics.weak_line_recovery import recovery_outcome
from src.model.weak_line_recovery import decode_tracks, read_sample


THRESHOLDS = tuple(round(i / 20, 2) for i in range(1, 21))
FALSE_TRACK_BUDGET = .25


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_validation(directory, manifest_sha256):
    """Load the frozen reference view per mother and verify each source file."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if _sha(manifest_path) != manifest_sha256:
        raise ValueError(f"validation manifest checksum mismatch: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    records = []
    keys = set()
    for row in manifest["mothers"]:
        p = row["parameters"]
        key = (p["root"], p["index"])
        if key in keys:
            raise ValueError(f"duplicate mother: {key}")
        keys.add(key)
        path = directory / row["file"]
        if _sha(path) != row["file_sha256"]:
            raise ValueError(f"validation source checksum mismatch: {path}")
        if not row["conditions"]["reference"]["accepted"]:
            raise ValueError(f"validation reference rejected: {key}")
        records.append(dict(key=key, parameters=p, sample=read_sample(path, "reference", 0, p)))
    if not records:
        raise ValueError("empty validation set")
    return records


def _score_scene(record, tracks):
    sample = record["sample"]
    p = record["parameters"]
    nlines = 1 if p["layer"] == "isolated" else 2
    truth = sample["f_hz"][:nlines].numpy()
    active = sample["activity"][:nlines].numpy().astype(bool)
    position_valid = sample["position_valid"][:nlines].numpy().astype(bool)
    attribution_valid = sample["attribution_valid"][:nlines].numpy().astype(bool)
    intervals = sample["position_interval_hz"][:nlines].numpy()
    centers = sample["centers_s"].numpy()

    # Track-to-line association is unique per frame. Padded slots never act as
    # real lines, and active but unresolved intervals are not background.
    error = abs(tracks[:, None, :] - truth[None, :, :])
    error = np.where(active[None, :, :], error, np.inf)
    nearest = error.min(axis=1, keepdims=True)
    tied = np.isclose(error, nearest, rtol=0, atol=1e-9)
    matched = (error <= .75) & tied & (tied.sum(axis=1, keepdims=True) == 1)
    finite = np.isfinite(tracks)
    valid_matches = matched & position_valid[None, :, :]
    weak = ((centers >= p["onset_s"]) & (centers < p["onset_s"] + p["duration_s"])
            & position_valid[0] & active[0])
    weak_hits = int((valid_matches[:, 0, :].any(axis=0) & weak).sum())

    low, high = intervals[..., 0], intervals[..., 1]
    unresolved = active & ~position_valid
    in_unknown_interval = ((tracks[:, None, :] >= low[None, :, :])
                           & (tracks[:, None, :] <= high[None, :, :])
                           & unresolved[None, :, :]).any(axis=1)
    # A real recording may contain natural lines with unknown identities.
    known = finite & ~in_unknown_interval
    if bool(sample["native_background_unknown"]):
        known &= valid_matches.any(axis=1)
    known_support = known.sum(axis=1) >= 2
    line_support = (valid_matches & known[:, None, :]).sum(axis=2).max(axis=1) >= 2
    false_tracks = int((known_support & ~line_support).sum())
    event = recovery_outcome(
        truth, attribution_valid, centers, p["onset_s"] - p["fall_s"],
        p["onset_s"] + p["duration_s"] + p["rise_s"], tracks,
    )
    return dict(key=list(record["key"]), layer=p["layer"], weak_hits=weak_hits,
                weak_frames=int(weak.sum()), false_tracks=false_tracks, outcome=event["outcome"])


def score_records(model, records, device, batch_size, thresholds):
    """Score a frozen list of thresholds; return aggregate and per-mother counts."""
    thresholds = tuple(float(t) for t in thresholds)
    if not records or not thresholds or batch_size < 1 or any(not 0 <= t <= 1 for t in thresholds):
        raise ValueError("records, thresholds and positive batch_size are required")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("duplicate thresholds")
    device = torch.device(device)
    results = {t: [] for t in thresholds}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(records), batch_size):
                batch = records[start:start + batch_size]
                inputs = torch.stack([r["sample"]["mixture"] for r in batch]).to(device, non_blocking=True)
                amp = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
                with amp:
                    output = model(inputs)
                # Only tensors needed by the decoder cross to the CPU.
                fields = ("pixel_logits",) if "pixel_logits" in output else ("f_hz", "activity_logits")
                output = {name: output[name].detach().float().cpu() for name in fields}
                for i, record in enumerate(batch):
                    one = {name: value[i:i+1] for name, value in output.items()}
                    for threshold in thresholds:
                        tracks = decode_tracks(one, threshold, link_candidates)
                        results[threshold].append(_score_scene(record, tracks))
    finally:
        model.train(was_training)

    summaries = []
    for threshold, rows in results.items():
        near = [r for r in rows if r["layer"] == "near"]
        hits = sum(r["weak_hits"] for r in near)
        frames = sum(r["weak_frames"] for r in near)
        events = Counter(r["outcome"] for r in near)
        eligible = len(near) - events["truth_undecidable"]
        summaries.append(dict(
            threshold=threshold, scenes=len(rows), near_scenes=len(near),
            weak_hits=hits, weak_frames=frames, weak_recall=hits / frames if frames else None,
            all_weak_hits=sum(r["weak_hits"] for r in rows),
            all_weak_frames=sum(r["weak_frames"] for r in rows),
            false_tracks=sum(r["false_tracks"] for r in rows),
            false_tracks_per_scene=sum(r["false_tracks"] for r in rows) / len(rows),
            event_outcomes=dict(events), event_eligible=eligible,
            event_coverage=(events["correct"] + events["wrong_neighbor"]) / eligible if eligible else None,
            mothers=rows,
        ))
    return summaries


def validate(model, records, device, batch_size):
    """Select one validation threshold under the fixed per-scene false-track budget."""
    scores = score_records(model, records, device, batch_size, THRESHOLDS)
    eligible = [s for s in scores if s["false_tracks_per_scene"] <= FALSE_TRACK_BUDGET
                and s["weak_recall"] is not None]
    if not eligible:
        raise ValueError("validation has no eligible weak frames or threshold")
    selected = max(eligible, key=lambda s: (s["weak_recall"], s["event_outcomes"].get("correct", 0),
                                             -s["false_tracks_per_scene"], s["threshold"]))
    return dict(**selected, false_track_budget=FALSE_TRACK_BUDGET,
                threshold_grid=list(THRESHOLDS))
