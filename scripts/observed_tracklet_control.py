"""Fit and compare ID association on the unchanged dense f+H short tracks."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from scripts import dense_track_query_baseline as baseline
from scripts.single_band_formal_data import digest
from scripts.single_band_four_arms import build
from scripts.single_band_scale_evaluate_fast import bounded_link
from scripts.single_band_scale_train import BATCH, SEED, UPDATES, publish_json, schedule, verified_manifest
from src.model.dense_track_query import MATCH_HZ, THRESHOLD
from src.model.observed_tracklets import ObservedTracklets, Segments, assign_ids, association_loss, association_targets
from src.model.single_band_dense_hann import DENSE_HANN, HANN_BINS, dense_hann_candidates


BASE_SHA = "dc6884e4d1c8240699177a392ef2d52df4194334cfa1c104ea7bc8e395c601a9"
FIELDS = ("mixture", "physical_id", "activity", "attribution_valid", "position_valid",
          "position_interval_hz", "f_hz")


class TrackletViews(Dataset):
    """The source axis stays ragged; batches stack only the mixture spectrograms."""

    def __init__(self, directories, epochs=2):
        self.views = []
        self.manifests = []
        rows, paths, keys = [], [], set()
        for directory in directories:
            if directory.name != "train":
                raise ValueError("expected a training split directory")
            records, checksum = verified_manifest(directory)
            self.manifests.append(checksum)
            current = {r["key"] for r in records}
            if keys & current:
                raise ValueError("training partitions share mother scenes")
            keys.update(current)
            rows.extend(records)
            paths.extend([directory] * len(records))
        for i, j in schedule(rows, epochs):
            self.views.append((paths[i], rows[i]["views"][j]))

    def __len__(self):
        return len(self.views)

    def __getitem__(self, i):
        return self.load_view(*self.views[i])

    @staticmethod
    def load_view(directory, view):
        path = directory / view["file"]
        if digest(path) != view["sha256"]:
            raise ValueError(f"training input changed: {path}")
        with np.load(path, allow_pickle=False) as sample:
            item = {k: sample[k] for k in FIELDS}
        active = item["activity"]
        if active.shape != (len(item["physical_id"]), item["mixture"].shape[1]):
            raise ValueError(f"source and time axes differ: {path}")
        if "source_count" in view and (
                view["source_count"] != len(active)
                or view["active_per_frame"] != active.sum(0).tolist()
                or view["locatable_per_frame"] != (active & item["position_valid"]).sum(0).tolist()):
            raise ValueError(f"stored source counts differ: {path}")
        return item


def short_segments(hz, probability):
    """Trace original candidate IDs through exactly the baseline's initial linking."""
    cells = [np.flatnonzero(row > THRESHOLD) for row in probability]
    peaks = [row[ids] for row, ids in zip(hz, cells)]
    indices = bounded_link(peaks, return_indices=True)
    raw = np.full(indices.shape, -1, dtype=np.int64)
    freq = np.full(indices.shape, np.nan, dtype=hz.dtype)
    for t, ids in enumerate(cells):
        used = indices[:, t] >= 0
        raw[used, t] = ids[indices[used, t]]
        freq[used, t] = hz[t, raw[used, t]]
    return Segments(raw, freq)


def frozen_features(detector, mixtures, device):
    with torch.no_grad(), torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
        out = detector(torch.from_numpy(np.stack(mixtures)).to(device), return_features=True)
        hz, prob = dense_hann_candidates(out)
    for i in range(len(mixtures)):
        yield (hz[i].T.cpu().numpy(), prob[i].T,
               out["decoder_features"][i].float(), out["shape_logits"][i].float())


def train(detector, head, args, device):
    ds = TrackletViews(args.splits)
    loader = DataLoader(ds, batch_size=BATCH, collate_fn=list, num_workers=args.workers)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
    counts = Counter()
    total = 0.
    for step, batch in enumerate(loader):
        if step == UPDATES:
            break
        losses = []
        for sample, (hz, p, features, shape) in zip(batch, frozen_features(
                detector, [s["mixture"] for s in batch], device)):
            segments = short_segments(hz, p.cpu().numpy())
            owners, labels = association_targets(segments, sample, MATCH_HZ)
            counts["views"] += 1
            source_count = len(sample["physical_id"])
            counts["sources_max"] = max(counts["sources_max"], source_count)
            if source_count > 6:
                counts["wide_supervised_segments"] += int(labels.any(1).sum())
            counts["ignored_segments"] += int((~labels.any(1)).sum())
            counts["continuations"] += int(labels[:, :-1].any(1).sum())
            counts["births"] += int(labels[:, -1].sum())
            if labels.any():
                losses.append(association_loss(head(segments, features, shape, p), owners, labels))
        if losses:
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite association loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
            counts["updates"] += 1
            if counts["updates"] == 1 or (step + 1) % 400 == 0:
                print("batch", step + 1, "updates", counts["updates"], "loss", loss.item(), flush=True)
    if not counts["continuations"] or not counts["wide_supervised_segments"]:
        raise ValueError(f"insufficient wide-source or association supervision: {counts}")
    result = dict(detector=BASE_SHA, manifests=ds.manifests, counts=dict(counts),
                  mean_loss=total / counts["updates"], seed=SEED, head_type="observed_tracklets")
    with (args.out / "head.pt").open("xb") as f:
        torch.save(dict(weights=head.state_dict(), **result), f)
    publish_json(args.out / "training.json", result)


@torch.inference_mode()
def compare(detector, head, args, device):
    records, cache, tracker, identity = baseline.inputs(args.data, args.job, args.tracker)
    if digest(args.lock) != "713b665d16fef1a9b8175caea3c4f26d87211c2eaf109d308a776d2716b67299":
        raise ValueError("unexpected protection lock")
    lock = baseline.read(args.lock)
    if lock["identity"] != identity:
        raise ValueError("validation identity differs from the original lock")
    protected = {name: [] for name in lock["protected"]}
    different = Counter()
    emitted = 0
    split = args.data / "data/validation"
    rows = {"gap": [], "query": []}
    for start in range(0, len(records), BATCH):
        chunk = records[start:start + BATCH]
        mixes = [baseline.frame.load_arrays(split / r["views"][0]["file"], ("mixture",))[0] for r in chunk]
        for offset, (r, (hz, p, feat, shape)) in enumerate(zip(chunk, frozen_features(detector, mixes, device))):
            expected = cache[start + offset]
            # Replay original A100 candidate bytes on either host. Only local decoder
            # features and H are recomputed; count hardware-dependent numerical differences.
            different["hz"] += int(np.count_nonzero(hz.T != expected[0]))
            different["score"] += int(np.count_nonzero(p.cpu().numpy().T != expected[1]))
            hz, prob = expected.transpose(0, 2, 1)
            p = torch.tensor(prob, device=device)
            segments = short_segments(hz, prob)
            b = assign_ids(segments, head(segments, feat, shape, p))
            a = baseline.gap.reconnect(segments.hz, tracker["config"])
            mask = prob.T > THRESHOLD
            for t, column in enumerate(a.T):
                if not np.array_equal(np.sort(column[np.isfinite(column)]), np.sort(hz[t, mask[:, t]])):
                    raise ValueError("reference linker changed the frozen per-frame detections")
            sample = baseline.label(split, r)
            # Recover the B mask from actual output identities, before using shared point counts.
            ids, times = np.nonzero(b.cells >= 0)
            cells = b.cells[ids, times]
            seen = np.zeros(mask.shape, dtype=int)
            np.add.at(seen, (cells, times), 1)
            if not np.array_equal(seen, mask) or not np.array_equal(b.hz[ids, times], hz[times, cells]):
                raise ValueError("association dropped, moved or duplicated a candidate")
            emitted += len(cells)
            cohort = ("near_" + r["background"] if r["request"]["group"] == "natural"
                      else "isolated" if r["request"]["line_count"] == 1 and not baseline.frame.trial_is_unknown(r)
                      else None)
            if cohort is not None:
                hits = baseline.found_sources(r, sample, hz.T, seen.astype(bool))
                protected[cohort].extend([r["key"], t, 0] for t in hits)
            common = dict(key=r["key"], scores=baseline.scene_points(r,sample,hz.T,prob.T,mask),
                          unresolved=baseline.unresolved_reports(r,sample,hz.T,mask))
            for method, tracks in (("gap", a), ("query", b.hz)):
                rows[method].append(dict(common, recovery=baseline.recovery(r,sample,tracks,hz.T,mask),
                                         false_tracks=None if baseline.frame.trial_is_unknown(r)
                                         else baseline.false_count(tracks,sample)))
    report = {name: baseline.summary(records, values) for name, values in rows.items()}
    events = [dict(key=a["key"], gap=a["recovery"], query=b["recovery"])
              for a, b in zip(rows["gap"], rows["query"]) if a["recovery"] is not None]
    a, b = report["gap"], report["query"]
    observed = (a["scores"]["overall"]["fp"], a["events"], a["outcomes"].get("correct", 0),
                a["outcomes"].get("wrong_neighbor", 0), a["false_tracks"])
    if observed != (27985, 601, 539, 2, 737) or a["scores"] != b["scores"]:
        raise ValueError("validation cohort, reference tracker or per-frame detections changed")
    if protected != lock["protected"] or a != lock["baseline"] or [e["key"] for e in events] != lock["event_keys"]:
        raise ValueError("protected source-frame identities or frozen baseline differ")
    gates = dict(recovery_preserved=b["outcomes"].get("correct", 0) >= observed[2],
                 wrong_neighbor_not_increased=b["outcomes"].get("wrong_neighbor", 0) <= observed[3],
                 false_track_budget=b["false_tracks"] <= tracker["false_limit"])
    publish_json(args.out / "protected.json", protected)
    publish_json(args.out / "events.json", events)
    publish_json(args.out / "comparison.json", dict(identity=identity, gates=gates,
                 passed=all(gates.values()), head_sha256=digest(args.head), points_checked=emitted,
                 recompute_cell_differences=dict(different), **report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", type=Path, required=True, help="frozen dense+h step-2400.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("train")
    fit.add_argument("splits", type=Path, nargs="+", help="formal train and separate wide train directories")
    fit.add_argument("--workers", type=int, default=4)
    score = modes.add_parser("compare")
    for name in ("head", "data", "job", "tracker", "lock"):
        score.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if digest(args.detector) != BASE_SHA:
        raise ValueError("expected the frozen dense f+H checkpoint")
    detector = build(DENSE_HANN, device=device).eval().requires_grad_(False)
    detector.load_state_dict(torch.load(args.detector, map_location="cpu")["weights"])
    torch.manual_seed(SEED)
    head = ObservedTracklets(detector.backbone.decoder.out_channels, HANN_BINS).to(device)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == "train":
        train(detector, head, args, device)
    else:
        saved = torch.load(args.head, map_location=device)
        if saved["detector"] != BASE_SHA or saved["head_type"] != "observed_tracklets":
            raise ValueError("incompatible detector or association checkpoint")
        head.load_state_dict(saved["weights"])
        compare(detector, head.eval(), args, device)


if __name__ == "__main__":
    main()
