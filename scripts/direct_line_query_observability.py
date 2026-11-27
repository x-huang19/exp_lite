"""One matched training arm aligning external reports with the frozen observation labels."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts import direct_line_query_owner as owner
from src.model.direct_line_query import center_targets, readout, report_labels
from src.model.direct_line_query_owner import losses_by_view, observable_reports, staged_assignment

CONTROL_HEAD = "9d49947a3fcd93f6f2e3bc8199dbc61e17d2e7f5311335034d8d657001df36ff"
ARM = "aligned"


def check_control(args, protocol):
    reference = args.control_run
    trained = owner.read(reference / "A/training.json")
    receipt = owner.read(reference / "A/result.json")
    assert receipt["head"] == CONTROL_HEAD == owner.sha(reference / "A/step-10176.pt")
    assert trained["identity"]["start"] == owner.START and trained["updates"] == 10176
    assert trained["identity"]["protocol"] == owner.sha(args.ranking / "protocol.json")
    for field, name in (("cache", "input-receipt.json"), ("throughput_profile", "throughput.json")):
        assert trained["identity"][field] == owner.sha(reference / name)
    assert owner.read(reference / "A/readout.json")["manifest"] == protocol["validation"]
    assert receipt["b"]["scores"]["overall"]["fp"] == 27801


def boundary(args, protocol, model):
    arrays, labels = owner.training_data(SimpleNamespace(out=args.control_run))
    frozen = np.load(args.ranking.parent / "direct-line-query-context-20261124a/centers.npy", mmap_mode="r")
    assert len(frozen) == len(labels)

    def checks_removed_blind_spot(i, item):
        # Choose a real training prediction where the previous point BCE ignored a
        # known false report. This selection only sets the preflight batch.
        probe = owner.control.gpu_batch([item], include_mixture=False, device="cpu")
        active = probe["activity"] & probe["present"][..., None]
        trusted, _ = owner.independent_sources(probe, active)
        h = torch.from_numpy(frozen[i:i+1].copy())
        near = (h[:, :, None] - probe["f_hz"][:, None].float()).abs() <= .75
        missed = (near & active[:, None]).any(2) & ~(near & trusted[:, None]).any(2)
        _, negative, _ = observable_reports(h, probe, active, torch.empty(3, 0, dtype=torch.long))
        return bool((negative & missed).any())

    indices = []
    for real in (False, True):
        for kind in ("natural", "off", "single", "empty"):
            def is_wanted(i, item):
                if bool(item["native_background_unknown"]) != real:
                    return False
                if kind == "off":
                    return item["audited_off"].any()
                count = len(item["physical_id"])
                if kind == "natural":
                    return (item["group"] == kind and count >= 2 and
                            protocol["unique"][i]["view"]["kind"] == "reference" and
                            (real or checks_removed_blind_spot(i, item)))
                return count == (1 if kind == "single" else 0)
            index = next(i for i, item in enumerate(labels) if is_wanted(i, item))
            indices.append(index)
    items = [labels[i] for i in indices]
    batch = owner.control.gpu_batch(items, include_mixture=False)
    out = owner.forward(model, *[torch.from_numpy(x[indices]).cuda() for x in arrays])
    hz = readout(out)[0]
    _, position, _, reliable, anchors, active = center_targets(out, batch, source_report=True)
    assigned, _ = staged_assignment(out, batch, position.detach(), reliable, anchors)
    prior_pos, prior_reasons = report_labels(out, batch, reliable, active, assigned)
    prior_neg = torch.stack(prior_reasons).any(0)
    pos, neg, groups = observable_reports(hz, batch, active, assigned)
    base = losses_by_view(out, batch, False)[0]
    changed = losses_by_view(out, batch, False, score_aligned=True)[0]
    for old, new in zip(base[:3], changed[:3]):
        assert torch.equal(old[0], new[0])
    assert not (pos & neg).any() and not (pos & (groups < 0)).any()
    assert (neg & ~prior_neg).any() and pos.any()
    dz, = torch.autograd.grad(changed[3][0].sum(), out["report"])
    assert dz.isfinite().all() and (dz[pos] < 0).any() and (dz[neg & ~prior_neg] > 0).any()
    owner.publish(args.out / "boundary.json", dict(
        keys=[protocol["unique"][i] for i in indices], positive=int(pos.sum()), negative=int(neg.sum()),
        gained_negative=int((neg & ~prior_neg).sum()), lost_positive=int((prior_pos & ~pos).sum()),
        background_observable_only=True, common_first_three_losses_identical=True,
        finite_report_gradient=True, control_head=CONTROL_HEAD, initial_head=owner.START,
        protocol=owner.sha(args.ranking / "protocol.json")))


def outside_merged(split, records, centers, reported):
    frames = errors = 0
    for i, record in enumerate(records):
        if record["background"] == "real" or record["request"]["line_count"] != 2:
            continue
        lab = owner.control.baseline.label(split, record)
        active = lab["activity"]
        merged = active.all(0) & ~(active & lab["position_valid"]).any(0)
        frames += int(merged.sum())
        hz = centers[i][:, merged].astype(np.float64)
        lo, hi = lab["position_interval_hz"][:, merged].transpose(2, 0, 1)
        ignored = ((lo[:, None] <= hz[None]) & (hz[None] <= hi[:, None])).any(0)
        errors += int((reported[i][:, merged] & (hz >= 30) & (hz <= 285) & ~ignored).sum())
    return dict(frames=frames, false_points=errors)


def evaluate(args, protocol):
    dest = args.out / ARM
    if not (dest / "result.json").is_file():
        owner.control.score(SimpleNamespace(**dict(vars(args), out=dest, source_report=True,
                                                    num_queries=32, expanded=True)))
    split, records, keys = owner.context.lock_validation(args, protocol)
    inputs = owner.switch.switch_inputs(args.switch)
    sums, near, singles = {}, {}, {}
    for arm, run in (("A", args.control_run), (ARM, args.out)):
        result, hz, keep, rows = owner.switch.checked_query(run / arm, keys, protocol["validation"])
        near[arm] = owner.near_visible(split, records, hz, keep)
        assert len(rows) == len(records)
        singles[arm] = {(r["key"], int(t)) for r, row in zip(records, rows)
                        if r["background"] != "real" and r["request"]["line_count"] == 1
                        for t in row["protected_frames"]}
        switched = owner.ranking.switch_score(SimpleNamespace(out=run), arm, result, inputs)
        double = owner.prior_round.double_duplicates(split, records, hz, keep)
        sums[arm] = dict(threshold=result["threshold"], scores=result["b"]["scores"],
            near={bg: owner.near_summary(v) for bg, v in near[arm].items()},
            double_frames=len(double), merged=outside_merged(split, records, hz, keep),
            switch=owner.switch_summary(switched),
            recovery=owner.prior_round.recovery_counts(rows)["all"])
        assert len(singles[arm]) == sums[arm]["scores"]["isolated"]["hit"]
    old, new = sums["A"], sums[ARM]
    assert old["merged"]["frames"] == new["merged"]["frames"] > 0
    assert (old["near"]["real"]["both"], old["near"]["synthetic"]["weak"],
            old["scores"]["isolated"]["hit"], old["scores"]["isolated"]["duplicates"]) == (96,82,8106,7039)
    changes = {}
    for bg in ("real", "synthetic"):
        changes[bg] = {}
        for field in ("both", "weak", "strong", "raw_both"):
            before, after = ({key for key, row in near[arm][bg].items() if row[field]} for arm in ("A", ARM))
            changes[bg][field] = owner.changes(before, after)
    changes["isolated"] = owner.changes(singles["A"], singles[ARM])
    gates = dict(budget=new["scores"]["overall"]["fp"] <= 28002,
                 real_both_preserved=not changes["real"]["both"]["lost"],
                 synthetic_weak_preserved=not changes["synthetic"]["weak"]["lost"],
                 isolated_hits=new["scores"]["isolated"]["hit"] >= 8106,
                 fewer_isolated_duplicates=new["scores"]["isolated"]["duplicates"] < 7039,
                 fewer_merged_false=new["merged"]["false_points"] < old["merged"]["false_points"])
    owner.publish(args.out / "comparison.json", dict(arms=sums, changes=changes, gates=gates,
                                                   adopt=all(gates.values()), budget=28002))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "export", "evaluate"))
    parser.add_argument("--control-run", type=Path, required=True)
    owner.add_run_paths(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.control_run.resolve() == args.out.resolve():
        raise ValueError("Use a separate output directory from the frozen control.")
    protocol = owner.read(args.ranking / "protocol.json")
    check_control(args, protocol)
    if args.mode == "evaluate":
        evaluate(args, protocol)
        return
    detector, model = owner.model_setup(args, protocol)
    if args.mode == "fit":
        owner.initial_validation(args, protocol, detector, model)
        boundary(args, protocol, model)
        owner.fit(args, protocol, model, ARM, input_root=args.control_run)
        old = owner.read(args.control_run / "A/training.json")
        new = owner.read(args.out / ARM / "training.json")
        assert old["actual_order"] == new["actual_order"]
        assert {k:v for k,v in old["identity"].items() if k != "arm"} == {
            k:v for k,v in new["identity"].items() if k != "arm"}
    else:
        owner.export(args, protocol, detector, model, ARM)


if __name__ == "__main__":
    main()
