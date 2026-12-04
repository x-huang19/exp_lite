"""Export and score a jointly trained line-query model on frozen inputs."""

from types import SimpleNamespace

import numpy as np
import torch

from scripts import direct_line_query_context as context
from scripts import direct_line_query_control as control
from scripts import direct_line_query_exactly_one as prior_round
from scripts import direct_line_query_owner as owner
from scripts import direct_line_query_ranking as ranking
from scripts import direct_line_query_switch as switch
from scripts.single_band_scale_train import BATCH
from src.model.direct_line_query import readout


@torch.inference_mode()
def export(args, protocol, model, predict):
    """Write validation and switch predictions from the loaded full checkpoint."""
    model.eval()
    root = args.out / "full"
    checkpoint = root / "step-10176.pt"
    digest = owner.sha(checkpoint)
    if digest != checkpoint.with_suffix(".pt.sha256").read_text().strip():
        raise ValueError("full-model checkpoint checksum differs")
    split, records, keys = context.lock_validation(args, protocol)
    files = [split / row["views"][0]["file"] for row in records]
    if not all(owner.sha(path) == row["views"][0]["sha256"] for path, row in zip(files, records)):
        raise ValueError("validation view differs from its manifest")

    def predict_files(paths):
        batches = []
        for start in range(0, len(paths), BATCH):
            mixture = prior_round.load_mixtures(paths[start:start + BATCH])
            values = readout(predict(model, mixture))
            if not all(torch.isfinite(value).all() for value in values):
                raise ValueError(f"non-finite output in evaluation batch {start}")
            batches.append([value.cpu().numpy() for value in values])
            if start % 1024 == 0:
                print("full evaluation views", start + len(mixture), "/", len(paths), flush=True)
        return [np.concatenate(values) for values in zip(*batches)]

    hz, probability, state = predict_files(files)
    path = root / "readout.npz"
    with path.open("xb") as file:
        np.savez(file, hz=hz, prob=probability, state=state)
    owner.publish(path.with_suffix(".json"), dict(
        sha256=owner.sha(path), head=digest, manifest=protocol["validation"], keys=keys))

    inputs = switch.switch_inputs(args.switch)
    files = [args.switch / view["file"] for row, _ in inputs for view in row["views"]]
    hz, probability, _ = predict_files(files)
    keys = [row["key"] for row, _ in inputs]
    path = root / "switch.npz"
    with path.open("xb") as file:
        np.savez(file, hz=hz, prob=probability, keys=keys)
    owner.publish(path.with_suffix(".json"), dict(
        sha256=owner.sha(path), head=digest, manifest=protocol["switch_manifest"], keys=keys))


def evaluate(args, protocol):
    """Compare the full model and round-seven A at their validation budget."""
    split, records, keys = context.lock_validation(args, protocol)
    full = args.out / "full"
    score_args = SimpleNamespace(**dict(vars(args), out=full, source_report=True,
                                        num_queries=32, expanded=True))
    if not (full / "result.json").exists():
        control.score(score_args)

    inputs = switch.switch_inputs(args.switch)
    outcomes, near, duplicates, switches = {}, {}, {}, {}
    for name, directory, arm in (("A", args.reference, "A"), ("full", args.out, "full")):
        root = directory / arm
        result, hz, keep, rows = switch.checked_query(root, keys, protocol["validation"])
        near[name] = owner.near_visible(split, records, hz, keep)
        duplicates[name] = prior_round.double_duplicates(split, records, hz, keep)
        switch_args = SimpleNamespace(**dict(vars(args), out=directory))
        switches[name] = ranking.switch_score(switch_args, arm, result, inputs)
        outcomes[name] = dict(
            threshold=result["threshold"], scores=result["b"]["scores"],
            near={bg: owner.near_summary(items) for bg, items in near[name].items()},
            doubles=dict(total=len(duplicates[name]), duplicates=sum(duplicates[name].values())),
            recovery=prior_round.recovery_counts(rows), switch=owner.switch_summary(switches[name]))

    changes = {}
    for background in near["A"]:
        before, after = near["A"][background], near["full"][background]
        if before.keys() != after.keys():
            raise ValueError(f"near-line frame keys differ for {background}")
        changes[background] = {
            metric: owner.changes({key for key, row in before.items() if row[metric]},
                                  {key for key, row in after.items() if row[metric]})
            for metric in ("weak", "strong", "both", "raw_both")
        }
    common = duplicates["A"].keys() & duplicates["full"].keys()
    owner.publish(args.out / "comparison.json", dict(
        outcomes=outcomes, changes=changes,
        common_doubles=dict(frames=len(common),
                            duplicates={name: sum(values[key] for key in common)
                                        for name, values in duplicates.items()}),
        doubles_denominator=113445,
        switch_rows=switches,
        switch_paired=ranking.paired_switch(switches["A"]["rows"], switches["full"]["rows"])))
