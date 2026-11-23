"""Score the two completed recovery arms at their frozen validation points."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_attribution_training_inputs import write_json
from scripts.motion_calibrated_train import sha
from scripts.weak_line_recovery_train import make_model, ARMS
from scripts.weak_line_recovery_validation import load_validation, score_records


def paired_intervals(left, right):
    if [r["key"] for r in left] != [r["key"] for r in right]:
        raise ValueError("test contains different mother order across arms")
    def metrics(r):
        return [r["weak_hits"], r["weak_frames"], r["false_tracks"],
                r["outcome"] == "correct", r["outcome"] == "wrong_neighbor",
                r["outcome"] == "lost", r["outcome"] == "abstain", r["outcome"] != "truth_undecidable"]
    fields = ("weak_recall", "false_tracks_per_mother", "correct", "wrong_neighbor", "lost", "abstain")
    columns, result = [0, 2, 3, 4, 5, 6], {}
    draw = np.random.default_rng(20261120)
    for name in ("all", *sorted({r["layer"] for r in left})):
        selected = [i for i, r in enumerate(left) if name == "all" or r["layer"] == name]
        pair = np.array([[metrics(rows[i]) for i in selected] for rows in (left, right)])
        indices = draw.integers(0, len(selected), size=(10000, len(selected)))
        blocks = np.concatenate((pair.sum(1)[:, None, :], pair[:, indices, :].sum(2)), axis=1)
        numerators = blocks[..., columns]
        divisors = np.stack((blocks[..., 1], np.full_like(blocks[..., 1], len(selected)),
                             *[blocks[..., 7]]*4), axis=-1)
        ratio = np.divide(numerators, divisors, where=divisors != 0,
                          out=np.full(numerators.shape, np.nan))
        d = ratio[1] - ratio[0]
        scores = {}
        for j, field in enumerate(fields):
            values = d[1:, j]
            values = values[np.isfinite(values)]
            scores[field] = dict(delta_q_minus_h=float(d[0, j]), ci95=np.quantile(values, [.025, .975]).tolist()
                                 if len(values) else None, effective_bootstrap_draws=len(values)) \
                if np.isfinite(d[0, j]) else None
        result[name] = dict(mothers=len(selected), scores=scores)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("test_sha")
    parser.add_argument("run", type=Path)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    records = load_validation(args.test, args.test_sha)
    torch.set_num_threads(1)
    results, checkpoints = {}, {}
    for arm in ARMS:
        directory = args.run / arm
        done = json.loads((directory / "complete.json").read_text())
        best = done["best"]
        checkpoint = directory / best["file"]
        if sha(checkpoint) != best["sha256"]:
            raise ValueError(f"checkpoint failed verification: {checkpoint}")
        model, _, _ = make_model(arm)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"], strict=True)
        threshold = best["working_point"]["threshold"]
        results[arm] = score_records(model, records, "cuda", args.batch, [threshold])[0]
        checkpoints[arm] = dict(file=best["file"], sha256=best["sha256"], threshold=threshold)
        del model
    write_json(args.output, dict(test_manifest_sha256=args.test_sha, checkpoints=checkpoints, arms=results,
                                 pairs=paired_intervals(results["f+h"]["mothers"], results["f+q"]["mothers"])))


if __name__ == "__main__":
    main()
