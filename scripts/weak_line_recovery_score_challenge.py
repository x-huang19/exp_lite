"""Score frozen same-bin challenges with fixed validation operating points."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from scripts import trajectory_attribution_v2 as renderer
from scripts.attribution_training_gate_probe import load_pair
from scripts.audit_attribution_training_inputs import write_json
from scripts.motion_calibrated_train import sha
from scripts.weak_line_recovery_train import ARMS, make_model
from src.data.preprocess.attribution_grid import TILE_ORIGINS_HZ
from src.metrics.weak_line_recovery import recovery_outcome


CONDITIONS = ("reference", "move", "swap")


def prepare_challenge(path, row):
    file = path / row["file"]
    if sha(file) != row["file_sha256"]:
        raise ValueError(f"challenge waveform checksum mismatch: {file}")
    p = row["parameters"]
    cases = load_pair(p)
    saved = []
    start = min(p["onset_s"], p["move_onset_s"]) - p["fall_s"]
    end = max(p["onset_s"], p["move_onset_s"], p["swap_onset_s"]) + max(
        p["duration_s"]+2, p["move_duration_s"]) + max(p["rise_s"], p["neighbor_rise_s"])
    with np.load(file, allow_pickle=False) as archive:
        for name in CONDITIONS:
            waves, tracks, background = cases[name]
            view, *_ = renderer.evaluate_view(p, waves, tracks, background, 0, None, diagnostics=False)
            mixture = np.stack([archive[f"{name}_{origin}_mixture"] for origin in TILE_ORIGINS_HZ])
            np.testing.assert_array_equal(view["mixture"], mixture)
            saved.append(dict(mixture=mixture, f_hz=view["f_hz"], anchor=view["attribution_valid"]))
        frames = archive["matched_frames"]
        centers = archive["centers_s"]
    anchors = np.all(np.stack([s["anchor"] for s in saved]), axis=0)
    return dict(key=p["root"]*100+p["index"], direction=p["direction"], frames=frames, centers=centers,
                start=start, end=end, anchor=anchors, conditions=saved)


def score_one(case, tracks):
    rows = []
    for condition, values in zip(case["conditions"], tracks):
        scores = recovery_outcome(condition["f_hz"], case["anchor"], case["centers"],
                                  case["start"], case["end"], values)
        rows.append(scores["prediction_row"])
    anchor = case["anchor"][0]
    known = (int((anchor & (case["centers"] < case["start"])).sum()) >= 2 and
             int((anchor & (case["centers"] >= case["end"])).sum()) >= 2)
    result = dict(key=case["key"], direction=case["direction"], matched_frames=len(case["frames"]),
                  truth_anchor_eligible=known,
                  eligible_frames=0, true_error_hz=None, false_error_hz=None,
                  signed_follow_true_hz=None, signed_follow_false_hz=None, errors_by_frame={})
    if any(row is None for row in rows):
        return result
    frames = case["frames"]
    aligned = np.stack([values[row, frames] for values, row in zip(tracks, rows)])
    eligible = np.isfinite(aligned).all(axis=0)
    if not eligible.any():
        return result
    reference, move, swap = aligned[:, eligible]
    true_delta = case["conditions"][1]["f_hz"][0, frames] - case["conditions"][0]["f_hz"][0, frames]
    true_error = abs(move-reference-true_delta[eligible])
    false_error = abs(swap-reference)
    result.update(eligible_frames=int(eligible.sum()), true_error_hz=float(true_error.mean()),
                  false_error_hz=float(false_error.mean()),
                  signed_follow_true_hz=float((move-reference).mean()),
                  signed_follow_false_hz=float((swap-reference).mean()),
                  errors_by_frame={int(f): [float(te), float(fe)]
                                   for f, te, fe in zip(frames[eligible], true_error, false_error)})
    return result


def score_arm(directory, cases, batch):
    done = json.loads((directory / "complete.json").read_text())
    arm, best = done["arm"], done["best"]
    checkpoint = directory / best["file"]
    assert sha(checkpoint) == best["sha256"]
    model, _, _ = make_model(arm)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu")["model"], strict=True)
    model.eval()
    threshold = best["working_point"]["threshold"]
    rows = []
    with torch.inference_mode():
        for start in range(0, len(cases), batch):
            group = cases[start:start+batch]
            x = torch.from_numpy(np.stack([s["mixture"] for c in group for s in c["conditions"]])).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            f = torch.where(out["activity_logits"].sigmoid() > threshold, out["f_hz"], torch.nan)
            predictions = f.float().cpu().numpy().reshape(len(group), 3, 2, 256)
            rows.extend(score_one(case, tracks) for case, tracks in zip(group, predictions))
    return dict(threshold=threshold, checkpoint_sha256=best["sha256"], rows=rows)


def summarize(results):
    a, b = (results[name]["rows"] for name in ARMS)
    draw = np.random.default_rng(20261120)
    groups = {}
    for direction in (0, 1, -1):
        pairs = [(x, y) for x, y in zip(a, b) if not direction or x["direction"] == direction]
        both = [(x["errors_by_frame"], y["errors_by_frame"]) for x, y in pairs
                if x["errors_by_frame"].keys() & y["errors_by_frame"].keys()]
        metrics = {}
        for field_index, field in enumerate(("true_error_hz", "false_error_hz")):
            deltas = np.array([np.mean([y[f][field_index]-x[f][field_index] for f in sorted(x.keys() & y.keys())])
                               for x, y in both])
            if len(deltas):
                draws = deltas[draw.integers(0, len(deltas), (10000, len(deltas)))].mean(axis=1)
                metrics[field] = dict(delta_q_minus_h=float(deltas.mean()), ci95=np.quantile(draws, [.025, .975]).tolist())
            else:
                metrics[field] = None
        groups[str(direction)] = dict(mothers=len(pairs), paired_eligible_mothers=len(both),
                                      truth_anchor_mothers=sum(x["truth_anchor_eligible"] for x, _ in pairs),
                                      arm_eligible_mothers=[sum(bool(pair[i]["eligible_frames"]) for pair in pairs)
                                                            for i in (0, 1)], metrics=metrics)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("challenge", type=Path)
    parser.add_argument("manifest_sha")
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifests = args.challenge / "manifest.json"
    assert sha(manifests) == args.manifest_sha
    m = json.loads(manifests.read_text())
    rows = [r for r in m["rows"] if r["same_bin_frames"]]
    if m["role"] != "test" or not m["passes_gate"]:
        raise ValueError("requires a frozen independent challenge")
    torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as pool:
        cases = list(pool.map(prepare_challenge, [args.challenge]*len(rows), rows))
    results = {arm: score_arm(args.run / arm, cases, 4) for arm in ARMS}
    write_json(args.output, dict(challenge_manifest_sha256=args.manifest_sha, arms=results,
                                 paired=summarize(results)))


if __name__ == "__main__":
    main()
