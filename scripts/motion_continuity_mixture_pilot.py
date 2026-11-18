"""Train-only v4 data pilot with new seeds, placement, and paired backgrounds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import scripts.motion_continuity_freeze as freeze
from scripts.motion_continuity_audit import FS, candidate, measure, overlap_checks, render_condition
from src.data.preprocess.line_scene import make_seed
from src.data.preprocess.spec_augment import hann_noise_power_1hz

BACKGROUNDS = ("white", "colored", "nonstationary")
CONDITIONS = (*freeze.CORE, "H0")
BOUNDS = ((8, 128), (132, 252), (256, 376))
SEED = 28111857


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def pilot_requests(frozen_requests):
    frozen = json.loads(frozen_requests.read_text())
    used = {seed for r in frozen["rows"] for seed in r["candidates"]}
    rows = []
    for cohort, cell in product(range(2), range(len(freeze.CELLS))):
        snr_band, contrast_band, gap_band = freeze.CELLS[cell]
        case = cohort * len(freeze.CELLS) + cell
        rng = np.random.default_rng(make_seed(SEED, case, 0, "render"))
        placement = (cell + cohort) % len(BOUNDS)
        seeds = [make_seed(SEED, case * freeze.CANDIDATE_LIMIT + j, 0, "scene")
                 for j in range(freeze.CANDIDATE_LIMIT)]
        if len(set(seeds)) != len(seeds) or set(seeds) & used:
            raise ValueError("proposed scene or +503 noise seeds overlap frozen data or another cohort")
        used.update(seeds)
        rows.append(dict(split="train_mixture_pilot", case=case, cohort=cohort, cell=cell,
                         placement=placement, event_bounds=BOUNDS[placement], screened=True,
                         snr=float(rng.uniform(-3 + 3*snr_band, 3*snr_band)),
                         delta=float(rng.uniform(contrast_band - 2, contrast_band + 2)),
                         near=float(rng.uniform(*((3.5, 4.5), (4.5, 6))[gap_band])),
                         far=float(rng.uniform(10, 14)), edge=float(rng.uniform(.8, 2)),
                         crossing=float(rng.uniform(2, 3)), ramp=int(rng.integers(3, 9)),
                         duration=int(rng.integers(24, 41)), fade=float(rng.uniform(4, 8)),
                         candidates=seeds))
    return rows


def noise_summary(noise, meta):
    frames = noise.reshape(-1, FS)
    mean_spectrum = (np.abs(np.fft.rfft(frames * np.hanning(FS), axis=-1))**2).mean(axis=0)
    p10, p90 = np.quantile((frames**2).mean(axis=1), [.1, .9])
    track = meta["line_tracks"][meta["target_component_id"]]
    weak = track["weak"]
    power = hann_noise_power_1hz(frames[weak], track["f_emit_hz"][weak], FS)
    return dict(low_to_high_psd_db=float(10 * np.log10(mean_spectrum[1:64].mean() / mean_spectrum[128:192].mean())),
                time_power_p90_p10_db=float(10 * np.log10(p90 / p10)),
                wideband_noise_power=float((noise**2).mean()), local_plateau_noise_power=float(power.mean()))


def audit(row):
    attempts = []
    for seed in row["candidates"]:
        trial = candidate(freeze.DS, row, seed)
        attempts.append(dict(seed=seed, core=trial["core"],
                             conditions={k: v.get("clean_resolvable_fraction", v.get("error"))
                                         for k, v in trial["renders"].items()}))
        if trial["core"]:
            break
    if not trial["core"]:
        return dict(case=row["case"], accepted=False, attempts=attempts)
    reference = {}
    noise_families = {}
    event = None
    elapsed = time.monotonic()
    for background in BACKGROUNDS:
        noise_signature = None
        records = {}
        for condition in CONDITIONS:
            options = dict(row, background_type=background)
            rendered = render_condition(freeze.DS, options, seed, condition)
            spectrum, label, meta, raw = rendered
            current_noise = sha(raw["background"])
            if noise_signature is None:
                noise_signature = current_noise
            if current_noise != noise_signature:
                raise ValueError(f"unmatched background in {background}/{condition}")
            signatures = (sha(label), sha(meta["valid_mask"]), tuple(sha(wave) for wave in raw["waves"]))
            if background == "white":
                reference[condition] = signatures
            elif signatures != reference[condition]:
                raise ValueError(f"labels or clean component waveforms changed in {background}/{condition}")
            if condition == "H0":
                frames = raw["mixture"].reshape(-1, FS)
                matched_overlap = np.array_equal(frames[:256][-128:], frames[128:][:128])
                if (label.any() or not meta["valid_mask"].all() or raw["waves"] or not matched_overlap
                        or not np.array_equal(raw["mixture"], raw["background"].astype(np.float32))):
                    raise ValueError(f"invalid H0 in {background}")
                records[condition] = dict(negative_pixels=label.size, positive_pixels=0, overlap_exact=True)
                continue
            checked = measure(rendered, True)
            checks = overlap_checks(rendered)
            if (abs(checked["local_snr_db"] - row["snr"]) > .001 or
                    not (checked["label_exact"] and checked["weak_positive"] and checked["weak_active"]) or
                    checked["clean_resolvable_fraction"] < .9 or any(checks.values())):
                raise ValueError(f"source, SNR, label or overlap failure in {background}/{condition}")
            if condition != "isolated" and abs(checked["weak_neighbor_delta_db"] - row["delta"]) > .001:
                raise ValueError(f"strong/weak power contrast differs from request in {background}/{condition}")
            if condition == "near":
                event = [meta["fade_start_frame"], meta["fade_end_frame"]]
                records["noise_stats"] = noise_summary(raw["background"], meta)
            records[condition] = dict(checked, overlap=checks)
        noise_families[background] = records
    return dict(case=row["case"], accepted=True, cohort=row["cohort"], placement=row["placement"],
                scene_seed=seed, noise_seed=seed+503, event=event, requested_snr_db=row["snr"],
                requested_delta_db=row["delta"], attempts=attempts, backgrounds=noise_families,
                worker_render_seconds=time.monotonic()-elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("frozen_requests", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise PermissionError("run CPU pilot inside the pod as root")
    rows = pilot_requests(args.frozen_requests)
    args.output.mkdir()
    freeze.write_json(args.output/"requests.json", dict(rows=rows, backgrounds=BACKGROUNDS,
                      frozen_requests_sha256=freeze.digest(args.frozen_requests), split="development"))
    start = time.monotonic()
    result = []
    with ProcessPoolExecutor(max_workers=6, initializer=freeze.start_worker, initargs=(args.output,)) as pool:
        for item in pool.map(audit, rows):
            result.append(item)
            print(f"pilot {item['case']+1}/{len(rows)} accepted={item['accepted']}", flush=True)
    successes = sum(item["accepted"] for item in result)
    freeze.write_json(args.output/"audit.json", dict(accepted=successes == len(rows), successes=successes,
                      requested=len(rows), scene_variants=successes*len(BACKGROUNDS)*len(CONDITIONS),
                      elapsed_seconds=time.monotonic()-start, rows=result))
    if successes != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
