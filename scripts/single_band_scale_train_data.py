"""Freeze and render the 9,600-mother training set after both data gates pass."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts.audit_single_band_scale_development import publish, recording_wave, sha
from scripts.single_band_recovery_recipe import recovery_family, render_condition, scene_requests
from scripts.weak_line_single_band import weak_band_powers
from src.data.preprocess.native_background import VERSION as NATIVE_LABEL_VERSION


ROOTS = range(26120000, 26120800)
GATES = {"natural_v": 100, "natural_r": 100, "visible_v": 100, "merged_r": 100,
         "challenge_up": 50, "challenge_down": 50}
VERSION = "single-band-scale-v1"


def verify_gates(formal, recording_manifest):
    """Reject incomplete or mismatched holdouts before opening training output."""
    plan_path = formal / "plans.json"
    plan = json.loads(plan_path.read_text())
    plan_sha = sha(plan_path)
    if plan["version"] != VERSION or plan["manifest_sha256"] != sha(recording_manifest):
        raise ValueError("formal plan provenance does not match the recording manifest")
    inventory = json.loads(recording_manifest.read_text())
    if not inventory.get("passed"):
        raise ValueError("recording isolation did not pass")
    accepted = {}
    seen_mothers = set()
    for role in ("validation", "test"):
        folder = formal / role
        report = json.loads((folder / "summary.json").read_text())
        model_path = folder / "manifest.json"
        model_sha = sha(model_path)
        if (report["version"] != VERSION or report["role"] != role or not report["passed"]
                or report["plan_sha256"] != plan_sha or report["model_manifest_sha256"] != model_sha
                or (folder / "manifest.sha256").read_text().strip() != model_sha):
            raise ValueError(f"{role} data summary or provenance failed")
        requests = plan["requests"][role]
        manifest = json.loads(model_path.read_text())
        keys = [r["key"] for r in requests]
        allowed = {(r["path"], b["start_sample"], b["stop_sample"], b["audio_sha256"])
                   for r in inventory["recordings"][role] for b in r["blocks"]}
        for request, rendered in zip(requests, manifest):
            rec = request["recording"]
            if (rendered["background"] != request["background"] or rendered["recording"] != rec or
                    bool(rec) != (request["background"] == "real")):
                raise ValueError(f"{role} source identity differs from its request")
            if rec and (rec["path"], rec["start_sample"], rec["stop_sample"], rec["audio_sha256"]) not in allowed:
                raise ValueError(f"{role} recording block is outside its source split")
        if len(keys) != len(set(keys)) or [r["key"] for r in manifest] != keys or seen_mothers.intersection(keys):
            raise ValueError(f"{role} mother identities are inconsistent")
        seen_mothers.update(keys)
        if report["mothers"] != len(keys) or set(report["gates"]) != set(GATES):
            raise ValueError(f"{role} acceptance totals are inconsistent")
        for name, minimum in GATES.items():
            gate = report["gates"][name]
            if (gate["minimum"] != minimum or not gate["passes"] or gate["passed_mothers"] < minimum
                    or gate["real_mothers"] * 4 < gate["passed_mothers"]
                    or gate["real_mothers"] > gate["passed_mothers"]
                    or gate["by_source"]["real"]["passed"] != gate["real_mothers"]
                    or sum(gate["by_source"][source]["passed"] for source in ("real", "synthetic"))
                    != gate["passed_mothers"]):
                raise ValueError(f"{role} gate {name} did not pass")
        accepted[role] = dict(summary_sha256=sha(folder / "summary.json"), model_manifest_sha256=model_sha)
    return inventory, dict(formal_plan_sha256=plan_sha, recording_manifest_sha256=sha(recording_manifest),
                           formal_roles=accepted)


def _recording(blocks, ordinal):
    record, block = blocks[ordinal % len(blocks)]
    return dict(path=record["path"], encounter=record["encounter"],
                start_sample=block["start_sample"], stop_sample=block["stop_sample"],
                audio_sha256=block["audio_sha256"])


def make_plan(inventory):
    blocks = [(r, b) for r in inventory["recordings"]["train"] for b in r["blocks"]]
    if not blocks:
        raise ValueError("no verified training-side recording blocks")
    result = []
    for block, root in enumerate(ROOTS):
        requests = list(scene_requests("train", [root]))
        by_count = {count: [i for i, request in enumerate(requests) if request["line_count"] == count]
                    for count in range(5)}
        if [len(by_count[count]) for count in range(5)] != [2, 2, 3, 3, 2]:
            raise ValueError("per-block line-count quota changed")
        # Every block includes three different line counts, rotating through all
        # five counts. The two zero/single-line slots alternate across blocks.
        real_indices = set()
        for delta in range(3):
            count = (block + delta) % 5
            candidates = by_count[count]
            real_indices.add(candidates[(block // 5) % len(candidates)])
        for index, request in enumerate(requests):
            p = request["p"]
            count = request["line_count"]
            draw = np.random.default_rng(np.random.SeedSequence([42, root, p["index"]]))
            choices = ["move", "shape"]
            if count >= 2:
                choices.append("swap")
            if p["off_example"]:
                choices.append("off")
            desired = str(draw.choice(choices)) if count else None
            recording = _recording(blocks, block * 3 + sorted(real_indices).index(index)) if index in real_indices else None
            result.append(dict(key=f'{root}_{p["index"]:02d}', request=request,
                               desired=desired, recording=recording,
                               background="real" if recording else "synthetic"))
    keys = [row["key"] for row in result]
    counts = Counter(row["request"]["line_count"] for row in result)
    if (len(result) != 9600 or len(set(keys)) != 9600 or
            counts != {0: 1600, 1: 1600, 2: 2400, 3: 2400, 4: 1600} or
            sum(row["recording"] is not None for row in result) != 2400):
        raise ValueError("training plan does not meet the frozen quota")
    return result


def freeze(formal, manifest, output, *, native_aware=False):
    inventory, provenance = verify_gates(formal, manifest)
    plan = make_plan(inventory)
    output.mkdir(parents=True, exist_ok=True)
    version = NATIVE_LABEL_VERSION if native_aware else VERSION
    publish(output / "plan.json", dict(version=version, formal_root=str(formal.resolve()),
                                       recording_manifest=str(manifest.resolve()),
                                       provenance=provenance, requests=plan))
    print("training plan", len(plan), sha(output / "plan.json"), flush=True)


def _views(row):
    """Apply the same deterministic gain to every view of each injected source."""
    request = deepcopy(row["request"])
    p = request["p"]
    family = recovery_family(request)
    name, waves, tracks, original_bg = next(family)
    if name != "reference":
        raise ValueError("training family does not start with a reference")
    rec = row["recording"]
    bg = original_bg
    gains = [1.] * len(waves)
    if rec:
        bg = recording_wave(rec["path"], rec["start_sample"], rec["stop_sample"], rec["audio_sha256"])
        if waves:
            measured = weak_band_powers(p, waves, tracks, bg)
            if request["group"] in ("visible", "merged"):
                gains[0] = 10 ** ((p["target_band_snr_db"] - measured["same_band_snr_db"]) / 20)
                gains[1] = gains[0] * 10 ** ((p["neighbor_band_delta_db"] - measured["contrast_db"]) / 20)
            else:
                gains[0] = 10 ** ((p["weak_snr_1hz_db"] - measured["reference_snr_db"]) / 20)
                if len(gains) > 1:
                    gains[1] = gains[0]
            for i in range(2, len(gains)):
                gains[i] = gains[0]
        # The simulation already produced its waveforms. This field controls
        # only the renderer's unknown-background supervision mask.
        request["p"]["recording"] = rec["encounter"]
    def scaled(values):
        return None if values is None else [value * gain for value, gain in zip(values, gains)]
    selected = [("reference", scaled(waves), tracks, bg)]
    rejected = None
    if row["desired"]:
        for condition, changed, changed_tracks, _ in family:
            if condition == row["desired"]:
                if changed is None:
                    rejected = f"{condition}_unavailable"
                else:
                    selected.append((condition, scaled(changed), changed_tracks, bg))
                break
        else:
            rejected = f'{row["desired"]}_not_offered'
    stats = weak_band_powers(p, *selected[0][1:]) if waves else None
    if rec and stats:
        fields = (("same_band_snr_db", "target_band_snr_db"), ("contrast_db", "neighbor_band_delta_db")) \
            if request["group"] in ("visible", "merged") else (("reference_snr_db", "weak_snr_1hz_db"),)
        for observed, requested in fields:
            if not np.isclose(stats[observed], p[requested], rtol=0, atol=1e-8):
                raise ValueError("measured 1 Hz calibration differs from requested value")
    return request, selected, gains, stats, rejected


def _save_npz(path, arrays):
    """Resume after a crash without silently replacing a previously published view."""
    if path.is_file():
        with np.load(path, allow_pickle=False) as existing:
            if set(existing.files) != set(arrays):
                raise ValueError(f"existing view fields differ: {path}")
            for name, value in arrays.items():
                if not np.array_equal(existing[name], np.asarray(value), equal_nan=True):
                    raise ValueError(f"existing view data differ: {path} {name}")
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def render(row, directory, *, native_aware=False):
    ledger = directory / "rows" / (row["key"] + ".json")
    if ledger.is_file():
        saved = json.loads(ledger.read_text())
        if saved["plan_row"] != row or saved.get("native_label_version") != (NATIVE_LABEL_VERSION if native_aware else None):
            raise ValueError(f"resume request differs: {ledger}")
        for view in saved["views"]:
            if sha(directory / view["file"]) != view["sha256"]:
                raise ValueError(f"resume view checksum differs: {view['file']}")
        return saved
    request, conditions, gains, stats, rejected = _views(row)
    views = []
    for kind, waves, tracks, bg in conditions:
        sample = render_condition(request, kind, waves, tracks, bg, native_aware=native_aware)
        if bool(sample["native_background_unknown"]) != bool(row["recording"]):
            raise ValueError("background supervision flag is inconsistent")
        path = directory / f'{row["key"]}_{kind}.npz'
        _save_npz(path, sample)
        views.append(dict(file=path.name, kind=kind, sha256=sha(path)))
    saved = dict(plan_row=row, key=row["key"], request=request, views=views, event=None,
                 background=row["background"], recording=row["recording"],
                 calibration_gains=gains, reference_powers=stats, rejected_condition=rejected)
    if native_aware:
        saved["native_label_version"] = NATIVE_LABEL_VERSION
    publish(ledger, saved)
    return saved


def execute(formal, manifest, output, workers):
    inventory, provenance = verify_gates(formal, manifest)
    stored = json.loads((output / "plan.json").read_text())
    if (stored["version"] not in (VERSION, NATIVE_LABEL_VERSION) or stored["provenance"] != provenance or
            stored["formal_root"] != str(formal.resolve()) or
            stored["recording_manifest"] != str(manifest.resolve())):
        raise ValueError("training plan provenance differs from the accepted gates")
    plan = make_plan(inventory)
    if stored["requests"] != plan:
        raise ValueError("training plan differs from deterministic replay")
    (output / "rows").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        native_aware = stored["version"] == NATIVE_LABEL_VERSION
        futures = {pool.submit(render, row, output, native_aware=native_aware): row["key"] for row in plan}
        for number, future in enumerate(as_completed(futures), 1):
            future.result()
            if number % 100 == 0:
                print(number, "/", len(plan), "training mothers", flush=True)
    rows = [json.loads((output / "rows" / (row["key"] + ".json")).read_text()) for row in plan]
    publish(output / "manifest.json", [{k: row[k] for k in ("key", "request", "views", "event",
                                                          "background", "recording")} for row in rows])
    digest = sha(output / "manifest.json")
    checksum = output / "manifest.sha256"
    if checksum.exists():
        if checksum.read_text().strip() != digest:
            raise ValueError("training manifest checksum differs")
    else:
        with checksum.open("x") as handle:
            handle.write(digest)
    recordings = [r["recording"] for r in plan if r["recording"]]
    publish(output / "summary.json", dict(version=stored["version"], mothers=len(rows), views=sum(len(r["views"]) for r in rows),
        by_count=dict(Counter(str(r["request"]["line_count"]) for r in rows)), real_mothers=len(recordings),
        real_recordings=len({r["path"] for r in recordings}),
        real_blocks=len({(r["path"], r["start_sample"]) for r in recordings}),
        rejected_conditions=dict(Counter(r["rejected_condition"] for r in rows if r["rejected_condition"])),
        plan_sha256=sha(output / "plan.json"), model_manifest_sha256=digest, provenance=provenance))
    print("training data complete", len(rows), digest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--formal", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--native-aware", action="store_true", help="freeze a new native-background-aware training plan")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.stage == "plan":
        freeze(args.formal, args.manifest, args.out, native_aware=args.native_aware)
    else:
        if args.native_aware and json.loads((args.out / "plan.json").read_text())["version"] != NATIVE_LABEL_VERSION:
            parser.error("run uses the label version frozen in plan.json")
        execute(args.formal, args.manifest, args.out, args.workers)


if __name__ == "__main__":
    main()
