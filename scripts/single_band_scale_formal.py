"""Freeze independent validation/test requests and evaluate the data gates."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from scripts import audit_single_band_scale_development as development
from scripts.single_band_recovery_recipe import near_requests, render_condition
from scripts.weak_line_recovery_data import challenge_parameters
from scripts.weak_line_single_band import single_band_family, single_band_parameters, weak_band_powers


VERSION = "single-band-scale-v1"
ROLES = {"validation": (26121000, 26123000), "test": (26123000, 26125000)}
COUNTS = {
    "natural": {"synthetic": 1024, "real": 1024},
    "visible": {"synthetic": 96, "real": 96},
    "merged": {"synthetic": 80, "real": 80},
    "challenge_up": {"synthetic": 448, "real": 448},
    "challenge_down": {"synthetic": 384, "real": 768},
    "background": {"synthetic": 64, "real": 32},
    "single": {"synthetic": 64, "real": 32},
}


def _recording(blocks, position):
    record, block = blocks[position % len(blocks)]
    return dict(path=record["path"], encounter=record["encounter"],
                start_sample=block["start_sample"], stop_sample=block["stop_sample"],
                audio_sha256=block["audio_sha256"])


def make_plan(manifest, role):
    if role not in ROLES or not manifest.get("passed"):
        raise ValueError("expected a verified split and a supported role")
    blocks = [(r, b) for r in manifest["recordings"][role] for b in r["blocks"]]
    if not blocks:
        raise ValueError(f"no verified background blocks for {role}")
    root, stop = ROLES[role]
    requests = []
    for group, quota in COUNTS.items():
        remaining = dict(quota)
        assigned = Counter()
        while any(remaining.values()):
            if root >= stop:
                raise ValueError(f"{role} seed interval exhausted")
            if group in ("background", "single"):
                params = [p for p in single_band_parameters(role, root) if p["layer"] == "isolated"]
                candidates = []
                for p in params:
                    p = dict(p, recording=None,
                             recipe=("white", "colored", "nonstationary")[(root+p["index"]) % 3])
                    candidates.append(dict(group="single" if group == "single" else "background",
                                           original=p.copy(), p=p, line_count=int(group == "single"),
                                           extra_lines=[]))
            else:
                near = list(near_requests(role, [root], block_offset=root % 3))
                candidates = [r for r in near if r["group"] == group] if group in ("natural", "visible", "merged") else near
            for request in candidates:
                source = min((s for s in ("synthetic", "real") if remaining[s] > 0),
                             key=lambda s: assigned[s] / quota[s], default=None)
                if source is None:
                    break
                direction = 1 if group == "challenge_up" else -1 if group == "challenge_down" else 0
                if direction:
                    old = request["p"]
                    p = challenge_parameters(role, root, old["index"], direction, development.METHOD)
                    offset = p["center_hz"] - np.rint(p["center_hz"])
                    p.update(center_hz=float(np.rint(old["center_hz"]) + offset),
                             origin=30, fixed_input_tiles=False)
                    request = dict(group="challenge", original=p.copy(), p=p)
                if direction or group in ("natural", "visible", "merged"):
                    request.update(line_count=2, extra_lines=[])
                p = request["p"]
                rec = _recording(blocks, len(requests)) if source == "real" else None
                requests.append(dict(key=f'{root}_{p["index"]:02d}',
                                     group="challenge" if direction else group, direction=direction,
                                     background=source, recording=rec, request=request))
                assigned[source] += 1
                remaining[source] -= 1
            root += 1
    keys = [row["key"] for row in requests]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate {role} mother key")
    return requests


def freeze(manifest_path, out):
    manifest = json.loads(manifest_path.read_text())
    plans = {role: make_plan(manifest, role) for role in ROLES}
    if {r["key"] for r in plans["validation"]} & {r["key"] for r in plans["test"]}:
        raise ValueError("validation/test mother keys overlap")
    role_paths = [{r["path"] for r in manifest["recordings"][role]} for role in ROLES]
    if role_paths[0] & role_paths[1]:
        raise ValueError("validation/test recording paths overlap")
    bundle = dict(version=VERSION, manifest_path=str(manifest_path.resolve()),
                  manifest_sha256=development.sha(manifest_path), counts=COUNTS,
                  roles=ROLES, requests=plans)
    out.mkdir(parents=True, exist_ok=True)
    development.publish(out / "plans.json", bundle)
    print("frozen", development.sha(out / "plans.json"),
          {role: len(rows) for role, rows in plans.items()}, flush=True)


def _background(row):
    p = row["request"]["p"]
    _, waves, tracks, background = next(single_band_family(p))
    if row["recording"]:
        r = row["recording"]
        background = development.recording_wave(r["path"], r["start_sample"], r["stop_sample"], r["audio_sha256"])
        if row["group"] == "single":
            stats = weak_band_powers(p, waves, tracks, background)
            gain = 10**((p["weak_snr_1hz_db"] - stats["reference_snr_db"]) / 20)
            waves = [waves[0] * gain]
    if row["group"] == "background":
        waves, tracks = [], []
    return waves, tracks, background


def _control(row, out):
    path = out / "rows" / (row["key"] + ".json")
    if path.exists():
        result = json.loads(path.read_text())
        if result["plan_row"] != row or development.sha(out/result["sample_file"]) != result["sample_sha256"]:
            raise ValueError("completed control does not match its frozen inputs")
        return result
    frozen = deepcopy(row)
    waves, tracks, background = _background(row)
    p = deepcopy(row["request"]["p"])
    if row["recording"]:
        p["recording"] = row["recording"]["encounter"]
    sample = render_condition(dict(row["request"], p=p), "reference", waves, tracks, background)
    sample_root = out / "samples" / row["key"]
    sample_root.mkdir(exist_ok=True)
    attempt = 0
    while True:
        destination = sample_root / f"attempt-{attempt:03d}"
        try:
            destination.mkdir()
            break
        except FileExistsError:
            attempt += 1
    sample_path = destination / (row["key"] + ".npz")
    with sample_path.open("xb") as handle:
        np.savez_compressed(handle, **sample)
        handle.flush()
        os.fsync(handle.fileno())
    if row["recording"] and not bool(sample["native_background_unknown"]):
        raise ValueError("real background must retain its unknown-label mask")
    observation = dict(line_count=len(waves), background_sha256=sha256(background.tobytes()).hexdigest())
    if waves:
        observation["stats"] = weak_band_powers(p, waves, tracks, background)
        if row["recording"]:
            assert abs(observation["stats"]["reference_snr_db"] - p["weak_snr_1hz_db"]) < 1e-8
    result = dict(plan_row=frozen, observation=observation, status={},
                  sample_file=str(sample_path.relative_to(out)), sample_sha256=development.sha(sample_path))
    development.publish(path, result)
    return result


def _one(row, out):
    if row["group"] in ("background", "single"):
        return _control(row, out)
    if row["group"] != "challenge":
        return development.one(row, out)
    original = development.challenge
    def save_challenge(request, cases, sample):
        result = original(request, cases, sample)
        if result["passed"]:
            case_dir = out / "challenge_cases" / request["key"]
            case_dir.mkdir(parents=True, exist_ok=True)
            p = request["request"]["p"]
            files = {}
            for condition, case in cases.items():
                arrays = development.render_single_band(p, *case)
                path = case_dir / f"{condition}.npz"
                if path.exists():
                    with np.load(path, allow_pickle=False) as previous:
                        if set(previous.files) != set(arrays):
                            raise ValueError("partial challenge sample schema differs")
                        for key, value in arrays.items():
                            if not np.array_equal(previous[key], value, equal_nan=True):
                                raise ValueError("partial challenge sample differs")
                else:
                    temporary = case_dir / f".{condition}.{os.getpid()}.npz"
                    try:
                        with temporary.open("xb") as handle:
                            np.savez_compressed(handle, **arrays)
                            handle.flush()
                            os.fsync(handle.fileno())
                        os.link(temporary, path)
                    finally:
                        temporary.unlink(missing_ok=True)
                files[condition] = dict(file=str(path.relative_to(out)), sha256=development.sha(path))
            development.publish(case_dir / "manifest.json", dict(key=request["key"], files=files))
        return result
    try:
        development.challenge = save_challenge
        result = development.one(row, out)
    finally:
        development.challenge = original
    if result["status"]["challenge"]["passed"]:
        case_manifest = out / "challenge_cases" / row["key"] / "manifest.json"
        if not case_manifest.is_file():
            raise ValueError("accepted challenge is missing its condition manifest")
        saved = json.loads(case_manifest.read_text())
        for item in saved["files"].values():
            if development.sha(out / item["file"]) != item["sha256"]:
                raise ValueError("accepted challenge condition checksum mismatch")
    return result


def _role_provenance(bundle, role):
    manifest_path = Path(bundle["manifest_path"])
    if development.sha(manifest_path) != bundle["manifest_sha256"]:
        raise ValueError("recording manifest changed since plan freeze")
    manifest = json.loads(manifest_path.read_text())
    allowed = {(r["path"], b["start_sample"], b["stop_sample"], b["audio_sha256"])
               for r in manifest["recordings"][role] for b in r["blocks"]}
    rows = bundle["requests"][role]
    for row in rows:
        rec = row["recording"]
        if rec and (rec["path"], rec["start_sample"], rec["stop_sample"], rec["audio_sha256"]) not in allowed:
            raise ValueError("request references a background outside its split")
    return manifest


def gates(rows):
    metrics = (("natural_v", "natural", 0, "visible", 100),
               ("natural_r", "natural", 0, "recovered", 100),
               ("visible_v", "visible", 0, "visible", 100),
               ("merged_r", "merged", 0, "recovered", 100),
               ("challenge_up", "challenge", 1, "challenge", 50),
               ("challenge_down", "challenge", -1, "challenge", 50))
    result = {}
    for name, group, direction, metric, minimum in metrics:
        eligible = [r for r in rows if r["plan_row"]["group"] == group and r["plan_row"]["direction"] == direction]
        def passed(row):
            value = row["status"][metric]
            return value["passed"] if metric == "challenge" else value
        accepted = [r for r in eligible if passed(r)]
        real = [r for r in accepted if r["plan_row"]["background"] == "real"]
        per_source = {}
        for source in ("synthetic", "real"):
            selected = [r for r in eligible if r["plan_row"]["background"] == source]
            successful = [r for r in selected if passed(r)]
            reasons = Counter()
            for r in selected:
                if passed(r):
                    reasons["accepted"] += 1
                elif metric == "challenge":
                    reasons[r["status"]["challenge"]["reason"]] += 1
                elif not r["observation"].get("eligible"):
                    reasons["no_eligible_frame"] += 1
                elif metric == "visible":
                    reasons["eligible_without_visible_frame"] += 1
                elif not r["observation"].get("merged"):
                    reasons["no_merged_frame"] += 1
                else:
                    reasons["missing_flank_anchors"] += 1
            per_source[source] = dict(requested=len(selected), passed=len(successful), reasons=dict(reasons))
        result[name] = dict(minimum=minimum, passed_mothers=len(accepted), real_mothers=len(real),
                            real_recordings=len({r["plan_row"]["recording"]["path"] for r in real}),
                            real_272s_blocks=len({(r["plan_row"]["recording"]["path"],
                                                   r["plan_row"]["recording"]["start_sample"]) for r in real}),
                            by_source=per_source,
                            passes=len(accepted) >= minimum and 4*len(real) >= len(accepted))
    return result


def execute(out, role, workers):
    plan_path = out / "plans.json"
    bundle = json.loads(plan_path.read_text())
    if bundle["version"] != VERSION or role not in ROLES or bundle["counts"] != COUNTS:
        raise ValueError("plan version or frozen quotas differ")
    _role_provenance(bundle, role)
    rows = bundle["requests"][role]
    dest = out / role
    (dest / "rows").mkdir(parents=True, exist_ok=True)
    (dest / "samples").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = {pool.submit(_one, row, dest): row["key"] for row in rows}
        for number, future in enumerate(as_completed(futures), 1):
            future.result()
            if number % 64 == 0:
                print(role, number, "/", len(rows), flush=True)
    results = [json.loads((dest / "rows" / (row["key"] + ".json")).read_text()) for row in rows]
    model_manifest = []
    for result in results:
        row = result["plan_row"]
        model_manifest.append(dict(key=row["key"], request=row["request"],
                                   event=result["observation"] if row["group"] not in ("background", "single") else {},
                                   views=[dict(file=result["sample_file"], kind="reference",
                                               sha256=result["sample_sha256"])],
                                   background=row["background"], recording=row["recording"]))
    development.publish(dest / "manifest.json", model_manifest)
    manifest_digest = development.sha(dest / "manifest.json")
    digest_file = dest / "manifest.sha256"
    if digest_file.exists():
        if digest_file.read_text() != manifest_digest:
            raise ValueError("existing model manifest checksum differs")
    else:
        with digest_file.open("x") as handle:
            handle.write(manifest_digest)
    rules = gates(results)
    controls = Counter((r["plan_row"]["group"], r["plan_row"]["background"])
                       for r in results if r["plan_row"]["group"] in ("background", "single"))
    report = dict(version=VERSION, role=role, plan_sha256=development.sha(plan_path),
                  mothers=len(results), model_manifest_sha256=manifest_digest,
                  gates=rules, passed=all(v["passes"] for v in rules.values()),
                  complete_label_mothers=sum(r["plan_row"]["background"] == "synthetic" for r in results),
                  false_scoring_denominator=sum(r["plan_row"]["background"] == "synthetic" for r in results),
                  controls={"/".join(k): v for k, v in controls.items()})
    development.publish(dest / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if not report["passed"]:
        raise SystemExit(f"{role} data gates failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "run"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "plan":
        if args.manifest is None or args.role is not None:
            parser.error("plan requires --manifest and has no --role")
        freeze(args.manifest, args.out)
    else:
        if args.role is None or args.manifest is not None or args.workers < 1:
            parser.error("run requires --role and positive --workers, without --manifest")
        execute(args.out, args.role, args.workers)


if __name__ == "__main__":
    main()
