"""Train matched arms on frozen single-band mothers after both data gates pass."""

import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from scripts.single_band_four_arms import ARMS, build, load_npz, optimizer, step
from scripts.single_band_formal_data import digest
from src.model.single_band_dense_hann import DENSE_HANN
from src.model.single_band_tracks import training_item


SEED = 42
MOTHERS = 9600
BATCH = 8
UPDATES = 2400
CHECKPOINT_EVERY = 300
GATES = {"natural_v": 100, "natural_r": 100, "visible_v": 100, "merged_r": 100,
         "challenge_up": 50, "challenge_down": 50}


def verified_manifest(directory):
    path = directory / "manifest.json"
    expected = (directory / "manifest.sha256").read_text().strip()
    if digest(path) != expected:
        raise ValueError(f"manifest checksum mismatch: {path}")
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"empty or invalid manifest: {path}")
    keys = [r["key"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate mother key: {path}")
    for row in rows:
        views = row["views"]
        if not 1 <= len(views) <= 2:
            raise ValueError(f"expected one or two views: {row['key']}")
        for view in views:
            filename = (directory / view["file"]).resolve()
            if not filename.is_relative_to(directory.resolve()) or not filename.is_file():
                raise ValueError(f"missing or escaped view: {row['key']}")
            if len(view["sha256"]) != 64:
                raise ValueError(f"invalid view checksum: {row['key']}")
    return rows, expected


def expected_manifest_request(plan_row):
    request = deepcopy(plan_row["request"])
    recording = plan_row["recording"]
    if recording:
        name = recording["encounter"]
        request["p"]["recording"] = name
        if request["line_count"] < 2:
            # The zero/single-line recipe shares its p and original objects.
            # JSON records both copies after rendering adds the mask marker.
            request["original"]["recording"] = name
    return request


def checked_data(run):
    directories = {role: run / "data" / role for role in ("train", "validation", "test")}
    plans_path = run / "data" / "plans.json"
    plans = json.loads(plans_path.read_text())
    if plans.get("version") != "single-band-scale-v1":
        raise ValueError("unexpected formal plan version")
    plan_sha = digest(plans_path)
    manifests, summaries = {}, {}
    for role, directory in directories.items():
        rows, manifest_sha = verified_manifest(directory)
        manifests[role] = (rows, manifest_sha)
        if role != "train":
            summary = json.loads((directory / "summary.json").read_text())
            if (not summary.get("passed") or summary.get("role") != role
                    or summary.get("version") != "single-band-scale-v1"
                    or summary.get("plan_sha256") != plan_sha
                    or summary.get("model_manifest_sha256") != manifest_sha
                    or set(summary.get("gates", {})) != set(GATES)):
                raise ValueError(f"{role} data acceptance failed or provenance differs")
            for name, minimum in GATES.items():
                gate = summary["gates"][name]
                if (not gate["passes"] or gate["minimum"] != minimum
                        or gate["passed_mothers"] < minimum
                        or 4 * gate["real_mothers"] < gate["passed_mothers"]):
                    raise ValueError(f"{role} data gate {name} failed")
            planned = {r["key"] for r in plans["requests"][role]}
            if planned != {r["key"] for r in rows}:
                raise ValueError(f"{role} manifest differs from frozen plan")
            summaries[role] = digest(directory / "summary.json")
    train = manifests["train"][0]
    if len(train) != MOTHERS:
        raise ValueError(f"expected {MOTHERS} training mothers, got {len(train)}")
    train_dir = directories["train"]
    train_summary_path = train_dir / "summary.json"
    train_summary = json.loads(train_summary_path.read_text())
    provenance = train_summary["provenance"]
    if (train_summary.get("version") != "single-band-scale-v1"
            or train_summary.get("mothers") != MOTHERS
            or train_summary.get("real_mothers", 0) < 2400
            or train_summary.get("model_manifest_sha256") != manifests["train"][1]
            or train_summary.get("plan_sha256") != digest(train_dir / "plan.json")
            or provenance.get("formal_plan_sha256") != plan_sha):
        raise ValueError("training data summary does not match accepted plans and manifest")
    for role in ("validation", "test"):
        saved = provenance["formal_roles"][role]
        if (saved["summary_sha256"] != summaries[role]
                or saved["model_manifest_sha256"] != manifests[role][1]):
            raise ValueError(f"training data provenance differs from {role} acceptance")
    recorded = json.loads((train_dir / "plan.json").read_text())
    if recorded.get("provenance") != provenance:
        raise ValueError("training plan provenance differs from summary")
    if len(recorded["requests"]) != len(train):
        raise ValueError("training plan request count differs from manifest")
    for request, row in zip(recorded["requests"], train):
        expected = expected_manifest_request(request)
        if (expected != row["request"]
                or any(request[key] != row[key] for key in ("key", "background", "recording"))):
            raise ValueError(f"training mother differs from frozen plan: {row['key']}")
    recording_manifest = Path(recorded["recording_manifest"])
    if digest(recording_manifest) != provenance["recording_manifest_sha256"]:
        raise ValueError("recording provenance differs")
    counts = Counter(str(r["request"]["line_count"]) for r in train)
    if dict(counts) != {"0": 1600, "1": 1600, "2": 2400, "3": 2400, "4": 1600}:
        raise ValueError("training mother counts differ from the frozen 0–4 line quotas")
    if sum(r["background"] == "real" for r in train) != train_summary["real_mothers"]:
        raise ValueError("training real-background mother count differs from summary")
    sets = [{r["key"] for r in manifests[role][0]} for role in ("train", "validation", "test")]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError("mother keys overlap data splits")
    identity = dict(plans=plan_sha, train=manifests["train"][1],
                    validation=manifests["validation"][1], test=manifests["test"][1],
                    validation_summary=summaries["validation"], test_summary=summaries["test"],
                    train_summary=digest(train_summary_path), code=digest(Path(__file__)),
                    seed=SEED, batch=BATCH, updates=UPDATES)
    return train, identity


def schedule(rows, epochs=2):
    """Reuse one seed-42 generator and choose each mother's next view."""
    random = np.random.default_rng(SEED)
    result = []
    for epoch in range(epochs):
        for index in random.permutation(len(rows)):
            row = rows[int(index)]
            view = epoch % len(row["views"])
            result.append((int(index), view))
    return result


def extend_stream(previous, rows, refs):
    """A resumable hash chain over mother keys, view names and file digests."""
    h = hashlib.sha256(bytes.fromhex(previous))
    for index, view in refs:
        row = rows[index]
        item = row["views"][view]
        h.update(json.dumps([row["key"], item["kind"], item["sha256"]],
                            separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def prefix_stream(rows, ordered, updates):
    stream = bytes(32).hex()
    for offset in range(0, updates * BATCH, BATCH):
        stream = extend_stream(stream, rows, ordered[offset:offset+BATCH])
    return stream


class FrozenViews(Dataset):
    def __init__(self, directory, rows, references, *, dense=False):
        self.directory = directory
        self.rows = rows
        self.references = references
        self.dense = dense

    def __len__(self):
        return len(self.references)

    def __getitem__(self, index):
        mother, selected = self.references[index]
        row = self.rows[mother]
        view = row["views"][selected]
        path = self.directory / view["file"]
        if digest(path) != view["sha256"]:
            raise ValueError(f"view checksum mismatch: {path}")
        sample = load_npz(path)
        item = training_item(sample, row["request"]["p"])
        if self.dense:
            intervals = sample["position_interval_hz"]
            padded = np.pad(intervals, [(0, len(item["activity"]) - len(intervals)), (0, 0), (0, 0)])
            item["position_interval_hz"] = torch.from_numpy(padded).float()
        return item


def gpu_batch(items):
    return {key: value.cuda(non_blocking=True) for key, value in items.items()}


def publish_json(path, payload):
    data = (json.dumps(payload, allow_nan=False, sort_keys=True) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(path)
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def gpu_utilization():
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        index = torch.cuda.current_device()
        selected = visible.split(",")[index].strip() if visible else str(index)
        rows = subprocess.check_output(
            ["nvidia-smi", "-i", selected, "--query-gpu=uuid,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=5)
        device, utilization, memory = (field.strip() for field in rows.strip().split(","))
        return dict(uuid=device, utilization_percent=int(utilization), memory_mib=int(memory))
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None
    return None


def checkpoint(directory, payload):
    target = directory / f"step-{payload['update']}.pt"
    checksum = target.with_suffix(".pt.sha256")
    temporary = directory / f".{target.name}.{os.getpid()}.tmp"
    if target.exists() or checksum.exists():
        raise FileExistsError(f"checkpoint already exists: {target}")
    try:
        with temporary.open("xb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        sha = digest(temporary)
        os.link(temporary, target)
        if digest(target) != sha:
            raise IOError("checkpoint verification failed")
        with checksum.open("x") as file:
            file.write(sha + "\n")
            file.flush()
            os.fsync(file.fileno())
    finally:
        temporary.unlink(missing_ok=True)


def resume(directory, arm, identity, rows, ordered, model, optim, scaler):
    candidates = sorted(directory.glob("step-*.pt"), key=lambda p: int(p.stem.split("-")[1]))
    if not candidates:
        return 0, bytes(32).hex(), [], None
    path = candidates[-1]
    checksum = path.with_suffix(".pt.sha256")
    if not checksum.is_file() or digest(path) != checksum.read_text().strip():
        raise ValueError(f"latest checkpoint incomplete or corrupt: {path}")
    state = torch.load(path, map_location="cpu")
    update = int(state["update"])
    if (state["arm"] != arm or state["identity"] != identity or update <= 0
            or update > UPDATES or update % CHECKPOINT_EVERY
            or state["stream"] != prefix_stream(rows, ordered, update)):
        raise ValueError("checkpoint does not match the frozen run")
    model.load_state_dict(state["weights"])
    optim.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    if len(state["losses"]) != update:
        raise ValueError("checkpoint loss history is incomplete")
    return update, state["stream"], state["losses"], state.get("completion")


def run_updates(run, arm, workers, warmup, isolated_root=None, matched_root=None, paper_centers=False):
    rows, identity = checked_data(run)
    if paper_centers:
        if arm != DENSE_HANN or matched_root is None:
            raise ValueError("paper-center loss requires a separate matched dense run")
        identity["center_loss"] = "paper_grid_adjacent_negative_average"
    ordered = schedule(rows)
    if len(ordered) != UPDATES * BATCH:
        raise ValueError("unexpected training schedule length")
    if isolated_root is not None:
        validation = json.loads((isolated_root / "validation.json").read_text())
        if (arm != "f+h" or warmup or not validation["should_train"]
                or validation["manifest_sha256"] != identity["validation"]):
            raise ValueError("isolated balancing requires the prospective f+H validation gate")
        identity.update(activity_loss="isolated_known_class_average",
                        activity_source=digest(Path("src/model/single_band_tracks.py")),
                        step_source=digest(Path(__file__).with_name("single_band_four_arms.py")),
                        validation_decision=digest(isolated_root / "validation.json"))
    if matched_root is not None:
        identity.update(readout=arm, readout_source=digest(Path(
            "src/model/single_band_dense_hann.py" if arm == DENSE_HANN else "src/model/single_band_tracks.py")),
            step_source=digest(Path(__file__).with_name("single_band_four_arms.py")),
            protocol_sha256=digest(matched_root / "protocol.json"))
    directory = (matched_root or isolated_root or run) / ("warmup" if warmup else "arms") / arm
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if warmup and ((directory / "warmup.json").exists() or list(directory.glob("step-*.pt"))):
            raise FileExistsError("warmup output already exists")
        model = build(arm)
        optim, scaler = optimizer(model)
        start_update, stream, losses, completion = (0, bytes(32).hex(), [], None) if warmup else resume(
            directory, arm, identity, rows, ordered, model, optim, scaler)
        end_update = min(8, UPDATES) if warmup else UPDATES
        if start_update == end_update:
            if completion is None:
                raise ValueError("final checkpoint is missing its completion record")
            publish_json(directory / "training.json", completion)
            print(f"{arm} already completed {end_update} updates", flush=True)
            return
        references = ordered[start_update*BATCH:end_update*BATCH]
        dataset = FrozenViews(run / "data/train", rows, references, dense=arm == DENSE_HANN)
        loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=workers,
                            pin_memory=True, prefetch_factor=2 if workers else None,
                            generator=torch.Generator().manual_seed(SEED + start_update))
        start = time.monotonic()
        waits, samples = [], []
        iterator = iter(loader)
        torch.cuda.reset_peak_memory_stats()
        for update in range(start_update+1, end_update+1):
            waiting = time.monotonic()
            items = next(iterator)
            waits.append(time.monotonic()-waiting)
            items = gpu_batch(items)
            for retry in range(8):
                loss, succeeded = step(model, optim, scaler, items, balance_isolated=isolated_root is not None,
                                       paper_centers=paper_centers)
                if succeeded:
                    break
            else:
                raise RuntimeError("AMP repeatedly skipped the same update")
            if not np.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            losses.append(loss)
            offset = (update-1)*BATCH
            stream = extend_stream(stream, rows, ordered[offset:offset+BATCH])
            if update == start_update+1 or update % (2 if warmup else 50) == 0:
                print(arm, update, "loss", loss, "elapsed_s", round(time.monotonic()-start, 2), flush=True)
                gpu = gpu_utilization()
                if gpu is not None:
                    samples.append(gpu)
            if not warmup and update % CHECKPOINT_EVERY == 0:
                final = None
                if update == end_update:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic()-start
                    final = dict(arm=arm, identity=identity, seed=SEED, batch=BATCH, workers=workers,
                                 prefetch=2 if workers else 0, mixed_precision="fp16", updates=end_update,
                                 measured_from_update=start_update, stream=stream,
                                 mean_loss=float(np.mean(losses)), elapsed_s=elapsed,
                                 views_per_s=len(references)/elapsed, data_wait_s=sum(waits),
                                 data_wait_fraction=sum(waits)/elapsed,
                                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(), gpu_samples=samples)
                checkpoint(directory, dict(arm=arm, update=update, identity=identity, stream=stream,
                                            weights=model.state_dict(), optimizer=optim.state_dict(),
                                            scaler=scaler.state_dict(), losses=losses,
                                            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                                            completion=final))
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        result = dict(arm=arm, identity=identity, seed=SEED, batch=BATCH, workers=workers,
                      prefetch=2 if workers else 0, mixed_precision="fp16", updates=end_update,
                      measured_from_update=start_update, stream=stream,
                      mean_loss=float(np.mean(losses)), elapsed_s=elapsed,
                      views_per_s=len(references)/elapsed, data_wait_s=sum(waits),
                      data_wait_fraction=sum(waits)/elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), gpu_samples=samples)
        publish_json(directory / ("warmup.json" if warmup else "training.json"),
                     result if warmup else final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("warmup", "train"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--arm", choices=(*ARMS, DENSE_HANN), required=True)
    parser.add_argument("--workers", type=int, default=4)
    destinations = parser.add_mutually_exclusive_group()
    destinations.add_argument("--isolated-root", type=Path, help="validated isolated-line activity comparison")
    destinations.add_argument("--matched-root", type=Path, help="matched fixed-step detector comparison")
    parser.add_argument("--paper-centers", action="store_true")
    args = parser.parse_args()
    if args.arm == DENSE_HANN and args.matched_root is None:
        raise ValueError("dense training requires its matched protocol and separate output directory")
    if args.workers < 0 or not torch.cuda.is_available():
        raise ValueError("a GPU and a nonnegative worker count are required")
    torch.set_num_threads(1)
    run_updates(args.run, args.arm, args.workers, args.stage == "warmup", args.isolated_root,
                args.matched_root, paper_centers=args.paper_centers)


if __name__ == "__main__":
    main()
