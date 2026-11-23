"""Verify the approved DeepShip split using headers and exact PCM digests."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scipy.io import wavfile

from scripts.motion_calibrated_train import sha


SPLITS = ("train", "validation", "test")
SECONDS = 272
RATE = 32000
DRAFT_SHA = "1905345dcc17d4369b6d8aefaee7847e0004b39c819bf5621eee0c50f788b9b1"


def verify_recording(source, row, expected):
    path = (source / row["path"]).resolve()
    if not path.is_relative_to(source):
        raise ValueError("recording path escapes its source directory")
    rate, audio = wavfile.read(path, mmap=True)
    if rate != RATE or audio.ndim != 1 or len(audio) != row["samples"]:
        raise ValueError("recording header differs from inventory")
    block_size = RATE * SECONDS
    if len(audio) < block_size:
        raise ValueError("recording is shorter than one complete block")
    file_hash = sha(path)
    audio_hash = sha256(audio).hexdigest()
    blocks = [
        dict(start_sample=start, stop_sample=start + block_size,
             audio_sha256=sha256(audio[start:start + block_size]).hexdigest())
        for start in range(0, len(audio) - block_size + 1, block_size)
    ]
    if expected is not None:
        if (expected["file_sha256"] != file_hash
                or expected["audio_prefix_sha256"] != blocks[0]["audio_sha256"]):
            raise ValueError("reserved recording differs from prior file or prefix SHA256")
    return {**row, "sample_rate_hz": rate, "file_sha256": file_hash,
            "audio_sha256": audio_hash, "blocks": blocks}


def keys(row):
    for field in ("path", "encounter", "vessel", "file_sha256", "audio_sha256"):
        yield field, row[field]
    for day in row["dates"]:
        yield "date", day
    for block in row["blocks"]:
        yield "272s_audio", block["audio_sha256"]


def audit(source, draft_path):
    draft_hash = sha(draft_path)
    if draft_hash != DRAFT_SHA:
        raise ValueError("recording draft checksum differs from reviewed plan")
    draft = json.loads(draft_path.read_text())
    inventory_path = Path(draft["source"])
    if sha(inventory_path) != draft["source_sha256"]:
        raise ValueError("source inventory checksum differs from reviewed draft")
    inventory = json.loads(inventory_path.read_text())
    prior = {r["path"]: r for r in inventory["candidates"]}
    owners, errors, recordings = {}, [], {}
    reserved_seen = set()
    for split in SPLITS:
        recordings[split] = []
        for row in draft["recordings"][split]:
            path = row["path"]
            if path in draft["reserved"]:
                if draft["reserved"][path] != split or path not in prior:
                    errors.append(dict(path=path, reason="reserved_role_conflict"))
                    continue
                reserved_seen.add(path)
            try:
                record = verify_recording(source, row, prior.get(path))
            except (OSError, ValueError) as error:
                errors.append(dict(path=path, reason=str(error)))
                continue
            for field, value in keys(record):
                old_split, old_path = owners.setdefault((field, value), (split, path))
                if old_split != split:
                    errors.append(dict(field=field, value=value, first=[old_split, old_path], second=[split, path]))
            recordings[split].append(record)
        print(split, len(recordings[split]), "verified recordings", flush=True)
    if set(draft["reserved"]) != reserved_seen:
        errors.append(dict(reason="reserved_recording_missing"))
    summary = {
        split: dict(recordings=len(rows), windows272=sum(len(r["blocks"]) for r in rows),
                    available_s=sum(r["samples"] for r in rows) / RATE,
                    categories=dict(Counter(r["category"] for r in rows)))
        for split, rows in recordings.items()
    }
    if summary != draft["summary"]:
        errors.append(dict(reason="verified_totals_differ_from_draft"))
    return dict(passed=not errors, source=str(source), draft_sha256=draft_hash,
                inventory_sha256=draft["source_sha256"], verified_reserved=len(reserved_seen),
                draft_conflicts=len(draft["excluded"]), summary=summary, errors=errors, recordings=recordings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.source.resolve(), args.draft)
    staging = args.output.with_suffix(".json.tmp")
    with staging.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    staging.replace(args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "recordings"}), flush=True)
    if not result["passed"]:
        raise SystemExit("recording split verification failed")


if __name__ == "__main__":
    main()
