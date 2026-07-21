#!/usr/bin/env python3
"""Read and validate a field from best_checkpoint.json."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--field", default="best_model_path")
    args = parser.parse_args()
    manifest = Path(args.manifest).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    with manifest.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if args.field not in payload or payload[args.field] in (None, ""):
        raise KeyError(f"Missing manifest field: {args.field}")
    value = payload[args.field]
    if args.field in ("best_model_path", "config_path") and not Path(value).is_file():
        raise FileNotFoundError(f"Manifest {args.field} does not exist: {value}")
    print(value)


if __name__ == "__main__":
    main()
