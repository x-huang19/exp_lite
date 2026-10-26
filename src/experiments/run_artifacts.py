"""Run-directory, provenance, and audit helpers for the TrajLG program."""

import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid
from typing import Any, Dict, Optional

from src.experiments.trajlg_protocols import (
    DATA_SEED,
    ProtocolStateMachine,
    check_seed_contract,
    get_protocol,
    get_rung,
)

#: Content-hash prefix of the frozen semantic-v3 dataset manifest
#: (/data/gpfs/panguanglin/cds/huangxian/freq_line_new_0724/dataset_manifest.json).
#: Captured in hx4 on 2026-08-25; full sha256:
#: 367b1313a948d39a946ba18c4b335fa5f12a73695205f01396f48e88efcdd840
EXPECTED_MANIFEST_PREFIX = "367b13"


class AuditError(RuntimeError):
    """Raised when a run configuration fails the pre-training audit."""


def build_provenance(repo_root: Optional[str] = None) -> Dict[str, Any]:
    """Capture what produced a run. Missing facts stay 'unknown', never guessed."""
    root = Path(repo_root or os.getcwd())
    frozen_identity = root / '.source_identity.json'
    if frozen_identity.exists():
        return {**json.loads(frozen_identity.read_text()),
                'created_utc': datetime.datetime.utcnow().isoformat() + 'Z'}
    commit = "unknown"
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=repo_root,
        )
        if result.returncode == 0:
            commit = result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    source_hash = hashlib.sha256()
    for directory in ('src', 'scripts', 'config'):
        for path in sorted((root / directory).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.yaml', '.yml'):
                source_hash.update(str(path.relative_to(root)).encode() + b'\0' + path.read_bytes())
    entrypoint = root / 'train.py'
    if entrypoint.exists():
        source_hash.update(b'train.py\0' + entrypoint.read_bytes())
    return {
        "git_commit": commit,
        "source_sha256": source_hash.hexdigest(),
        # The generator commit is not recorded inside the manifest; record the
        # limitation instead of inventing a value (parent design contract).
        "generator_commit": "unknown",
        "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
    }


def file_sha256_prefix(path: str, length: int = 6) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:length]


def create_run_dir(root: str, rung: str, protocol: str, model_seed: int) -> str:
    """Collision-safe run directory: name + timestamp + random suffix.

    A same-second launch of identical coordinates still gets distinct dirs;
    if even that collides (clock rewind), a counter is appended.
    """
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{rung}_{protocol}_seed{int(model_seed)}_{stamp}_{uuid.uuid4().hex[:6]}"
    path = os.path.join(root, base)
    counter = 1
    while os.path.exists(path):
        path = os.path.join(root, f"{base}_{counter}")
        counter += 1
    os.makedirs(path, exist_ok=False)
    return path


def write_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(tmp_path, path)


def resolve_run_config(rung: str, protocol: str, model_seed: int) -> Dict[str, Any]:
    """Single source of truth for one experiment row (no training side effects)."""
    rung_info = get_rung(rung)
    machine = ProtocolStateMachine(protocol)
    protocol_info = get_protocol(protocol)
    seeds = protocol_info["model_seeds"]
    if int(model_seed) not in [int(s) for s in seeds]:
        raise ValueError(f"model_seed {model_seed} not declared for {protocol}: {seeds}")
    return {
        "rung": rung,
        "family": rung_info["family"],
        "experiment_variant": rung_info.get("experiment_variant"),
        "protocol": protocol,
        "model_seed": int(model_seed),
        "data_seed": DATA_SEED,
        "total_epochs": machine.total_epochs,
        "protocol_overrides": list(protocol_info.get("overrides", [])),
        "stage_boundaries": [
            {"start_epoch": start, **stage} for start, stage in machine.boundaries()
        ],
    }


def audit_run_config(
    run_config: Dict[str, Any],
    run_dir: str,
    manifest_path: Optional[str] = None,
    expected_manifest_prefix: str = EXPECTED_MANIFEST_PREFIX,
) -> Dict[str, Any]:
    """Pre-training audit. Any failure raises AuditError with the reason.

    Checks: seed-role separation, stage-machine totals, rung resolvability,
    and — when a manifest is supplied — its content hash prefix.
    """
    problems: list = []
    try:
        check_seed_contract(run_config)
    except ValueError as error:
        problems.append(str(error))

    try:
        machine = ProtocolStateMachine(run_config["protocol"])
        machine.assert_max_epochs(run_config["total_epochs"])
        for boundary in run_config.get("stage_boundaries", []):
            machine.stage_for_epoch(boundary["start_epoch"])
    except (KeyError, ValueError) as error:
        problems.append(f"protocol state machine: {error}")

    try:
        get_rung(run_config["rung"])
    except KeyError as error:
        problems.append(str(error))

    manifest_hash = None
    if manifest_path is not None:
        if not os.path.isfile(manifest_path):
            problems.append(f"dataset manifest not readable: {manifest_path}")
        else:
            manifest_hash = file_sha256_prefix(manifest_path)
            if manifest_hash != expected_manifest_prefix:
                problems.append(
                    f"manifest hash prefix {manifest_hash!r} != expected {expected_manifest_prefix!r}"
                )

    report = {
        "ok": not problems,
        "problems": problems,
        "manifest_hash_prefix": manifest_hash,
        "run_config": run_config,
    }
    write_json_atomic(os.path.join(run_dir, "audit.json"), report)
    if problems:
        raise AuditError("; ".join(problems))
    return report
