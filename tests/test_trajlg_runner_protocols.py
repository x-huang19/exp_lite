"""Protocol state machine, seed contract, and runner phase tests.

Bounded only: no training is launched anywhere in this file (design gate).
"""

import json
import os

import pytest
import torch

from src.experiments.run_artifacts import (
    AuditError,
    audit_run_config,
    create_run_dir,
    resolve_run_config,
    write_json_atomic,
)
from src.experiments.trajlg_protocols import (
    DATA_SEED,
    ProtocolStateMachine,
    check_seed_contract,
    get_rung,
)
from src.metrics.evaluation_adapters import state_to_json_safe
from src.metrics.unified_evaluator import UnifiedSegmentationEvaluator


# ------------------------------------------------------------- stage machine


def test_p4_stage_math_and_boundaries():
    machine = ProtocolStateMachine("P4")
    assert machine.total_epochs == 27
    assert [start for start, _ in machine.boundaries()] == [0, 3, 6, 9, 12, 15]
    assert machine.stage_for_epoch(0)["snrs"] == [-20]
    assert machine.stage_for_epoch(2)["epoch_in_stage"] == 2
    assert machine.stage_for_epoch(14)["snrs"] == [-28]  # last fixed epoch
    mixed = machine.stage_for_epoch(15)
    assert mixed["kind"] == "mixed" and mixed["epoch_in_stage"] == 0
    assert machine.stage_for_epoch(26)["kind"] == "mixed"
    with pytest.raises(ValueError):
        machine.stage_for_epoch(27)


def test_p1_single_fixed_stage_and_seeds():
    machine = ProtocolStateMachine("P1")
    assert machine.total_epochs == 5
    stages = machine.stages
    assert len(stages) == 1 and stages[0]["kind"] == "fixed"
    config = resolve_run_config("A1", "P1", 7777)
    check_seed_contract(config)


def test_max_epochs_assertion_blocks_drift():
    machine = ProtocolStateMachine("P1")
    with pytest.raises(ValueError):
        machine.assert_max_epochs(6)


# ------------------------------------------------------------ rung registry


@pytest.mark.parametrize("rung,variant", [("A1", "A1"), ("A2", "A2"), ("A5a", "A5a"), ("A5b", "A5b")])
def test_a_rungs_map_to_variants(rung, variant):
    info = get_rung(rung)
    assert info["family"] == "trajlg"
    assert info["experiment_variant"] == variant


def test_b0_maps_to_lite_family():
    assert get_rung("B0")["family"] == "bi_eg_pglg_lite"


def test_unknown_rung_rejected():
    with pytest.raises(KeyError):
        get_rung("A9")


# ------------------------------------------------------------ seed contract


def test_seed_roles_must_stay_separate():
    good = resolve_run_config("A2", "P4", 42)
    check_seed_contract(good)  # data_seed frozen; 42 declared for P4
    bad_population = dict(good, data_seed=42)
    with pytest.raises(ValueError):
        check_seed_contract(bad_population)
    # resolve itself refuses seeds not declared by the protocol...
    with pytest.raises(ValueError):
        resolve_run_config("A2", "P1", 6)
    # ...and the contract checker independently rejects a mutated config.
    with pytest.raises(ValueError):
        check_seed_contract(dict(good, model_seed=999))


def test_resolve_config_shape():
    config = resolve_run_config("A4", "P4", 7777)
    assert config["data_seed"] == DATA_SEED
    assert config["total_epochs"] == 27
    assert config["experiment_variant"] == "A4"
    assert len(config["stage_boundaries"]) == 6


# ----------------------------------------------------------------- artifacts


def test_run_dir_collision_safe(tmp_path):
    root = str(tmp_path / "runs")
    path_a = create_run_dir(root, "A2", "P1", 7777)
    path_b = create_run_dir(root, "A2", "P1", 7777)  # same second is fine
    assert path_a != path_b and os.path.isdir(path_a) and os.path.isdir(path_b)


def test_audit_passes_and_writes_report(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"population": "semantic-v3"}')
    from src.experiments.run_artifacts import file_sha256_prefix

    config = resolve_run_config("B0", "P1", 7777)
    run_dir = str(tmp_path / "run")
    os.makedirs(run_dir)
    report = audit_run_config(
        config,
        run_dir=run_dir,
        manifest_path=str(manifest),
        expected_manifest_prefix=file_sha256_prefix(str(manifest)),
    )
    assert report["ok"]
    saved = json.load(open(os.path.join(run_dir, "audit.json")))
    assert saved["ok"] and saved["manifest_hash_prefix"]


def test_audit_fails_on_manifest_hash_mismatch(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"population": "tampered"}')
    config = resolve_run_config("A1", "P1", 7777)
    run_dir = str(tmp_path / "run")
    os.makedirs(run_dir)
    with pytest.raises(AuditError):
        audit_run_config(config, run_dir=run_dir, manifest_path=str(manifest))
    saved = json.load(open(os.path.join(run_dir, "audit.json")))
    assert not saved["ok"] and any("manifest hash" in p for p in saved["problems"])


def test_audit_fails_on_undeclared_seed(tmp_path, capsys):
    # resolve refuses undeclared seeds outright...
    with pytest.raises(ValueError):
        resolve_run_config("A1", "P4", 12345)
    # ...and the CLI audit leaves a failed report on disk.
    from scripts.trajlg_runner import main

    run_root = str(tmp_path / "runs")
    code = main(["audit", "--rung", "A1", "--protocol", "P4", "--model-seed", "12345", "--run-root", run_root])
    assert code == 2
    capsys.readouterr()
    reports = []
    for base, _, files in os.walk(run_root):
        if "audit.json" in files:
            reports.append(json.load(open(os.path.join(base, "audit.json"))))
    assert reports and not reports[0]["ok"]


# ------------------------------------------------------------ runner phases


def test_runner_cli_dry_paths(tmp_path, capsys):
    from scripts.trajlg_runner import main

    # resolve: pure JSON on stdout.
    assert main(["resolve", "--rung", "A2", "--protocol", "P1", "--model-seed", "7777"]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["experiment_variant"] == "A2"

    # train: prints the command, refuses to launch even with --execute.
    assert main(["train", "--rung", "A2", "--protocol", "P1", "--model-seed", "7777"]) == 0
    out = capsys.readouterr().out
    assert "python train.py --config-name train_bi_eg_traj_lg" in out
    assert "model.pglg.experiment_variant=A2" in out
    with pytest.raises(SystemExit):
        main(["train", "--rung", "A2", "--protocol", "P1", "--model-seed", "7777", "--execute"])

    # evaluate: merge two count files into one metrics report.
    evaluator = UnifiedSegmentationEvaluator()
    logits = torch.randn(2, 1, 8, 16)
    target = (torch.rand(2, 1, 8, 16) > 0.9).float()
    paths = []
    for half in range(2):
        ev = UnifiedSegmentationEvaluator()
        ev.update(logits[half * 1 : half * 1 + 1], target[half * 1 : half * 1 + 1])
        path = str(tmp_path / f"counts_{half}.json")
        write_json_atomic(path, {"counts": state_to_json_safe(ev.state())})
        paths.append(path)
    metrics_out = str(tmp_path / "metrics.json")
    assert main(["evaluate", "--counts", str(tmp_path / "counts_*.json"), "--output", metrics_out]) == 0
    direct = UnifiedSegmentationEvaluator()
    direct.update(logits, target)
    merged_metrics = json.load(open(metrics_out))
    assert merged_metrics["overall"]["positive_count"] == direct.compute()["overall"]["positive_count"]

    # summarize: report keeps historical scores quarantined in the reference section.
    summary_out = str(tmp_path / "summary.json")
    assert (
        main(
            [
                "summarize",
                "--metrics",
                metrics_out,
                "--output",
                summary_out,
                "--rung",
                "A2",
                "--protocol",
                "P1",
                "--model-seed",
                "7777",
            ]
        )
        == 0
    )
    summary = json.load(open(summary_out))
    assert summary["primary"]["positive_count"] == merged_metrics["overall"]["positive_count"]
    assert summary["reference_section"]["entries"] == []
