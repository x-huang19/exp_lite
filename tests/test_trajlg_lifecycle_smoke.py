"""Tiny lifecycle smoke: the full harness chain on a micro model.

resolve -> run dir -> audit -> construct -> train steps -> evaluate pass ->
counts -> efficiency -> metrics -> summary. This is the bounded lifecycle
check the design gate requires; it never launches a real experiment.
"""

import copy
import glob
import json
import os

import torch

from src.experiments.efficiency import collect_efficiency, write_efficiency
from src.experiments.run_artifacts import (
    build_provenance,
    create_run_dir,
    file_sha256_prefix,
    resolve_run_config,
    write_json_atomic,
)
from src.experiments.trajlg_protocols import check_seed_contract
from src.metrics.evaluation_adapters import SegmentationEvaluationAdapter, state_to_json_safe
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from tests.test_bi_eg_traj_lg_forward import _tiny_config
from tests.test_trajlg_variants import _variant_config


class _FakeBatch:
    def __init__(self, ground_truth, metadata=None, is_noise_only=None):
        self.ground_truth = ground_truth
        self.valid_mask = None
        self.is_noise_only = is_noise_only
        self.metadata = metadata


def test_tiny_lifecycle_smoke(tmp_path):
    # ---- resolve + audit ---------------------------------------------------
    config = resolve_run_config("A2", "P1", 7777)
    check_seed_contract(config)
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"seed": 20260724}')

    from scripts.trajlg_runner import main as runner_main

    code = runner_main(
        [
            "audit",
            "--rung",
            "A2",
            "--protocol",
            "P1",
            "--model-seed",
            "7777",
            "--run-root",
            str(tmp_path / "runs"),
            "--manifest",
            str(manifest),
            "--manifest-prefix",
            file_sha256_prefix(str(manifest)),
        ]
    )
    assert code == 0
    # The audit phase owns the collision-safe run directory; adopt it.
    candidates = sorted(glob.glob(os.path.join(str(tmp_path / "runs"), "*", "audit.json")))
    assert len(candidates) == 1
    run_dir = os.path.dirname(candidates[0])
    assert len(glob.glob(os.path.join(str(tmp_path / "runs"), "*", "audit.json"))) >= 1

    # ---- construct + identity ---------------------------------------------
    torch.manual_seed(7777)  # model seed drives weight init in the smoke
    model = BiEGTrajLGNet(_variant_config("A2"))
    manifest_model = model.variant_manifest()
    assert manifest_model["variant"] == "A2"
    write_json_atomic(os.path.join(run_dir, "variant_manifest.json"), manifest_model)

    # ---- three training steps ----------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    model.train()
    for _ in range(3):
        x = torch.randn(2, 1, 16, 32)
        label = (torch.rand(2, 1, 16, 32) > 0.8).float()
        outputs = model(x)
        total = model._loss(outputs, label, None)
        assert torch.isfinite(total)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        losses.append(float(total))
    write_json_atomic(os.path.join(run_dir, "train_smoke.json"), {"losses": losses})

    # ---- evaluation pass through the shared adapter -------------------------
    adapter = SegmentationEvaluationAdapter(evaluator=__import__(
        "src.metrics.unified_evaluator", fromlist=["UnifiedSegmentationEvaluator"]
    ).UnifiedSegmentationEvaluator())
    model.eval()
    with torch.no_grad():
        for step in range(2):
            logits = model(torch.randn(2, 1, 16, 32))["seg"]
            batch = _FakeBatch(
                (torch.rand(2, 1, *logits.shape[-2:]) > 0.85).float(),
                metadata=[
                    {"snr": -20, "track_type": "smooth_random_walk"},
                    {"snr": -20, "track_type": "weak_visible"},
                ],
                is_noise_only=torch.tensor([False, True]),
            )
            adapter.update_from_batch({"seg": logits}, batch)
    write_json_atomic(os.path.join(run_dir, "counts.json"), {"counts": state_to_json_safe(adapter.state())})

    # ---- efficiency artifact -------------------------------------------------
    write_efficiency(
        os.path.join(run_dir, "efficiency.json"),
        collect_efficiency(model, variant_manifest=manifest_model, input_size=(1, 1, 16, 32)),
    )
    efficiency = json.load(open(os.path.join(run_dir, "efficiency.json")))
    assert efficiency["trainable_parameters"] == manifest_model["trainable_param_count"]

    # ---- runner evaluate + summarize ----------------------------------------
    metrics_out = os.path.join(run_dir, "metrics.json")
    summary_out = os.path.join(run_dir, "summary.json")
    assert (
        runner_main(["evaluate", "--counts", os.path.join(run_dir, "counts.json"), "--output", metrics_out,
                     "--checkpoint", "/fake/checkpoints/A2_last.ckpt"]) == 0
    )
    assert (
        runner_main(["summarize", "--metrics", metrics_out, "--output", summary_out,
                     "--rung", "A2", "--protocol", "P1", "--model-seed", "7777"]) == 0
    )

    summary = json.load(open(summary_out))
    assert summary["primary"]["sample_count"] == 4.0
    assert "f1" in summary["primary"] and summary["checkpoint_path"].endswith("A2_last.ckpt")
    assert summary["buckets"]["track=weak_visible"]["sample_count"] == 2.0
    assert summary["primary"]["h0_sample_count"] == 2.0
    assert summary["reference_section"]["entries"] == []

    expected_files = {
        "audit.json", "run_config.json", "variant_manifest.json",
        "train_smoke.json", "counts.json", "efficiency.json",
        "metrics.json", "summary.json",
    }
    present = set(os.listdir(run_dir))
    missing = expected_files - present
    assert not missing, f"lifecycle artifacts missing: {missing}"
