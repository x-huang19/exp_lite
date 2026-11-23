"""Run the four recovery arms through one real batch, update, decode and score."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.audit_attribution_training_inputs import write_json
from scripts.motion_calibrated_train import sha
from scripts.trajectory_attribution_pilot import link_candidates
from src.metrics.weak_line_recovery import recovery_outcome
from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from src.model.weak_line_recovery import ARMS, RecoveryModel, decode_tracks, read_sample, recovery_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.development / "manifest.json").read_text())["mothers"]
    for row in rows:
        p = row["parameters"]
        shape = row["conditions"]["shape"]
        if p["layer"] != "near" or not shape["accepted"] or shape["views"]["0"]["q_h_l1"][1] < .05:
            continue
        path = args.development / row["file"]
        assert sha(path) == row["file_sha256"]
        sample = read_sample(path, "shape", 0, p)
        if sample["anchor_valid"][0].sum() == 2 and sample["attribution_valid"][0].sum() > 12:
            break
    else:
        raise ValueError("no near shape example with valid anchor and distinct H/Q")
    assert sample["mixture"].shape == (2, 256, 256)
    assert torch.max(abs(sample["q"]-sample["h"])) > .02
    batch = {k: t.unsqueeze(0).cuda() for k, t in sample.items()}
    cfg = OmegaConf.load("config/model/bi_eg_traj_lg.yaml")
    cfg.pglg.experiment_variant = "A2"
    result = {}
    before = p["onset_s"]-p["fall_s"]
    after = p["onset_s"]+p["duration_s"]+p["rise_s"]
    for arm in ARMS:
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        model = RecoveryModel(BiEGTrajLGNet(cfg), arm).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        output = model(batch["mixture"])
        loss = recovery_loss(output, batch, arm)
        assert torch.isfinite(loss), arm
        head = model.track_head if model.track_head is not None else model.backbone.seg_head
        weights = next(head.parameters())
        old = weights.detach().clone()
        loss.backward()
        assert weights.grad is not None and weights.grad.isfinite().all()
        opt.step()
        assert not torch.equal(weights.detach(), old)
        with torch.no_grad():
            tracks = decode_tracks(model.eval()(batch["mixture"]), .5, link_candidates)
        assert tracks.ndim == 2 and tracks.shape[-1] == 256
        assert np.isfinite(tracks[~np.isnan(tracks)]).all()
        score = recovery_outcome(sample["f_hz"].numpy(), sample["attribution_valid"].numpy(),
                                 sample["centers_s"].numpy(), before, after, tracks)
        result[arm] = dict(loss=float(loss.detach()), parameter_updated=True, decoded_tracks=len(tracks),
                           score=score, max_allocated_bytes=torch.cuda.max_memory_allocated())
        del model, opt, weights, loss, output
    assert result["f+h"]["loss"] != result["f+q"]["loss"]
    write_json(args.output, dict(sample=row["file"], condition="shape", gpu=torch.cuda.get_device_name(),
                                 source_sha256=row["file_sha256"], arms=result))


if __name__ == "__main__":
    main()
