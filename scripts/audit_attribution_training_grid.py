"""Audit immutable v2 views and run the established model on a fixed-grid sample."""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.motion_calibrated_train import sha
from scripts.trajlg_evaluate_checkpoint import load_model
from scripts.trajectory_paired_resume import install_vectorized_ota
from src.data.preprocess.attribution_grid import (
    SAMPLE_RATE_HZ, WINDOW_S, HOP_S, BIN_HZ, TIME_FRAMES, FREQUENCY_BINS,
    TILE_ORIGINS_HZ, OVERLAP_OWNERSHIP_HZ, check_tile, fixed_tiles,
)


def audit(corpus, study, output):
    manifest = corpus/"manifest.json"
    assert sha(manifest) == "7406b37b3cadce0eeff4700088b440af4bd20c889c9cb4bf74ef994dd2487a9a"
    mothers = json.loads(manifest.read_text())["mothers"]
    assert len(mothers) == 96
    views, active = 0, 0
    origins = Counter()
    for mother in mothers:
        path = corpus/mother["file"]
        assert sha(path) == mother["file_sha256"], path
        with np.load(path, allow_pickle=False) as samples:
            for name, info in mother["conditions"].items():
                if not info["accepted"]:
                    continue
                first_centers = None
                for shift in (0, SAMPLE_RATE_HZ//2):
                    prefix = f"{name}_{shift}_"
                    spec, time, origin = (samples[prefix+k] for k in ("mixture","centers_s","frequency_origin_hz"))
                    origin = origin.item()
                    check_tile(spec, time, origin)
                    if first_centers is None:
                        first_centers = time
                    else:
                        assert np.allclose(time-first_centers, .5, rtol=0, atol=1e-12)
                    expected = (mother["parameters"]["crop_sample"]+shift+SAMPLE_RATE_HZ/2)/SAMPLE_RATE_HZ
                    assert abs(time[0]-expected) <= 1e-12
                    f, present, starts = (samples[prefix+k] for k in ("f_hz","activity","band_start_hz"))
                    q, h = (samples[prefix+k] for k in ("q","h"))
                    assert f.shape == present.shape == starts.shape and f.shape[-1] == TIME_FRAMES
                    assert q.shape == h.shape == (*f.shape,17)
                    assert np.all((f[present] >= origin) & (f[present] < origin+FREQUENCY_BINS))
                    assert np.array_equal(starts, np.rint(f).astype(int)-8)
                    origins[origin] += 1
                    views += 1
                    active += int(present.sum())
    # 30–285 and 244–499 share 42 bins. Verify exact equality in the overlap
    # and use an actual fixed tile to test the established A2 entry point.
    rng = np.random.default_rng(19111903)
    t = np.arange(TIME_FRAMES*SAMPLE_RATE_HZ+SAMPLE_RATE_HZ//2)/SAMPLE_RATE_HZ
    waveform = (rng.normal(scale=.2,size=len(t))+.3*np.cos(2*np.pi*264.75*t)).astype(np.float32)
    head, tail = list(fixed_tiles(waveform,SAMPLE_RATE_HZ//2))
    assert np.array_equal(head[1][:,214:],tail[1][:,:42])
    owned = np.concatenate([(origin+np.arange(FREQUENCY_BINS))[own] for origin,_,_,own in (head,tail)])
    assert np.array_equal(owned,np.arange(30,500))
    run = study/"continuity_online_a40_formal_retry_20261118/B"
    checkpoint = run/"checkpoints/epoch53.ckpt"
    assert sha(checkpoint) == "3a2a29e7e93fd86f98f08333f109c3b5d2777db2970fc9419ffc531505c713e4"
    install_vectorized_ota()
    model = load_model(OmegaConf.load(run/"resolved_config.yaml"), str(checkpoint), "cpu")
    x = torch.from_numpy(np.stack([head[1],tail[1]])[:,None,:,:])
    with torch.inference_mode():
        y = model(x)["seg"]
    assert y.shape == x.shape and torch.isfinite(y).all()
    result = dict(mothers=len(mothers), views=views, active_component_frames=active,
                  old_origins_hz=dict(origins), input_shape=list(x.shape), output_shape=list(y.shape),
                  cpu_model="frozen A2 B epoch53", native=dict(sample_rate_hz=SAMPLE_RATE_HZ, window_s=WINDOW_S,
                  hop_s=HOP_S, bin_hz=BIN_HZ, time_frames=TIME_FRAMES, frequency_bins=FREQUENCY_BINS,
                  tile_origins_hz=TILE_ORIGINS_HZ, overlap_bins=42, ownership_boundary_hz=OVERLAP_OWNERSHIP_HZ),
                  manifest_sha256=sha(manifest), resized=False, external_normalization=False)
    with output.open("x") as handle:
        json.dump(result, handle, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus",type=Path)
    parser.add_argument("study",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.corpus,args.study,args.output)


if __name__ == "__main__":
    main()
