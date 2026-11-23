"""Near-line source envelopes on fixed, replayable single-band backgrounds."""

import numpy as np

from scripts.weak_line_recovery_data import rng
from scripts.weak_line_single_band import render_single_band, single_band_family, single_band_parameters, weak_band_powers
from src.data.preprocess.trajectory_attribution import FRAMES, HALF_BAND
from src.data.preprocess.trajectory_attribution_v2 import _wave


def near_requests(split, roots, *, block_offset=0):
    """Four visible, two merged and two natural requests per root, in shuffled order."""
    for block, root in enumerate(roots, start=block_offset):
        near = [p for p in single_band_parameters(split, root) if p["layer"] == "near"]
        strata = rng(root, 0, 31).permutation(["visible"] * 4 + ["merged"] * 2 + ["natural"] * 2)
        if len(near) != len(strata):
            raise ValueError("expected eight near mothers per root")
        for i, (original, group) in enumerate(zip(near, strata)):
            background = ("white", "colored", "nonstationary")[(8 * block + i) % 3]
            base = dict(original, recipe=background, recording=None)
            p = dict(base)
            if group != "natural":
                draw = rng(root, p["index"], 32)
                visible = group == "visible"
                p.update(spacing_hz=float(draw.uniform(2.45, 2.90) if visible else draw.uniform(1.9, 2.6)),
                         depth_db=float(draw.uniform(6., 8.) if visible else draw.uniform(10., 14.)),
                         duration_s=float(draw.uniform(6., 10.)), neighbor_depth_db=float(draw.uniform(0., 2.)),
                         target_band_snr_db=float(draw.uniform(6., 9.) if visible else draw.uniform(-1., 3.)),
                         neighbor_band_delta_db=float(draw.uniform(1., 4.) if visible else draw.uniform(9., 13.)))
            yield dict(group=str(group), original=base, p=p)


def secondary_lines(p, count):
    """Draw separated additions while protecting the core and its far control."""
    draw = rng(p["root"], p["index"], 34)
    extras = []
    for _ in range(200):
        if len(extras) == count:
            return extras
        hz = float(draw.uniform(39., 276.))
        if abs(hz - p["center_hz"]) < 26 or any(abs(hz - e["hz"]) < 12 for e in extras):
            continue
        extras.append(dict(hz=hz, amplitude=float(.3 * 10**(draw.uniform(-6, 6)/20)),
                           phase=float(draw.uniform(0, 2*np.pi))))
    if len(extras) != count:
        raise ValueError("could not place separated secondary lines")
    return extras


def scene_requests(split, roots, *, wide_counts=False):
    """Shuffle full-band counts across mothers, independently of the near-pair strata."""
    for root in roots:
        near = list(near_requests(split, [root], block_offset=root % 3))
        tiers = range(2, 10) if wide_counts else [2, 2, 2, 3, 3, 3, 4, 4]
        counts = rng(root, 0, 33).permutation(tiers)
        for request, count in zip(near, counts):
            request.update(line_count=int(count), extra_lines=secondary_lines(request["p"], count - 2))
        isolated = [p for p in single_band_parameters(split, root) if p["layer"] == "isolated"]
        controls = []
        for j, idx in enumerate(rng(root, 0, 35).permutation(len(isolated))[:4]):
            p = dict(isolated[idx], recording=None, recipe=("white", "colored", "nonstationary")[(root+j) % 3])
            count = int(j >= 2)
            controls.append(dict(group="single" if count else "background", p=p, original=p,
                                 line_count=count, extra_lines=[]))
        requests = near + controls
        for idx in rng(root, 0, 36).permutation(len(requests)):
            yield requests[idx]


def _core_family(request, **options):
    """Return all paired interventions on the unmodified reference background."""
    p, base = request["p"], request["original"]
    if request["group"] in ("natural", "single"):
        yield from single_band_family(base, **options)
        return
    _, _, _, background = next(single_band_family(base))
    conditions = single_band_family(p, **options)
    _, waves, tracks, _ = next(conditions)
    powers = weak_band_powers(p, waves, tracks, background)
    target_gain = 10 ** ((p["target_band_snr_db"] - powers["same_band_snr_db"]) / 20)
    neighbor_gain = target_gain * 10 ** ((p["neighbor_band_delta_db"] - powers["contrast_db"]) / 20)
    gains = (target_gain, neighbor_gain)
    def scale(components):
        if components is None:
            return None
        return [wave * gains[i] if i < 2 else wave for i, wave in enumerate(components)]
    yield "reference", scale(waves), tracks, background
    for kind, changed, frequency, _ in conditions:
        yield kind, scale(changed), frequency, background


def recovery_family(request, **options):
    """Keep the same secondary waveforms and IDs across paired core interventions."""
    if "line_count" in request and options.get("extra_centers"):
        raise ValueError("variable-count requests already specify all secondary lines")
    if request.get("line_count") == 0:
        _, _, _, bg = next(single_band_family(request["original"]))
        yield "reference", [], [], bg
        return
    extras = request.get("extra_lines", [])
    conditions = _core_family(request, **options)
    if not extras:
        yield from conditions
        return
    kind, core, tracks, bg = next(conditions)
    extra_tracks = [np.full_like(tracks[0], e["hz"]) for e in extras]
    extra_waves = [_wave(np.full_like(core[0], e["amplitude"]), f, e["phase"])
                   for e, f in zip(extras, extra_tracks)]
    yield kind, core + extra_waves, tracks + extra_tracks, bg
    for kind, changed, freq, background in conditions:
        if kind == "background":
            yield kind, changed, freq, background
        else:
            yield ("without_neighbor" if kind == "isolated" else kind,
                   None if changed is None else changed + extra_waves, freq + extra_tracks, background)


def render_condition(request, kind, waves, tracks, background, **options):
    p = request["p"]
    if kind == "without_neighbor":
        p = dict(p, spacing_hz=None)
    sample = render_single_band(p, waves, tracks, background, **options)
    if kind == "without_neighbor":
        sample["physical_id"][1:] += 1
    if len(waves) == 0:
        for field in ("h", "q"):
            sample[field] = np.empty((0, FRAMES, 2 * HALF_BAND + 1), dtype=np.float32)
        sample["band_start_hz"] = np.empty((0, FRAMES), dtype=np.int64)
        sample["shape_valid"] = np.empty((0, FRAMES), dtype=bool)
        sample["mixture_peak_hz"] = np.empty((0, FRAMES), dtype=float)
        if options.get("check_clean", False):
            sample["clean_position_valid"] = np.empty((0, FRAMES), dtype=bool)
    return sample
