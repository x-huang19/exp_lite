import numpy as np
from types import SimpleNamespace

from src.data.module.simulate_line_dataset import DatasetOnlineGenerate
from src.data.preprocess.spec_augment import generate_spec_v4_mainline
import src.data.preprocess.spec_augment as spec_augment


def test_v4_pair_keeps_physical_states_and_background_distinct():
    rendered = {
        variant: generate_spec_v4_mainline(
            snr=-20, variant=variant, seed=1234, split="test", scene_id="test:1234:0"
        )
        for variant in ("A", "B", "C", "D", "H0")
    }
    a_spec, a_label, a = rendered["A"]
    _, b_label, b = rendered["B"]
    _, c_label, c = rendered["C"]
    _, d_label, d = rendered["D"]
    _, h0_label, h0 = rendered["H0"]

    for _, _, metadata in rendered.values():
        assert metadata["scene_id"] == "test:1234:0"
        assert metadata["background_recording_id"] == a["background_recording_id"]
        assert metadata["background_power"] == a["background_power"]
        assert metadata["noise_seed"] == a["noise_seed"]

    target_id = b["target_component_id"]
    target_b = b["line_tracks"][target_id]
    target_c = c["line_tracks"][target_id]
    target_d = d["line_tracks"][target_id]
    assert np.array_equal(target_b["f_emit_hz"], target_c["f_emit_hz"])
    assert np.all(target_b["active"])
    assert target_b["weak"].any() and np.array_equal(target_b["weak"], target_b["fade"])
    assert b_label[b["weak_mask"]].all()  # nonzero fading remains positive supervision
    assert c_label[c["weak_mask"]].all()
    assert c["neighbor_spacing_hz"] in (1.0, 2.0, 4.0)
    assert any(line["role"] == "background_neighbor" for line in c["line_tracks"])
    assert np.array_equal(a_label, b_label)  # weak samples keep their center-line GT

    off = target_d["true_off"]
    assert off.any() and not target_d["active"][off].any()
    off_frames = np.flatnonzero(off)
    target_bins = np.floor(target_d["f_emit_hz"]).astype(int)
    assert np.all(d_label[off_frames, target_bins[off_frames]] == 0.0)
    assert np.all(d["valid_mask"][off_frames, target_bins[off_frames]] == 1.0)
    assert np.any(d["boundary_mask"])
    assert np.all(d["valid_mask"][d["boundary_mask"]] == 0.0)

    assert h0_label.sum() == 0 and not h0["line_tracks"]
    assert a_spec.shape == (256, 256)
    assert h0["background_power"] == a["background_power"]


def test_v4_unknown_mask_is_ignored_without_marking_a_true_off():
    spec, label, metadata = generate_spec_v4_mainline(
        snr=-20, variant="A", seed=5678, split="test", unknown_frame_range=(10, 12)
    )
    target = metadata["line_tracks"][metadata["target_component_id"]]
    bins = np.floor(target["f_emit_hz"]).astype(int)
    frames = np.arange(10, 12)
    assert np.all(target["unknown"][frames])
    assert not np.any(target["true_off"])
    assert np.all(metadata["valid_mask"][frames, bins[frames]] == 0.0)
    assert np.all(label[frames, bins[frames]] == 0.0)
    assert spec.shape == label.shape


def test_measured_20hz_crop_preserves_physical_frequency_and_shared_metrics():
    from src.metrics.paired_scene_evaluator import PairedSceneEvaluator
    from src.loss.trajectory_correlation_loss import TrajectoryCorrelationLoss
    import torch
    wave=np.random.default_rng(7).normal(size=16*2000).astype(np.float32)
    rendered=[generate_spec_v4_mainline(variant='A',seed=33,n_frames=16,
        external_background=wave,injected_tracks=[np.full(16,49.)],frequency_origin_hz=origin)
        for origin in (0,20)]
    assert np.array_equal(rendered[1][0][:,:236],rendered[0][0][:,20:])
    assert np.all(rendered[0][1][:,49]==1) and np.all(rendered[1][1][:,29]==1)
    values=[];losses=[]
    for spectrum,label,meta in rendered:
        assert np.all(meta['line_tracks'][0]['f_emit_hz']==49.)
        evaluator=PairedSceneEvaluator()
        evaluator.update(torch.as_tensor(np.where(label>0,8.,-8.))[None],[meta])
        values.append(evaluator.compute()['overall'])
        probability=torch.full((1,8,8,4,128),.125)
        loss,_=TrajectoryCorrelationLoss((-8,-4,-2,-1,1,2,4,8),range(-3,4))(
            probability,[meta],torch.as_tensor(label)[None,None])
        losses.append(loss)
    assert values[0]['frequency_mae_hz']==values[1]['frequency_mae_hz']==0
    assert values[0]['unmatched_line_frame_ratio']==values[1]['unmatched_line_frame_ratio']==0
    assert torch.allclose(*losses)


def test_v4_descriptors_pair_snr_and_isolate_split_and_epoch():
    cfg = SimpleNamespace(
        simulation={
            "version": "line_sim_v4_mainline",
            "split": "train",
            "seed": 12345,
            "validation_seed": 67890,
            "test_seed": 98760,
        },
        len_each_epoch=20,
        noise_type="white",
        jtc_noise_matpath=None,
        random_snr=True,
        snr_range=[-28, -19],
        snr=-20,
    )
    train = DatasetOnlineGenerate(cfg, pipeline=[], dataset_role="train")
    quartet = [train.v4_sample_descriptor(index) for index in (0, 3, 5, 7)]
    assert [item["variant"] for item in quartet] == ["A", "B", "C", "D"]
    assert len({item["scene_id"] for item in quartet}) == 1
    assert len({item["sample_id"] for item in quartet}) == 4
    assert len({item["requested_snr_db"] for item in quartet}) == 1
    assert len({item["noise_seed"] for item in quartet}) == 1
    assert quartet[0]["requested_snr_db"] in range(-28, -18)

    next_epoch = train.v4_sample_descriptor(0, epoch=1)
    assert next_epoch["scene_id"] != quartet[0]["scene_id"]
    assert next_epoch["seed"] != quartet[0]["seed"]
    assert next_epoch["epoch"] == 1

    val_cfg = SimpleNamespace(**vars(cfg))
    val_cfg.simulation = dict(cfg.simulation)
    val_cfg.len_each_epoch = 5
    validation = DatasetOnlineGenerate(val_cfg, pipeline=[], dataset_role="validation")
    val_quartet = [validation.v4_sample_descriptor(index, epoch=9) for index in range(4)]
    assert {item["split"] for item in val_quartet} == {"val"}
    assert len({item["scene_id"] for item in val_quartet}) == 1
    assert len({item["requested_snr_db"] for item in val_quartet}) == 1
    assert all(item["epoch"] == 0 for item in val_quartet)
    assert val_quartet[0]["scene_id"] != quartet[0]["scene_id"]


def test_v4_retries_invalid_base_scene_with_same_bounded_stream(monkeypatch):
    original = spec_augment._generate_base_spec_v2
    attempts = 0

    def fail_once_then_generate(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # Model an infeasible scene after its scene RNG has advanced.
            kwargs["rng"].random()
            raise spec_augment.InvalidSceneError("forced first-attempt excursion failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(spec_augment, "_generate_base_spec_v2", fail_once_then_generate)
    _, _, metadata = generate_spec_v4_mainline(
        snr=-20, variant="A", seed=31415, split="test", max_scene_attempts=2
    )

    assert attempts == 2
    assert metadata["scene_attempts"] == 2
