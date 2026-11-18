"""View accepted v4 master scenes through the standard line-detection batch."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.data.training_batch import SpecLineDataSample


class ContinuityMasterDataset:
    def __init__(self, root, split, pressure=False, include_train_h0=False):
        self.root = Path(root)
        status = json.loads((self.root / "data_status.json").read_text())
        manifest = (self.root / "qualification.jsonl").read_bytes()
        if status["state"] != "data_accepted" or hashlib.sha256(manifest).hexdigest() != status["realized_manifest_sha256"]:
            raise ValueError("continuity training requires the accepted master manifest")
        requests = (self.root / "requests.json").read_bytes()
        if hashlib.sha256(requests).hexdigest() != status["requests_sha256"]:
            raise ValueError("continuity request hash changed")
        windows = json.loads(requests)["windows"]
        self.starts = windows["starts"]
        self.window = windows["length"]
        if self.starts != [0, 128] or self.window != 256:
            raise ValueError("unexpected frozen window geometry")
        self.current_epoch = 0
        self.split = split
        self.rows = []
        requested = ("isolated", "near", "far")
        if split != "train" or include_train_h0:
            requested += ("H0",)
        if pressure:
            requested += ("edge", "crossing", "abrupt")
        for line in manifest.splitlines():
            row = json.loads(line)
            if row["split"] != split:
                continue
            for condition in requested:
                if condition in row["master_files"]:
                    self.rows.extend((row, condition, start) for start in self.starts)
        if not self.rows:
            raise ValueError(f"no accepted continuity rows for {split}")
        self.h0_sample_count = sum(condition == "H0" for _, condition, _ in self.rows)

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    @property
    def sample_num(self):
        return len(self.rows)

    def __len__(self):
        return self.sample_num

    def __getitem__(self, index):
        row, condition, start = self.rows[index]
        cut = slice(start, start + self.window)
        path = self.root / row["master_files"][condition]["path"]
        with np.load(path, allow_pickle=False) as data:
            spec = data["spectrum"][cut].copy()
            label = data["label"][cut].astype(np.float32)
            valid = data["valid"][cut].astype(np.float32)
            track_freq = data["frequencies"][:, cut].copy()
            track_amp = data["amplitudes"][:, cut].copy()
            roles = data["roles"].tolist()
            target = int(data["target_id"])
            begin, end = data["event"]
        times = np.arange(start, start + self.window)
        owned = (times < 192) if start == 0 else (times >= 192)
        weak = (times >= begin) & (times < end)
        zeros = np.zeros(self.window, dtype=bool)
        tracks = [
            dict(component_id=i, role=role, f_emit_hz=frequency, amplitude=amplitude,
                 weak=weak.copy() if i == target else zeros.copy(), active=~zeros,
                 true_off=zeros.copy(), unknown=zeros.copy(), boundary=zeros.copy(),
                 neighbor_group_id=target if role in ("target", "background_neighbor") else -1)
            for i, (role, frequency, amplitude) in enumerate(zip(roles, track_freq, track_amp))
        ]
        weak_mask = np.zeros_like(label, dtype=bool)
        if target >= 0:
            weak_mask[np.flatnonzero(weak), track_freq[target, weak].astype(int)] = True
        if self.split != "train":
            valid[~owned] = 0
        sample_id = f"{row['scene_id']}:{condition}:{start}"
        metadata = dict(
            sample_id=sample_id, scene_id=row["scene_id"], pair_id=f"{row['scene_id']}:{start}",
            master_scene_id=row["scene_id"], split=self.split, condition=condition,
            variant={"isolated": "B", "H0": "H0"}.get(condition, "C"),
            start=start, owned=owned, cell=row["cell"], snr_band=row["snr_band"], gap_band=row["band"],
            requested_snr_db=row["snr"], scene_seed=row["selected_scene_seed"],
            noise_seed=row["selected_noise_seed"], epoch=self.current_epoch, is_noise_only=condition == "H0",
            target_component_id=target if target >= 0 else None, line_tracks=tracks,
            fade_start_frame=int(begin)-start, fade_end_frame=int(end)-start,
            target_neighbor_delta_db=row["delta"], frequency_resolution_hz=1.,
            frequency_bin_rule="floor_hz", weak_mask=weak_mask, mask_obs=label, mask_latent=label,
            valid_mask=valid,
        )
        if "background_type" in row:
            metadata["background_type"] = row["background_type"]
        return SpecLineDataSample(
            key=sample_id, network_input=torch.from_numpy(spec)[None],
            ground_truth=torch.from_numpy(label)[None], mask_latent=torch.from_numpy(label.copy())[None],
            valid_mask=torch.from_numpy(valid)[None], is_noise_only=condition == "H0", metadata=metadata,
        )
