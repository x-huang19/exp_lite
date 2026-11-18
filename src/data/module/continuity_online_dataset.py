"""The worker receives its epoch explicitly and reads a single accepted mother cache."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch.utils.data import Sampler

from src.data.module.continuity_master_dataset import ContinuityMasterDataset


class ContinuityOnlineDataset:
    sample_num = 5400
    h0_sample_count = 1080

    def __init__(self, root, frozen_root, producer_workers):
        self.root = Path(root).resolve()
        self.plan = json.loads((self.root/"plan.json").read_text())
        self.plan_hash = hashlib.sha256((self.root/"plan.json").read_bytes()).hexdigest()
        if self.plan["version"] != "v4_online_master_v1":
            raise ValueError("unknown continuity online plan")
        for name, expected in self.plan["frozen_hash"].items():
            value = (Path(frozen_root)/name).read_bytes()
            if hashlib.sha256(value).hexdigest() != expected:
                raise ValueError(f"frozen validation/test identity changed: {name}")
        self.producer_workers = int(producer_workers)
        self.current_epoch = 0
        self.cached_epoch = None
        self.cached_windows = None

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def __len__(self):
        return self.sample_num

    def epoch_path(self, epoch):
        if not 0 <= epoch < self.plan["epochs"]:
            raise ValueError(f"epoch {epoch} is outside the frozen online schedule")
        return self.root/f"epoch{epoch:02d}"

    def ensure_epoch(self, epoch):
        path = self.epoch_path(epoch)
        if not path.exists():
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            subprocess.run(
                [sys.executable, "-m", "scripts.motion_continuity_online", "produce",
                 str(self.root), str(epoch), "--workers", str(self.producer_workers)],
                cwd=Path(__file__).resolve().parents[3], env=env, check=True)
        request = json.loads((path/"requests.json").read_text())
        if request["plan_sha256"] != self.plan_hash or request["epoch"] != epoch:
            raise ValueError(f"epoch {epoch} cached from a different online data plan")
        return path

    def __getitem__(self, key):
        epoch, index = key
        if self.cached_epoch != epoch:
            path = self.epoch_path(epoch)
            request = json.loads((path/"requests.json").read_text())
            if request["plan_sha256"] != self.plan_hash or request["epoch"] != epoch:
                raise ValueError(f"worker received stale epoch {epoch} data")
            cache = ContinuityMasterDataset(path, "train", include_train_h0=True)
            if len(cache) != self.sample_num or cache.h0_sample_count != self.h0_sample_count:
                raise ValueError(f"epoch {epoch} training quota changed")
            cache.set_epoch(epoch)
            self.cached_windows, self.cached_epoch = cache, epoch
        return self.cached_windows[index]


class ContinuityEpochSampler(Sampler):
    def __init__(self, dataset):
        self.dataset = dataset
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        epoch = self.epoch
        self.dataset.ensure_epoch(epoch)
        rng = torch.Generator().manual_seed(self.dataset.plan["order_seed"] + epoch)
        return ((epoch, index) for index in torch.randperm(len(self.dataset), generator=rng).tolist())

    def __len__(self):
        return len(self.dataset)
