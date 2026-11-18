"""Prefetch the next accepted epoch and verify the matched training order."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from pytorch_lightning import Callback

from scripts.motion_calibrated_train import ArchiveCheckpoints, sha, write

ROOT = Path(__file__).resolve().parents[1]


def begin_epoch_producer(root, epoch, workers, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", KMP_AFFINITY="disabled", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-m", "scripts.motion_continuity_online", "produce",
               str(root), str(epoch), "--workers", str(workers)]
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    return process


def stop_owned_producer(process):
    if process is not None and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        process.wait(timeout=30)


class OnlineMatchedSchedule(Callback):
    def __init__(self, run_dir, durable, reference_order=None):
        self.run = Path(run_dir)
        self.durable = Path(durable)
        self.reference_order = Path(reference_order) if reference_order else None
        self.process = None
        self.pending_epoch = None
        self.logs = self.run/"prefetch"
        self.logs.mkdir(exist_ok=False)
        self.order = self.durable/"data_order"
        self.order.mkdir(exist_ok=False)

    def on_train_epoch_start(self, trainer, pl_module):
        dataset = trainer.datamodule.dataset
        epoch = int(trainer.current_epoch)
        assert trainer.world_size == 1
        start = time.monotonic()
        if self.pending_epoch is not None:
            assert epoch == self.pending_epoch
            if self.process.wait():
                raise RuntimeError(f"prefetch failed for epoch {epoch}, see {self.logs}")
            self.process, self.pending_epoch = None, None
        ready = dataset.ensure_epoch(epoch)
        status = json.loads((ready/"data_status.json").read_text())
        assert status["state"] == "data_accepted" and status["windows"] == 5400
        info = dict(epoch=epoch, waiting_s=time.monotonic()-start,
                    realized_manifest_sha256=status["realized_manifest_sha256"])
        next_epoch = epoch+1
        if next_epoch < trainer.max_epochs and not dataset.epoch_path(next_epoch).exists():
            log = self.logs/f"epoch{next_epoch:02d}.log"
            self.process = begin_epoch_producer(dataset.root, next_epoch, dataset.producer_workers, log)
            self.pending_epoch = next_epoch
            info.update(next_epoch=next_epoch, producer_pid=self.process.pid, log=str(log))
        write(self.logs/f"ready{epoch:02d}.json", info)

    def on_train_epoch_end(self, trainer, pl_module):
        name = f"epoch{trainer.current_epoch:02d}.json"
        path = self.run/"data_order"/name
        order = json.loads(path.read_text())
        assert order["epoch"] == trainer.current_epoch and order["samples"] == 5400
        if self.reference_order is not None and order != json.loads((self.reference_order/name).read_text()):
            raise ValueError(f"matched sample order mismatch at epoch {trainer.current_epoch}")
        write(self.order/name, order)

    def on_exception(self, trainer, pl_module, exception):
        stop_owned_producer(self.process)


class OnlineVerifiedArchive(ArchiveCheckpoints):
    """Publish the first completed epoch, then the existing three-epoch schedule."""
    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch == 1:
            self.archive(trainer)
        else:
            super().on_train_epoch_start(trainer, pl_module)

    def archive(self, trainer):
        super().archive(trainer)
        candidates = sorted(self.destination.glob("epoch*.ckpt"))
        path = candidates[-1]
        index = int(path.stem.removeprefix("epoch"))
        write(self.destination.parent/"archive_status.json",
              dict(epoch_index=index, step=(index+1)*int(trainer.num_training_batches),
                   checkpoint=str(path), sha256=sha(path), state="verified"))
