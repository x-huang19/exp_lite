import argparse
import os
from typing import List, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint


class NpyListDataset(Dataset):
    def __init__(self, list_path: str, return_path: bool = False) -> None:
        if not os.path.isfile(list_path):
            raise FileNotFoundError(f"List file not found: {list_path}")
        self.return_path = return_path
        self.samples = []
        with open(list_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.replace(",", " ").split()
                if len(parts) < 2:
                    raise ValueError(f"Bad line (need path and label): {line}")
                path = parts[0]
                label = float(parts[1])
                self.samples.append((path, label))
        if not self.samples:
            raise ValueError(f"No valid samples in list: {list_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        if not os.path.isfile(path):
            raise FileNotFoundError(f"npy not found: {path}")
        arr = np.load(path)
        x = torch.from_numpy(arr).float()
        y = torch.tensor([label], dtype=torch.float32)
        if self.return_path:
            return x, y, path
        return x, y


class ListDataModule(pl.LightningDataModule):
    def __init__(
        self,
        train_list: str,
        val_list: Optional[str],
        batch_size: int,
        num_workers: int,
    ) -> None:
        super().__init__()
        self.train_list = train_list
        self.val_list = val_list
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_ds: Optional[NpyListDataset] = None
        self.val_ds: Optional[NpyListDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in (None, "fit"):
            self.train_ds = NpyListDataset(self.train_list)
            if self.val_list:
                self.val_ds = NpyListDataset(self.val_list)

    def train_dataloader(self) -> DataLoader:
        if self.train_ds is None:
            raise RuntimeError("train_ds is not initialized")
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self) -> Optional[DataLoader]:
        if self.val_ds is None:
            return None
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )


class MLPBinary(pl.LightningModule):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        dropout: float,
        lr: float,
        weight_decay: float,
        pooling: str,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        dims = [input_dim] + hidden_dims + [1]
        layers: List[nn.Module] = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)
        self.loss_fn = nn.BCELoss()

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        # Expect last two dims as (H, W). Pool H -> 1 to get (.., 1, W).
        if x.ndim >= 2:
            if self.hparams.pooling == "mean":
                x = x.mean(dim=-2, keepdim=True)
            elif self.hparams.pooling == "max":
                x = x.max(dim=-2, keepdim=True).values
            else:
                raise ValueError(f"Unknown pooling: {self.hparams.pooling}")
            x = x.squeeze(-2)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._pool(x)
        x = x.view(x.size(0), -1)
        if x.size(1) != self.hparams.input_dim:
            raise ValueError(
                f"Pooled feature dim {x.size(1)} != input_dim {self.hparams.input_dim}"
            )
        logits = self.net(x)
        probs = torch.sigmoid(logits)
        return probs

    def training_step(self, batch, batch_idx: int):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        acc = ((y_hat >= 0.5) == (y >= 0.5)).float().mean()
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx: int):
        x, y = batch
        y_hat = self(x)
        loss = self.loss_fn(y_hat, y)
        acc = ((y_hat >= 0.5) == (y >= 0.5)).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


def _parse_hidden_dims(s: str) -> List[int]:
    s = s.strip()
    if not s:
        return []
    return [int(x) for x in s.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimal PyTorch Lightning trainer for npy list binary classification"
    )
    parser.add_argument("--train-list", required=True, help="Path to train list file")
    parser.add_argument("--val-list", default="", help="Optional val list file")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--input-dim", type=int, default=256)
    parser.add_argument("--hidden-dims", type=str, default="256,128")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "max"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every-n-steps", type=int, default=50)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--ckpt-name",
        type=str,
        default="epoch={epoch}-val_acc={val_acc:.4f}",
        help="ModelCheckpoint filename template",
    )
    args = parser.parse_args()

    pl.seed_everything(args.seed, workers=True)

    hidden_dims = _parse_hidden_dims(args.hidden_dims)
    model = MLPBinary(
        input_dim=args.input_dim,
        hidden_dims=hidden_dims,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        pooling=args.pooling,
    )

    data = ListDataModule(
        train_list=args.train_list,
        val_list=args.val_list or None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    ckpt = ModelCheckpoint(
        dirpath=args.ckpt_dir,
        filename=args.ckpt_name,
        save_top_k=-1,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
    )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices="auto",
        log_every_n_steps=args.log_every_n_steps,
        deterministic=args.deterministic,
        callbacks=[ckpt],
    )
    trainer.fit(model, datamodule=data)


if __name__ == "__main__":
    main()
