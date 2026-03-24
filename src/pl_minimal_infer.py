import argparse
import os
import sys
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

# Allow running as a script without package context
sys.path.append(os.path.dirname(__file__))
from pl_minimal_train import MLPBinary, NpyListDataset  # noqa: E402


def _write_line(fp, path: str, label: float, pred: float) -> None:
    fp.write(f"{path} {label:.6f} {pred:.6f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inference for npy list binary classification"
    )
    parser.add_argument("--ckpt", required=True, help="Path to .ckpt")
    parser.add_argument("--test-list", required=True, help="Path to test list file")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output", type=str, default="", help="Output file, default stdout")
    args = parser.parse_args()

    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"ckpt not found: {args.ckpt}")
    if not os.path.isfile(args.test_list):
        raise FileNotFoundError(f"test list not found: {args.test_list}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MLPBinary.load_from_checkpoint(args.ckpt)
    model.eval()
    model.to(device)

    ds = NpyListDataset(args.test_list, return_path=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    out_fp: Optional[object]
    if args.output:
        out_fp = open(args.output, "w", encoding="utf-8")
    else:
        out_fp = None

    try:
        with torch.no_grad():
            for batch in loader:
                x, y, paths = batch
                x = x.to(device)
                y_hat = model(x)
                preds = y_hat.squeeze(-1).detach().cpu().numpy()
                labels = y.squeeze(-1).detach().cpu().numpy()

                preds = np.atleast_1d(preds)
                labels = np.atleast_1d(labels)
                if out_fp is None:
                    for p, l, r in zip(paths, labels, preds):
                        print(f"{p} {float(l):.6f} {float(r):.6f}")
                else:
                    for p, l, r in zip(paths, labels, preds):
                        _write_line(out_fp, p, float(l), float(r))
    finally:
        if out_fp is not None:
            out_fp.close()


if __name__ == "__main__":
    main()
