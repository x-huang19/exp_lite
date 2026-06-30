from __future__ import annotations

import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn as nn

from src.model.FLDNet import FLDNetModel, FLDNetModelConfig


MODEL_SPECS = {
    "FLDNet": ("FLDNet", "fldnet_checkpoint", "bilinear"),
    "DualFLDNet": ("DualBranchFLDNet", "dualfldnet_checkpoint", None),
    "TransFuse": ("TransFuse", "transfuse_checkpoint", "bilinear"),
}


def build_dl_model(
    model_type: str,
    checkpoint: Path | None,
    segment_length: int,
    freq_num: int,
    upsampletype: str,
    device: torch.device,
) -> FLDNetModel:
    cfg = FLDNetModelConfig(
        model_type=model_type,
        frame_num_max=segment_length,
        freq_num=freq_num,
        use_ls_loss=False,
        is_random_length_train=False,
        is_add_vit=False,
    )
    if model_type == "DualBranchFLDNet":
        cfg = replace(cfg, swin_img_size=(segment_length, freq_num), upsampletype=upsampletype)
    model = FLDNetModel.build(cfg, str(checkpoint) if checkpoint is not None else None)
    return model.to(device).eval()


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


def synchronize_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def profile_flops_with_torch_profiler(
    model: nn.Module,
    model_input: torch.Tensor,
    device: torch.device,
) -> int | None:
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    try:
        with torch.no_grad():
            with torch.profiler.profile(activities=activities, with_flops=True) as prof:
                model(model_input)
        flops = sum(int(getattr(event, "flops", 0) or 0) for event in prof.key_averages())
    except Exception as exc:
        print(f"torch profiler FLOPs failed: {exc}")
        return None
    return flops if flops > 0 else None


def profile_flops_with_hooks(model: nn.Module, model_input: torch.Tensor) -> int:
    flops = 0
    hooks = []

    def conv_hook(module: nn.Module, inputs, output) -> None:
        nonlocal flops
        x = inputs[0]
        y = output
        if not isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            return
        batch_size = int(y.shape[0])
        out_elements = int(y[0].numel()) * batch_size
        kernel_ops = int(torch.tensor(module.kernel_size).prod().item()) * (module.in_channels // module.groups)
        flops += out_elements * kernel_ops * 2
        if module.bias is not None:
            flops += out_elements

    def linear_hook(module: nn.Module, inputs, output) -> None:
        nonlocal flops
        y = output
        flops += int(y.numel()) * int(module.in_features) * 2
        if module.bias is not None:
            flops += int(y.numel())

    def norm_hook(module: nn.Module, inputs, output) -> None:
        nonlocal flops
        flops += int(output.numel()) * 2

    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm, nn.GroupNorm)):
            hooks.append(module.register_forward_hook(norm_hook))

    try:
        with torch.no_grad():
            model(model_input)
    finally:
        for hook in hooks:
            hook.remove()
    return flops


def measure_runtime_ms(
    model: FLDNetModel,
    spec: torch.Tensor,
    label: torch.Tensor,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> Dict[str, float]:
    times: List[float] = []

    with torch.no_grad():
        for _ in range(warmup):
            model.forward_inference(spec.clone(), label.clone())
        synchronize_if_needed(device)

        for _ in range(repeats):
            synchronize_if_needed(device)
            start = time.perf_counter()
            model.forward_inference(spec.clone(), label.clone())
            synchronize_if_needed(device)
            times.append((time.perf_counter() - start) * 1000.0)

    values = torch.tensor(times, dtype=torch.float64)
    return {
        "mean_ms": float(values.mean().item()),
        "std_ms": float(values.std(unbiased=False).item()) if len(times) > 1 else 0.0,
        "min_ms": float(values.min().item()),
        "max_ms": float(values.max().item()),
    }


def save_csv(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "params",
        "params_m",
        "flops",
        "gflops",
        "flops_source",
        "runtime_mean_ms",
        "runtime_std_ms",
        "runtime_min_ms",
        "runtime_max_ms",
        "batch_size",
        "segment_length",
        "freq_num",
        "device",
        "checkpoint",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_plot(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        print(f"Skip plot because matplotlib is unavailable: {exc}")
        return

    names = [str(row["method"]) for row in rows]
    gflops = [float(row["gflops"]) for row in rows]
    runtimes = [float(row["runtime_mean_ms"]) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=140)
    colors = ["#3b82f6", "#f97316", "#16a34a"]

    axes[0].bar(names, gflops, color=colors[: len(names)])
    axes[0].set_ylabel("GFLOPs")
    axes[0].set_title("Computational Cost")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(names, runtimes, color=colors[: len(names)])
    axes[1].set_ylabel("Mean Runtime (ms)")
    axes[1].set_title("Inference Runtime")
    axes[1].grid(axis="y", alpha=0.25)

    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare FLOPs and inference runtime of FLDNet variants.")
    parser.add_argument("--output-dir", type=Path, default=Path("png/dl_method_benchmark"))
    parser.add_argument("--methods", nargs="+", choices=MODEL_SPECS.keys(), default=list(MODEL_SPECS.keys()))
    parser.add_argument("--segment-length", type=int, default=256)
    parser.add_argument("--freq-num", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--cuda-idx", type=int, default=0, help="Use -1 for CPU.")
    parser.add_argument("--dual-upsampletype", choices=("bilinear", "carafe"), default="carafe")
    parser.add_argument("--skip-checkpoints", action="store_true", help="Benchmark randomly initialized architectures.")
    parser.add_argument("--fldnet-checkpoint", type=Path)
    parser.add_argument("--dualfldnet-checkpoint", type=Path)
    parser.add_argument("--transfuse-checkpoint", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(
        f"cuda:{args.cuda_idx}" if args.cuda_idx >= 0 and torch.cuda.is_available() else "cpu"
    )

    spec = torch.randn(args.batch_size, args.segment_length, args.freq_num, device=device)
    label = torch.zeros(args.batch_size, args.segment_length, args.freq_num, device=device)
    encoder_input = torch.randn(args.batch_size, 1, args.segment_length, args.freq_num, device=device)

    rows: List[Dict[str, object]] = []
    for method in args.methods:
        model_type, checkpoint_attr, default_upsampletype = MODEL_SPECS[method]
        checkpoint = None if args.skip_checkpoints else getattr(args, checkpoint_attr)
        if checkpoint is None and not args.skip_checkpoints:
            raise ValueError(f"{method} requires --{checkpoint_attr.replace('_', '-')}, or pass --skip-checkpoints.")

        upsampletype = args.dual_upsampletype if method == "DualFLDNet" else str(default_upsampletype)
        model = build_dl_model(
            model_type=model_type,
            checkpoint=checkpoint,
            segment_length=args.segment_length,
            freq_num=args.freq_num,
            upsampletype=upsampletype,
            device=device,
        )

        flops = profile_flops_with_torch_profiler(model.encoder, encoder_input, device)
        flops_source = "torch_profiler"
        if flops is None:
            flops = profile_flops_with_hooks(model.encoder, encoder_input)
            flops_source = "hooks_conv_linear_norm"

        runtime = measure_runtime_ms(
            model=model,
            spec=spec,
            label=label,
            device=device,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        params = count_parameters(model.encoder)
        row = {
            "method": method,
            "params": params,
            "params_m": f"{params / 1e6:.6f}",
            "flops": flops,
            "gflops": f"{flops / 1e9:.6f}",
            "flops_source": flops_source,
            "runtime_mean_ms": f"{runtime['mean_ms']:.6f}",
            "runtime_std_ms": f"{runtime['std_ms']:.6f}",
            "runtime_min_ms": f"{runtime['min_ms']:.6f}",
            "runtime_max_ms": f"{runtime['max_ms']:.6f}",
            "batch_size": args.batch_size,
            "segment_length": args.segment_length,
            "freq_num": args.freq_num,
            "device": str(device),
            "checkpoint": "" if checkpoint is None else str(checkpoint),
        }
        rows.append(row)
        print(
            f"{method}: params={params / 1e6:.3f}M, "
            f"FLOPs={flops / 1e9:.3f}G ({flops_source}), "
            f"runtime={runtime['mean_ms']:.3f}+/-{runtime['std_ms']:.3f} ms"
        )

    save_csv(rows, args.output_dir / "dl_method_benchmark.csv")
    save_plot(rows, args.output_dir / "dl_method_benchmark.png")
    print(f"Saved CSV: {args.output_dir / 'dl_method_benchmark.csv'}")
    print(f"Saved plot: {args.output_dir / 'dl_method_benchmark.png'}")


if __name__ == "__main__":
    main()
