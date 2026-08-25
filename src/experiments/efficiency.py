"""Efficiency artifacts: parameter counts and forward latency per rung.

Every rung row in the final benchmark table must carry comparable cost
numbers measured by this one implementation (parent plan §12), never by
ad-hoc scripts.
"""

import time
from typing import Any, Dict, Optional

import torch

from src.experiments.run_artifacts import write_json_atomic


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": int(total), "trainable_parameters": int(trainable)}


def measure_forward_latency(
    model: torch.nn.Module,
    input_size: tuple = (1, 1, 64, 64),
    warmup: int = 2,
    repeats: int = 8,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Mean/std forward wall time in milliseconds on a fixed input shape."""
    model = model.to(device).eval()
    dummy = torch.randn(*input_size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            _forward_seg(model, dummy)
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            _forward_seg(model, dummy)
            timings.append((time.perf_counter() - start) * 1000.0)
    return {
        "input_size": list(input_size),
        "device": device,
        "repeats": repeats,
        "forward_ms_mean": sum(timings) / len(timings),
        "forward_ms_std": (sum((t - sum(timings) / len(timings)) ** 2 for t in timings) / len(timings)) ** 0.5,
    }


def _forward_seg(model: torch.nn.Module, x: torch.Tensor) -> Any:
    outputs = model(x)
    return outputs["seg"] if isinstance(outputs, dict) else outputs


def collect_efficiency(
    model: torch.nn.Module,
    variant_manifest: Optional[Dict[str, Any]] = None,
    checkpoint_path: Optional[str] = None,
    input_size: tuple = (1, 1, 64, 64),
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        **count_parameters(model),
        **measure_forward_latency(model, input_size=input_size),
    }
    if variant_manifest is not None:
        payload["variant"] = variant_manifest.get("variant")
        payload["modules"] = variant_manifest.get("modules")
    if checkpoint_path is not None:
        payload["checkpoint_path"] = checkpoint_path
    return payload


def write_efficiency(path: str, payload: Dict[str, Any]) -> None:
    write_json_atomic(path, payload)
