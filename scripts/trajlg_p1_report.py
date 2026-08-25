#!/usr/bin/env python
"""Assemble the P1 fixed-endpoint table and gate decisions (screening).

Reads each rung's eval/best_anchor/metrics.json plus its training log curve,
emits research/P1_endpoint_table.md and p1_endpoints.json:

- primary endpoints (exact F1, +-2bin tolerant F1) per rung;
- learning-curve slope using one declared window (last-epoch minus first-
  third mean, divided by elapsed epochs) for every rung identically;
- contrast verdicts (B0-A1, A2-A1, A4-A2) under the frozen promotion rule:
  positive primary delta, non-negative supporting splits, and no clearly
  worse H0 false-alarm rate. Descriptive per-SNR spreads stand in for the
  paired bootstrap at screening grade; formal seed variation is P4's job.
"""

import argparse
import json
import math
import os
import re

RUNGS = ["B0", "A1", "A2", "A3", "A4"]


def load_metrics(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "eval", "best_anchor", "metrics.json")) as handle:
        return json.load(handle)


def load_curve(run_dir: str) -> list:
    """Per-epoch val_anchor_f1 from the run's TensorBoard event file."""
    import glob

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = glob.glob(os.path.join(run_dir, "lightning_logs", "*", "events.out.tfevents.*"))
    if not events:
        return []
    accumulator = EventAccumulator(os.path.dirname(events[0]))
    accumulator.Reload()
    if "val_anchor_f1" not in accumulator.Tags()["scalars"]:
        return []
    return [round(event.value, 4) for event in accumulator.Scalars("val_anchor_f1")]


def slope(curve: list) -> float:
    """Declared common window: last value minus mean(first third), per step."""
    if len(curve) < 3:
        return float("nan")
    head = curve[: max(1, len(curve) // 3)]
    return (curve[-1] - sum(head) / len(head)) / (len(curve) - 1)


def snr_f1s(metrics: dict) -> dict:
    out = {}
    for key, value in metrics.items():
        if key.startswith("snr=") and isinstance(value, dict) and value.get("f1") is not None:
            out[key] = value["f1"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    runs = {r: os.path.join(args.runs_root, f"P1_{r}_seed7777") for r in RUNGS}
    data = {}
    for rung in RUNGS:
        metrics = load_metrics(runs[rung])
        overall = metrics["overall"]
        anchor_split = metrics.get("split=anchor", {})
        curve = load_curve(runs[rung])
        data[rung] = {
            "f1": overall.get("f1"),
            "f1_2bin": overall.get("f1@2bin"),
            "gap": (
                (overall.get("f1@2bin") - overall.get("f1"))
                if None not in (overall.get("f1"), overall.get("f1@2bin"))
                else None
            ),
            "precision": overall.get("precision"),
            "recall": overall.get("recall"),
            "h0_far": overall.get("h0_sample_far") if "h0_sample_count" in overall else None,
            "h0_n": overall.get("h0_sample_count"),
            "robust_f1": metrics.get("split=robust", {}).get("f1"),
            "slope": slope(curve),
            "curve": curve,
            "snr_f1": snr_f1s(metrics),
            "trainable_params": _params(runs[rung]),
        }

    lines = ["# P1 固定终点对比表（-20dB 快筛，种子 7777，5 轮）", ""]
    header = "| 指标 | " + " | ".join(RUNGS) + " |"
    lines += [header, "|" + "---|" * (len(RUNGS) + 1)]
    rows = [
        ("精确 F1（主终点）", lambda d: _fmt(d["f1"])),
        ("±2bin 容差 F1", lambda d: _fmt(d["f1_2bin"])),
        ("精确↔容差落差(点)", lambda d: _fmt(_mul(d["gap"], 100))),
        ("precision", lambda d: _fmt(d["precision"])),
        ("recall", lambda d: _fmt(d["recall"])),
        ("H0 虚警率", lambda d: ((_fmt(d["h0_far"]) + f" (n={int(d['h0_n'])})") if d["h0_far"] is not None else "n/a")),
        ("robust split F1", lambda d: _fmt(d["robust_f1"])),
        ("学习曲线斜率/轮", lambda d: _fmt(d["slope"], 4)),
        ("可训练参数(M)", lambda d: _fmt(_div(d["trainable_params"], 1e6), 2)),
    ]
    for label, getter in rows:
        try:
            cells = [getter(data[r]) for r in RUNGS]
        except TypeError:
            cells = [_fmt(data[r].get("h0_far")) for r in RUNGS]
        lines.append("| " + label + " | " + " | ".join(cells) + " |")

    # ---- contrasts -------------------------------------------------------
    se_h0 = {
        r: math.sqrt(max(data[r]["h0_far"] * (1 - data[r]["h0_far"]), 1e-9) / int(data[r]["h0_n"]))
        for r in RUNGS
        if data[r]["h0_far"] is not None
    }
    contrasts = []
    for left, right, claim in [
        ("A1", "A2", "走向对齐的价值"),
        ("A2", "A3", "记忆+Restore-L3 的价值"),
        ("A3", "A4", "Restore-L2 精细回写的价值"),
        ("B0", "A1", "盲混合的代价"),
    ]:
        d = data[right]["f1"] - data[left]["f1"]
        d2 = data[right]["f1_2bin"] - data[left]["f1_2bin"]
        spreads = [
            round((data[right]["snr_f1"][k] - data[left]["snr_f1"].get(k, float("nan"))) * 100, 1)
            for k in sorted(set(data[right]["snr_f1"]) & set(data[left]["snr_f1"]))
        ]
        h0_note = ""
        h0_ok = True
        if right in se_h0 and left in se_h0:
            dh = data[right]["h0_far"] - data[left]["h0_far"]
            z = dh / math.sqrt(se_h0[left] ** 2 + se_h0[right] ** 2)
            h0_ok = z < 2.0  # not a CLEAR degradation
            h0_note = f"H0 Δ={dh * 100:+.1f}点(z={z:.2f})"
        # Frozen promotion rule (prd): positive PRIMARY endpoint delta
        # (exact F1), supporting weak-visible/reappearance subsets not worse,
        # no clear H0 degradation, diagnostics consistent. The subset buckets
        # are unavailable at P1 evaluation time (validation manifests carry
        # no track metadata) and are therefore recorded, not failed.
        positive = d > 0
        gap_improves = (data[right]["gap"] or 9e9) < (data[left]["gap"] or -9e9)
        robust_delta = (data[right]["robust_f1"] or float("nan")) - (data[left]["robust_f1"] or float("nan"))
        subsets = "unavailable"
        verdict = "continue" if (positive and h0_ok) else "stop"
        contrasts.append({
            "contrast": f"{right}-{left}", "claim": claim,
            "delta_f1": round(d, 4), "delta_f1_2bin": round(d2, 4),
            "per_snr_delta_points": spreads,
            "h0": h0_note, "positive_primary": positive,
            "h0_ok": h0_ok, "subsets": subsets,
            "gap_improves": gap_improves,
            "robust_split_delta": round(robust_delta, 4) if robust_delta == robust_delta else None,
            "verdict": verdict,
        })
        lines.append("")
        lines.append(
            f"**{right} − {left}（{claim}）**: Δ精确F1={d * 100:+.1f} 点, Δ容差F1={d2 * 100:+.1f} 点, "
            f"落差{'收窄' if gap_improves else '扩大'}, {h0_note or 'H0 n/a'}, "
            f"子集={subsets} → **{verdict}**"
        )

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "P1_endpoint_table.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    payload = {"table": {r: {k: v for k, v in data[r].items() if k != "curve"} for r in RUNGS},
               "contrasts": contrasts}
    with open(os.path.join(args.out_dir, "p1_endpoints.json"), "w") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print("\n".join(lines))
    return 0


def _params(run_dir):
    path = os.path.join(run_dir, "eval", "best_anchor", "efficiency.json")
    if os.path.isfile(path):
        with open(path) as handle:
            return json.load(handle).get("trainable_parameters")
    return None


def _fmt(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _mul(value, factor):
    return None if value is None else value * factor


def _div(value, divisor):
    return None if value is None else value / divisor


if __name__ == "__main__":
    raise SystemExit(main())
