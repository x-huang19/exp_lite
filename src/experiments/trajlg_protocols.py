"""Protocol definitions and the training-stage state machine.

The structure-validation program compares model versions (rungs) under
frozen protocols so that any score difference comes from the added module,
never from data, seeds, or schedule drift. This module is pure Python and
heavily tested; it owns:

- the rung registry (which model class + variant each name builds),
- the protocol definitions (stages, epochs, seeds),
- the seed contract (data seed NEVER doubles as a model seed),
- the epoch->stage state machine used by both the curriculum callback path
  and the runner's audit phase.
"""

from typing import Any, Dict, List, Tuple

# ---------------------------------------------------------------------------
# Seed contract
# ---------------------------------------------------------------------------

#: Identifies the frozen semantic-v3 population. Never used for weights.
DATA_SEED = 20260724

PROTOCOLS: Dict[str, Dict[str, Any]] = {
    # P1/P2: fixed -20 dB screen, five epochs. P2 is kept as an alias-level
    # sibling of P1 per the parent design ("optional bounded extension is a
    # separate recorded state").
    "P1": {
        "stages": [{"kind": "fixed", "snrs": [-20], "epochs": 5}],
        "model_seeds": [7777],
    },
    "P2": {
        "stages": [{"kind": "fixed", "snrs": [-20], "epochs": 5}],
        "model_seeds": [7777],
    },
    # P4 formal: five descending fixed-SNR stages then mixed sampling.
    "P4": {
        "stages": [
            {"kind": "fixed", "snrs": [-20], "epochs": 3},
            {"kind": "fixed", "snrs": [-22], "epochs": 3},
            {"kind": "fixed", "snrs": [-24], "epochs": 3},
            {"kind": "fixed", "snrs": [-26], "epochs": 3},
            {"kind": "fixed", "snrs": [-28], "epochs": 3},
            {"kind": "mixed", "snrs": [-28, -19], "epochs": 12},
        ],
        "model_seeds": [6, 42, 7777],
    },
    # P5_H0 single-factor protocol correction (h0_ratio 0.10 -> 0.20).
    "P5_H0": {
        "stages": [
            {"kind": "fixed", "snrs": [-20], "epochs": 3},
            {"kind": "fixed", "snrs": [-22], "epochs": 3},
            {"kind": "fixed", "snrs": [-24], "epochs": 3},
            {"kind": "fixed", "snrs": [-26], "epochs": 3},
            {"kind": "fixed", "snrs": [-28], "epochs": 3},
            {"kind": "mixed", "snrs": [-28, -19], "epochs": 12},
        ],
        "model_seeds": [6, 42, 7777],
        "overrides": [
            "data.dataset.h0_ratio=0.20",
            "data.dataset.target_h0_ratio=0.20",
        ],
    },
}


# New physical semantics are a separate protocol; historical P5 is immutable.
PROTOCOLS["V4_MAINLINE"] = {
    "stages": [dict(stage) for stage in PROTOCOLS["P5_H0"]["stages"]],
    "model_seeds": [42, 6, 7777],
    "overrides": [],
}

RUNG_REGISTRY: Dict[str, Dict[str, Any]] = {
    "B0": {"family": "bi_eg_pglg_lite", "model_target": "src.model.BiEGPGLGNetLite.BiEGPGLGNetLiteConfig"},
    "FREQ": {"family": "freq_line_v3", "model_target": "src.model.FreqLineNetV3.FreqLineNetV3Config"},
    "A1": {"family": "trajlg", "experiment_variant": "A1"},
    "A2": {"family": "trajlg", "experiment_variant": "A2"},
    "A2-S": {"family": "trajlg", "experiment_variant": "A2S"},
    "A2-S-no-corr": {"family": "trajlg", "experiment_variant": "A2S"},
    "CAU": {"family": "cau", "model_target": "src.model.CAUNet.CAUNetConfig"},
    "A3": {"family": "trajlg", "experiment_variant": "A3"},
    "A3LP": {"family": "trajlg", "experiment_variant": "A3LP"},
    "A4": {"family": "trajlg", "experiment_variant": "A4"},
    "A5a": {"family": "trajlg", "experiment_variant": "A5a"},
    "A5b": {"family": "trajlg", "experiment_variant": "A5b"},
}

#: P1 screening order from the parent plan.
SCREENING_RUNGS = ["B0", "A1", "A2", "A4"]
#: Ladder continuation gated on the screening outcome.
LADDER_CONTINUATION_RUNGS = ["A3", "A5a", "A5b"]


def get_protocol(name: str) -> Dict[str, Any]:
    if name not in PROTOCOLS:
        raise KeyError(f"unknown protocol {name!r}; expected one of {sorted(PROTOCOLS)}")
    return PROTOCOLS[name]


def get_rung(name: str) -> Dict[str, Any]:
    if name not in RUNG_REGISTRY:
        raise KeyError(f"unknown rung {name!r}; expected one of {sorted(RUNG_REGISTRY)}")
    return RUNG_REGISTRY[name]


def screening_rungs() -> List[str]:
    return list(SCREENING_RUNGS)


def check_seed_contract(run_config: Dict[str, Any]) -> None:
    """Fail loudly when the data population seed leaks into model seeding."""
    if int(run_config["data_seed"]) != DATA_SEED:
        raise ValueError(
            f"data_seed must be the frozen population seed {DATA_SEED}, got {run_config['data_seed']}"
        )
    protocol = get_protocol(run_config["protocol"])
    if int(run_config["model_seed"]) not in [int(s) for s in protocol["model_seeds"]]:
        raise ValueError(
            f"model_seed {run_config['model_seed']} is not declared for protocol "
            f"{run_config['protocol']}: {protocol['model_seeds']}"
        )
    if int(run_config["model_seed"]) == DATA_SEED:
        raise ValueError("model_seed collides with DATA_SEED; the two roles must stay separate")


# ---------------------------------------------------------------------------
# Stage state machine
# ---------------------------------------------------------------------------


class ProtocolStateMachine:
    """Deterministic epoch -> stage mapping with validated totals.

    The runner asserts `max_epochs` against this machine and records every
    stage transition; validation data never depends on the stage.
    """

    def __init__(self, protocol_name: str):
        self.protocol_name = str(protocol_name)
        stages = get_protocol(self.protocol_name)["stages"]
        self.stages: List[Dict[str, Any]] = []
        cursor = 0
        for index, stage in enumerate(stages):
            spec = dict(stage)
            spec["start_epoch"] = cursor
            spec["end_epoch"] = cursor + int(stage["epochs"])  # exclusive
            spec["stage_index"] = index
            if int(stage["epochs"]) <= 0:
                raise ValueError(f"stage {index} has non-positive epochs")
            if stage["kind"] not in ("fixed", "mixed"):
                raise ValueError(f"stage {index} kind must be fixed|mixed")
            if stage["kind"] == "fixed" and len(stage["snrs"]) != 1:
                raise ValueError(f"fixed stage {index} needs exactly one snr")
            if stage["kind"] == "mixed" and len(stage["snrs"]) != 2:
                raise ValueError(f"mixed stage {index} needs [lo, hi] snr bounds")
            self.stages.append(spec)
            cursor += int(stage["epochs"])
        self.total_epochs = cursor

    def assert_max_epochs(self, max_epochs: int) -> None:
        if int(max_epochs) != self.total_epochs:
            raise ValueError(
                f"max_epochs={max_epochs} contradicts protocol {self.protocol_name} "
                f"total {self.total_epochs}"
            )

    def stage_for_epoch(self, epoch: int) -> Dict[str, Any]:
        """Stage descriptor for a zero-based global epoch. Raises past the end."""
        for stage in self.stages:
            if stage["start_epoch"] <= epoch < stage["end_epoch"]:
                out = dict(stage)
                out["epoch_in_stage"] = epoch - stage["start_epoch"]
                out["is_stage_start"] = epoch == stage["start_epoch"]
                return out
        raise ValueError(
            f"epoch {epoch} outside protocol {self.protocol_name} range [0, {self.total_epochs})"
        )

    def boundaries(self) -> List[Tuple[int, Dict[str, Any]]]:
        """[(start_epoch, stage_without_bookkeeping)] for transition logging."""
        return [
            (
                stage["start_epoch"],
                {k: v for k, v in stage.items() if k not in ("start_epoch", "end_epoch")},
            )
            for stage in self.stages
        ]
