"""Checkpoint callback with a stable, role-specific Lightning state key."""

from __future__ import annotations

from pytorch_lightning.callbacks import ModelCheckpoint


class FreqLineModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that can coexist with the legacy checkpoint callback.

    Lightning 1.6 derives ``ModelCheckpoint.state_key`` from the monitor and
    trigger settings.  The curriculum's anchor callback intentionally uses
    the same monitor as the legacy callback, so the generated keys collide
    when a checkpoint is reloaded.  Adding the explicit role keeps callback
    state (best score/path) independently restorable for anchor, robust and
    combined checkpoints.
    """

    def __init__(self, *args, freq_line_role: str = "", **kwargs):
        self.freq_line_role = str(freq_line_role)
        super().__init__(*args, **kwargs)

    @property
    def state_key(self) -> str:
        base = super().state_key
        return f"{base}-freq-line-{self.freq_line_role or 'default'}"
