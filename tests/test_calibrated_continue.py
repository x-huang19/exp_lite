from types import SimpleNamespace
from scripts.motion_calibrated_continue import RecoveryArchive


def test_resume_skips_previously_archived_checkpoint(tmp_path):
    callback = RecoveryArchive(tmp_path, first_epoch=18)
    archived = []
    callback.archive = lambda trainer: archived.append(trainer.current_epoch)
    for epoch in (18, 19, 20, 21):
        callback.on_train_epoch_start(SimpleNamespace(current_epoch=epoch), None)
    assert archived == [21]
