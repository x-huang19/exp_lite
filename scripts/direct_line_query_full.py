"""Train the complete round-seven A inference path on its original view schedule."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import random
import shutil
from time import monotonic

import numpy as np
import torch
from torch import nn

from scripts import direct_line_query_owner as owner
from scripts import direct_line_query_ranking as ranking
from scripts.direct_line_query_owner_io import split_batch
from scripts.single_band_scale_train import BATCH, checkpoint, gpu_utilization


UPDATES = 10176
EPOCH_STEPS = UPDATES // 8
SEED = 42
LR = 1e-4
OFF_PATH = ("backbone.seg_head.", "backbone.nre.ridge_head.")


def build(args, protocol, *, verify_initial=False):
    detector, query = owner.model_setup(args, protocol)
    if verify_initial:
        owner.initial_validation(args, protocol, detector, query)
    model = nn.ModuleDict({"backbone": detector.backbone, "query": query})
    model.requires_grad_(True)
    for name, param in model.named_parameters():
        if name.startswith(OFF_PATH):
            param.requires_grad_(False)
    return model


def predict(model, mixture):
    backbone = model["backbone"]
    with torch.autocast("cuda", dtype=torch.float16):
        outputs = backbone(mixture, return_decoder_features=True,
                           return_input_bands=True, skip_auxiliary=True)
        return model["query"](outputs["decoder_features"], outputs["input_bands"].float())


def locked_batches(args, protocol):
    dataset = ranking.datasets(args)
    views, order, _ = ranking.schedule(dataset)
    assert views == protocol["unique"] and [list(row) for row in order] == protocol["order"]
    assert owner.control.view_stream(dataset, len(dataset)) == protocol["primary_stream"] == owner.control.FULL_ORDER
    assert len(views) == 17932 and len(order) == UPDATES * BATCH
    assert sum(extra >= 0 for _, extra in order) == 376
    expected_order = owner.read(args.reference / "A/training.json")["actual_order"]
    assert hashlib.sha256(np.asarray(order, dtype="<i4").tobytes()).hexdigest() == expected_order
    recipes = {(str(directory), record["key"]): record["request"]["group"]
               for directory in (args.data / "data/train", args.wide)
               for record in owner.read(directory / "manifest.json")}

    def load(planned):
        attached, _, rows = split_batch(planned, views)
        items = [owner.labels_and_mixture(dataset, recipes, row) for row in rows]
        return planned, attached, owner.control.gpu_batch(items, device="cpu")

    plans = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    return owner.buffered(load, plans, workers=4, capacity=8)


def audit_step(params, before):
    groups = defaultdict(lambda: dict(parameters=0, gradient_tensors=0, updated_tensors=0))
    missing = []
    for name, param in params.items():
        group = groups[".".join(name.split(".")[:2])]
        group["parameters"] += param.numel()
        if param.grad is None:
            missing.append(name)
            continue
        assert param.grad.isfinite().all(), name
        group["gradient_tensors"] += int(param.grad.count_nonzero() > 0)
        group["updated_tensors"] += int(not torch.equal(param.detach(), before[name]))
    disconnected = [name for name, group in groups.items()
                    if not group["gradient_tensors"] or not group["updated_tensors"]]
    assert not disconnected, disconnected
    return dict(groups=groups, without_gradient=missing)


def archive_checkpoint(local, archive):
    archive.mkdir()
    target = archive / local.name
    temporary = archive / ("." + local.name + ".partial")
    digest = local.with_suffix(".pt.sha256").read_text().strip()
    shutil.copyfile(local, temporary)
    if owner.sha(temporary) != digest:
        raise IOError(f"checkpoint copy checksum mismatch: {temporary}")
    temporary.rename(target)
    target.with_suffix(".pt.sha256").write_text(digest + "\n")


def train(args, protocol, model):
    output = args.out / "full"
    output.mkdir()
    model.train()
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    first_weights = {name: param.detach().clone() for name, param in params.items()}
    optimizer = torch.optim.AdamW(params.values(), lr=LR)
    scaler = torch.cuda.amp.GradScaler(init_scale=256.)
    identity = dict(protocol=owner.sha(args.ranking / "protocol.json"),
                    reference=owner.sha(args.reference / "A/step-10176.pt"),
                    initial_backbone=protocol["shared_base"], initial_residual=owner.START,
                    initial_query=ranking.B_HEAD,
                    initial_report=owner.sha(args.ranking / "ranking/step-10176.pt"),
                    seed=SEED, batch=BATCH, lr=LR,
                    excluded_outputs=[name for name, p in model.named_parameters() if not p.requires_grad])
    keep_order = hashlib.sha256()
    losses, epochs = [], []
    retries = 0
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    for step, (planned, attached, items) in enumerate(locked_batches(args, protocol), 1):
        batch = {k: v.cuda() for k, v in items.items()}
        for _ in range(8):
            optimizer.zero_grad(set_to_none=True)
            prediction = predict(model, batch["mixture"])
            basic, _, _ = owner.losses_by_view(prediction, batch, with_owner=False)
            parts = owner.reduce_parts(basic, attached)
            loss = sum(parts)
            assert loss.isfinite(), step
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
            retries += 1
        else:
            raise RuntimeError(f"AMP repeatedly overflowed at step {step}")
        values = torch.stack([part.detach() for part in parts]).cpu().tolist()
        losses.append(values)
        keep_order.update(np.asarray(planned, dtype="<i4").tobytes())
        if step == 1:
            audit = audit_step(params, first_weights)
            del first_weights
            first = dict(losses=values, **audit, gpu=gpu_utilization(),
                         peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            owner.publish(output / "first-step.json", first)
            owner.publish(args.archive / "first-step.json", first)
        if step == 1 or step % 200 == 0:
            print(step, "mean losses", np.mean(losses[-200:], 0).tolist(),
                  "seconds", round(monotonic() - started, 1), "GPU", gpu_utilization(), flush=True)
        if step % EPOCH_STEPS == 0:
            stream = keep_order.hexdigest()
            checkpoint(output, dict(update=step, weights=model.state_dict(), optimizer=optimizer.state_dict(),
                                    scaler=scaler.state_dict(), stream=stream, identity=identity,
                                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                                    numpy_rng=np.random.get_state(), python_rng=random.getstate()))
            archive_checkpoint(output / f"step-{step}.pt", args.archive / f"step-{step}")
            epochs.append(dict(step=step, mean_loss=np.mean(losses[-EPOCH_STEPS:], 0).tolist(), stream=stream))

    assert step == UPDATES and len(epochs) == 8
    stream = keep_order.hexdigest()
    assert stream == owner.read(args.reference / "A/training.json")["actual_order"]
    elapsed = monotonic() - started
    owner.publish(output / "training.json", dict(identity=identity, updates=step, actual_order=stream,
                  epochs=epochs, main_views=step * BATCH, auxiliary_views=376, seconds=elapsed,
                  views_per_second=(step * BATCH + 376) / elapsed, amp_retries=retries,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, gpu=gpu_utilization()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "export", "evaluate"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    owner.add_run_paths(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = owner.read(args.ranking / "protocol.json")
    if args.phase == "evaluate":
        from scripts import direct_line_query_full_score as scoring

        scoring.evaluate(args, protocol)
        return
    model = build(args, protocol, verify_initial=args.phase == "train")
    if args.phase == "train":
        random.seed(SEED)
        np.random.seed(SEED)
        train(args, protocol, model)
    else:
        from scripts import direct_line_query_full_score as scoring

        target = args.out / "full/step-10176.pt"
        assert owner.sha(target) == target.with_suffix(".pt.sha256").read_text().strip()
        weights = torch.load(target, map_location="cpu")
        receipt = owner.read(args.out / "full/training.json")
        assert weights["identity"] == receipt["identity"] and weights["stream"] == receipt["actual_order"]
        model.load_state_dict(weights["weights"])
        scoring.export(args, protocol, model.eval(), predict)


if __name__ == "__main__":
    main()
