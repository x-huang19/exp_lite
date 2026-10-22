# 2026-10-22 lightweight migration

Code and task materials were copied from `/data/home/huangxian/exp_lite` at commit `34388460bdb99dae37a529bb0c68b683f1301188`. All 589 tracked files matched SHA-256 before the destination-only path edits. The complete `.git` directory was preserved, including history and remote configuration. The previous destination checkout (`d41c49f`) is preserved at `/gpfs/home/huangxian/cds/exp_lite.before-migration-20261022-145607`.

Host `/gpfs/home/huangxian/cds/exp_lite` and hx4 `/data/gpfs/huangxian/cds/exp_lite` are views of the same tree. No container restart or mount change was needed. `AGENTS.md` and the v4 `new_data_root` default were updated only in this copy. These changes were initially left uncommitted; subsequent commit/push was explicitly requested by the user. The migrated repository has independent Git metadata: future commits here do not automatically change the original active-job checkout.

## Active jobs — DO_NOT_RELAUNCH: YES

The current formal cohort remains owned by the original tree. Its coordinator PID was 2784147 inside hx4 at handoff; reconcile process state and terminal artifacts before any restart. GPU4/5 training was not stopped or copied. The old tree must remain accessible until its queue and evaluation finish. This copy is for future code work; do not edit the original active experiment implementation concurrently.

- Original host run root: `/data/home/huangxian/exp_lite/runs/v4_mainline`
- Original container run root: `/workplace/exp_lite/runs/v4_mainline`
- Result document: original run root `results.md`
- Unified results: original run root `unified_results.json`
- Frozen manifests: original run root `data/manifest.json` and split JSONL files
- Status and failures: per-run `status.json`, `failures.json`, `failed_attempts/`

No untracked `runs/`, `log/`, `data/`, checkpoints, outputs, bytecode or CodeGraph cache were copied. Tracked source/config/task documents and any tracked data placeholders were retained. Original files have not been deleted; necessary historical evidence can be selected later without copying all intermediate artifacts. Historical path references in old task documents and manifests are preserved rather than rewritten.

## Runtime dependencies

Use `/workplace/conda/bin/python` inside hx4, matching the exp_lite formal environment (PyTorch 2.0.1+cu117, Lightning 2.0.9). The environment lives outside this repository and remains available through the old parent mount; this migration does not make the repository self-contained for another container or host.

The optional traditional HMM is also external at `/workplace/hmm_line_spec`; `HMM_LINE_SPEC_ROOT` can override its location. Old offline datasets, checkpoints and several legacy configs still use original absolute paths and need explicit overrides when selected. The v4 synthetic generator does not need those offline datasets. Future v4 artifacts default to the new cds repository path. In a differently mounted environment, override `new_data_root` and run-root paths; do not modify immutable old manifests.

## Read-only environment check

```bash
docker exec --user 20240803:20240803 -w /data/gpfs/huangxian/cds/exp_lite hx4 /workplace/conda/bin/python -c 'import torch, pytorch_lightning, src.model.BiEGTrajLGNet; print(torch.__version__, pytorch_lightning.__version__)'
```

The migration inventory with per-file hashes is `.trellis/migrations/20261022-145607.json`. No new training or data regeneration is required to verify a byte-identical source copy.

## Operational constraints adapted from 3d_query

The destination AGENTS.md now carries the relevant continuity, durable-path, shared-GPU, job-protection, dynamic pod lookup, proportional verification and no-automatic-commit rules from cds/3d_query/AGENTS.md. exp_lite's own architecture, source layout, current hx4 GPU4/5 allocation and formal Python environment remain authoritative.

Read-only probes on 2026-10-22 confirmed:

- hx4: eight A40 devices and the new cds repository mount.
- Kubernetes namespace huangxian, podID=4 on node09: four A100-SXM4-40GB devices, repository mount, and /workplace/conda with PyTorch 2.0.1+cu117 / Lightning 2.0.9.
- podID=1/2/3 on node06: the exp_lite mount exists in all three; all expose the same single A40 UUID. The source guide's older missing-mount statement for podID=2/3 was not copied.
- podID=1: /opt/conda has PyTorch 2.0.1 / Lightning 2.3.3 and /workplace/conda is absent. The subsequent detailed Python audit completed for all four pods; see .trellis/migrations/python-environments-20261022.md for the environment matrix and differences.

These are visibility, mount and version observations, not free-resource reservations or authorization to move the current experiment. The operational audit launched no new GPU work or training, installed no packages and restarted no container. exp_lite does not currently implement 3d_query's data.path_remap setting; new mounts require explicit supported path overrides, preserving old manifests.

## Verification result

The destination was checked inside hx4 as UID/GID 20240803:20240803. Model and dataset imports succeeded, Hydra resolved the v4 simulation and the new data root correctly, and the remaining 587 unmodified tracked files still matched the inventory. The original cohort process was still alive after migration. No new experiment was launched and the original source tree was unchanged. The import check emitted a Matplotlib HOME-cache warning; use a writable job-local `MPLCONFIGDIR` under the durable cds mount, as documented by the subsequent permissions audit.

## Git synchronization

The original history and exp branch were preserved at migration. The user subsequently authorized committing the destination's migration/config/environment records and pushing exp. origin uses SSH to the same x-huang19/exp_lite repository because HTTPS had no usable cached credential and SSH authentication succeeded. Generated audit outputs, old runs, checkpoints and logs remain excluded; the per-file migration hash inventory is metadata only. No force push or update of the original active-job checkout is required.
