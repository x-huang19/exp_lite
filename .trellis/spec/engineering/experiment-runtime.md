# 实验环境与运行约束

从仓库指南移入，保留原有资源优先级、路径、权限和历史运行例外。课题日志命名见[仓库指南](../../../AGENTS.md)。

## Node09 container storage (2026-11-19)

- On Kubernetes `huangxian/podID=4` on node09, `/home/huangxian` is the node-local `/data/home/huangxian` ext4 hostPath. It survives Pod replacement on this node, but not loss or replacement of node09. Verify the mount, available space and UID/GID before each new job; do not assume a different host has the same storage.
- Use `/home/huangxian/experiment-work/exp_lite/<worktree-id>/<job-id>/` as the job root, with separate `data/`, `cache/`, `tmp/`, `logs/` and working checkpoints. Set `TMPDIR`, plotting and library cache directories inside that job root. Use a distinct worktree ID based on the actual worktree path and a unique job ID, so projects, branches and concurrent jobs cannot mix.
- Keep intermediate data, preprocessing, transient logs and caches on that local root. Publish completed results, reproducible metadata and only the checkpoints/records needed for recovery or independent review to the original GPFS area `/huangxian/cds/exp_lite/runs/<worktree-id>/<job-id>/`. For long jobs, periodically copy essential recovery checkpoints to GPFS using destination-side temporary files, checksum verification and atomic rename; record both paths and the last verified copy.
- Prefer staging existing immutable GPFS inputs into that job’s local data directory after verifying identity. If copying is impractical, read them in place and record the reason. Do not regenerate, modify, move or delete the originals. Record any path remapping without rewriting frozen manifests. Preserve existing jobs and historical locations; do not migrate or interrupt active jobs.
- This placement policy takes precedence over older general instructions below or in environment guides that put caches or all logs on `cds`. For another host, first identify a persistent local scratch mount and apply the same project/worktree/job isolation. If unavailable, record the limitation and use a verified fallback without silently treating an ephemeral container layer as durable.

## Environment and resource map

The host source is /gpfs/home/huangxian/cds/exp_lite on DSS8440. Container paths below are views of that same durable source tree, not independent checkouts. Mounts, GPU UUIDs and Kubernetes exec were rechecked on 2026-10-26; availability and allocation must be checked again before each job.

| Access | Physical node and visible devices | Repository / durable storage |
| --- | --- | --- |
| Kubernetes namespace huangxian, podID=4 | node09, 4 x NVIDIA A100-SXM4-40GB | /huangxian/cds/exp_lite / /huangxian/cds |
| Docker hx4 | DSS8440, 8 x NVIDIA A40, 46068 MiB each | /data/gpfs/huangxian/cds/exp_lite / /data/gpfs/huangxian/cds |
| Kubernetes podID=1,2,3 | node06, one shared NVIDIA A40, 46068 MiB | /huangxian/cds/exp_lite / /huangxian/cds, verified in all three pods |

- podID=1/2/3 expose the same GPU UUID, GPU-b7a480e8-6033-7cdf-a551-9119ad539575. They are not three independent GPU resources. Visible devices do not establish exclusive allocation or permission to consume them.
- For every NEW experiment (training, inference, evaluation or GPU diagnostic), first inspect podID=4 and use an available A100 there. Select one free GPU per single-GPU job; four visible cards do not authorize four-GPU DDP, extra experiments or a larger batch/budget. Do not choose hx4 just because a historical command used it.
- Only after all four A100s are occupied/reserved, inspect the fallback pools: hx4's eight A40s and the one shared Kubernetes A40 below. Under the user's 2026-10-26 resource instruction, future fallback jobs may select a genuinely free, unreserved hx4 GPU; the historical GPU4/GPU5 selection is not a blanket restriction on new jobs. Verify environment compatibility and record why the primary pool could not be used. If the primary pod/exec/environment cannot be used, record the concrete failure and resolve it or obtain a material resource decision; do not silently bypass this priority.
- This new priority applies to future launches. Keep the already-running matched-fixed+Lpos job on hx4 GPU5 (started 2026-10-26); do not move, restart or duplicate it to adopt the new preference. Continuation/recovery preserves the recorded experiment environment unless explicitly changed by the user.
- Protect parallel 3d_query and all unrelated jobs. Do not restart, recreate or stop hx4, change another project's runtime/config/cache, or terminate unrelated GPU processes without explicit authorization.
- The pre-migration v4 queue and artifacts remain at host /data/home/huangxian/exp_lite, container /workplace/exp_lite. Do not relaunch that queue from this copy or remove the old tree while it is needed. Reconcile actual processes and terminal artifacts using MIGRATION.md and the original run status; saved PIDs are historical identifiers, not proof of liveness.

### Docker usage

As explicitly requested by the user on 2026-11-17, run all future experiments (including training, evaluation, inference and GPU diagnostics) as Linux root inside the selected container, using the existing exp_lite environment. Verify the effective UID before launching:

    docker exec --user 0:0 -w /data/gpfs/huangxian/cds/exp_lite hx4 /workplace/conda/bin/python <script-and-arguments>

For shell commands:

    docker exec --user 0:0 hx4 /bin/bash -lc 'cd /data/gpfs/huangxian/cds/exp_lite && <command>'

Use /workplace/conda/bin/python for project Python, tests, training, inference and simulation in hx4. It provides PyTorch 2.0.1+cu117 and Lightning 2.0.9, matching the active formal protocol. Do not substitute hx4's older /opt/conda environment merely because 3d_query uses it. Run from the repository root so imports resolve; do not copy 3d_query's PYTHONPATH=src assumption into this project.

### Kubernetes usage

kubectl is /home/huangxian/.local/bin/kubectl. In noninteractive shells set KUBECONFIG=/gpfs/home/huangxian/.kube/config. Preserve the shell's NO_PROXY coverage or unset HTTP_PROXY, HTTPS_PROXY, ALL_PROXY and lowercase equivalents for Kubernetes API calls.

The existing kubeconfig and client already support exec; no cluster/RBAC changes or pod creation are needed. On 2026-10-26, client v1.23.17 successfully executed commands in all four pods. `auth can-i get pods/exec -n huangxian` returned yes while `create pods/exec` returned no; do not treat the latter alone as proof exec is unavailable. Verify with an actual harmless exec.

Use this proxy-independent wrapper and resolve a Running, Ready pod dynamically; never hardcode its ReplicaSet suffix:

    kctl() {
      env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
          -u http_proxy -u https_proxy -u all_proxy \
          KUBECONFIG=/gpfs/home/huangxian/.kube/config \
          /home/huangxian/.local/bin/kubectl "$@"
    }
    POD_ID=4
    KUBE_POD=$(kctl --request-timeout=15s get pods -n huangxian -l "podID=$POD_ID" --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')
    test -n "$KUBE_POD" || exit 1
    kctl wait -n huangxian --for=condition=Ready "pod/$KUBE_POD" --timeout=10s
    kctl exec -n huangxian "$KUBE_POD" -- nvidia-smi --query-gpu=index,name,uuid,memory.used,utilization.gpu --format=csv
    kctl exec -n huangxian "$KUBE_POD" -- nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv

After selecting a genuinely free GPU (0 is an example, not a permanent assignment):

    kctl exec -n huangxian "$KUBE_POD" -- /bin/bash -lc 'cd /huangxian/cds/exp_lite && test "$(id -u)" = 0 && exec /usr/bin/env CUDA_VISIBLE_DEVICES=0 /opt/conda/bin/python <script-and-arguments>'

- Pod exec defaults to Linux root; explicitly check `id -u` is 0 before an experiment and do not use `setpriv` to drop privileges. Kubernetes authentication `--user` does not select the container's Linux UID. On 2026-11-17 hx4's NFS view displayed UID 65534 for root-created files while the pod's direct GPFS view displayed UID 0 for the same files. This view discrepancy alone does not establish server-side credential mapping or quota exemption. Verify storage ownership and readable checkpoints, and do not change ownership or permissions of unrelated files. Set job-local TMPDIR/MPLCONFIGDIR to writable run paths.
- Use `exec -i` when piping a script/heredoc to Python; omit `-t` for noninteractive jobs. An exec connection or shell ending does not prove its child job exited. Long jobs retain the same launch/PID/terminal-artifact rules below.
- GPU utilization 0% alone is not proof of availability. Inspect memory, compute processes, UUID and task reservations; protect all other projects in Kubernetes as well as hx4. The 2026-10-26 pod GPU request/limit fields were empty, so pod visibility is not evidence of scheduler-enforced GPU exclusivity.
- In podID=4, /workplace/conda is a symlink to /opt/conda, not a second environment. Prefer its canonical /opt/conda/bin/python: Python 3.9.7, PyTorch 2.0.1+cu117, Lightning 2.0.9. In hx4 those two prefixes are independent and contain different PyTorch/Lightning versions.
- podID=1 uses /opt/conda/bin/python: Python 3.10.11, PyTorch 2.0.1, Lightning 2.3.3. podID=2: Python 3.11.7, PyTorch 2.3.1+cu121, Lightning 2.3.0. podID=3: Python 3.9.7, PyTorch 1.11.0+cu113, Lightning 1.6.5. All were import-checked on 2026-10-22; they are not interchangeable formal training environments. No full exp_lite forward/DDP compatibility claim is established by these imports.
- Before selecting a different pod, verify its current mount, GPU UUID/allocation, interpreter and dependencies. Do not modify the scientific budget, seeds, data protocol or hardware-comparison claims merely to use another environment.

### Python, Conda and temporary overlays

- Current hx4 training processes were verified through /proc to execute /workplace/conda/bin/python3.9, with no CONDA_PREFIX, VIRTUAL_ENV or temporary PYTHONPATH set. Activation is not required for an explicitly selected interpreter.
- Do not rely on bare python/python3 or conda. hx4 and podID=2/3 login shells do not resolve python or conda by default; python3 there is a system interpreter without project dependencies. podID=4's login shell resolves /opt/conda, while direct exec has a different default PATH.
- hx4's /workplace/conda/bin/conda has a shebang pointing to /opt/conda/bin/python. Its presence does not identify the formal training environment. Select Python explicitly; any future package operation must first verify its target prefix rather than using bare pip or conda.
- hx4 also contains /workplace/conda-query3d-modern, /opt/conda/envs/qwen3_tf and /workplace/.venvs/paperbanana. The first is runnable but lacks conda-meta and a conda launcher; Qwen and paperbanana have different/missing exp_lite dependencies. Do not select them merely by name or apparent recency. envs/base_clone directories without Python or conda-meta are incomplete remnants, not runnable environments.
- /tmp/cds_scipy110 and /tmp/simulate_src_onnxruntime{,_nodeps} are package overlays, not independent Python/Conda environments. The shared cds/cache/09-28-beam-resolution-stagea/torch2_overlay is also an overlay. Its Torch and the temporary SciPy/ONNX Runtime native wheels target CPython 3.9; do not prepend them automatically, especially on Python 3.10/3.11.
- /tmp overlays may disappear with container replacement. /workplace environments remain dependencies outside the migrated source tree; cds overlays are durable files but still require explicit ABI/runtime selection. Do not delete or replace any of them during an audit.
- The detailed inventory, package versions, process evidence and scan limits are recorded in .trellis/migrations/python-environments-20261022.md. environment.yml describes the older 1.11 environment and is not a complete lock of the active 2.0.1 formal runtime.

## Durable files and path handling

- Use the Node09 storage policy above for new jobs; retain the existing `runs/<task-or-run>/` GPFS convention for published exp_lite results and do not rename historical layouts.
- For high-frequency experiment output, use verified non-GPFS local scratch and publish stable checkpoints to the durable run path via target-side staging and checksum verification. Set TMPDIR/MPLCONFIGDIR to writable job-local paths. Root execution does not prove quota exemption or write access on a remote mount; check the actual mount and output ownership before a new job, and do not change shared permissions merely for convenience.
- Offline wheels are staged at host /gpfs/home/huangxian/cds/whl, hx4 /data/gpfs/huangxian/cds/whl, Kubernetes /huangxian/cds/whl. Install only for a demonstrated missing dependency.
- No untracked datasets, intermediate runs, old logs or checkpoints were migrated. Select and verify necessary old artifacts before dependent work instead of copying or regenerating everything.
- Historical manifests and resolved configs are immutable evidence. For new jobs, override data/output roots for the selected mount. exp_lite currently has no general data.path_remap contract; do not copy that 3d_query setting and assume it works. Implement a scoped runtime mapping only if a selected loader needs it.
- The v4 new_data_root default points to the hx4 cds mount; override it for Kubernetes to /huangxian/cds/exp_lite/runs/v4_mainline/data. Likewise select the correct run-root. Some legacy configs still reference /workplace or old offline data roots and require explicit adaptation when used.
- The HMM baseline is external at /workplace/hmm_line_spec in hx4; HMM_LINE_SPEC_ROOT can override it. Its availability in Kubernetes is unverified. The old /data/gpfs/panguanglin/... dataset paths are not established as available in the selected pods.

## GPU jobs and evidence

- Before a long job, inspect current processes and GPU resources once. Use unique run/log paths, respect the active task's allocation, and preserve interrupted attempts.
- For jobs expected to exceed about five minutes, record command, source/config identity, seeds, environment, start time, output/log paths, expected terminal artifacts and DO_NOT_RELAUNCH: YES before launch. Add the actual container PID/process-group identity immediately after launch in the task checkpoint or linked handoff.
- After launch verify ranks, finite first-step loss, memory/utilization and provenance once. Classify completion from both process state and terminal artifacts; silence, a wrapper timeout, Ctrl-C or docker failure does not prove child exit.
- Use bounded waits or a background completion mechanism, not busy polling or repeated startup checks. An authorized stop must target the owned process tree only.
- Independent jobs may run concurrently on disjoint allocated resources. Dependent stages wait for successful input artifacts. Do not duplicate a running experiment after changing chat or repository path.
- Use the selected checkpoint, resolved config and frozen manifest. Report denominators, metric definitions, hardware and cost. Distinguish code facts, completed evidence and hypotheses; do not infer a model mechanism from a metric alone.
- Before changing schema, RNG, supervision or producer/consumer behavior, settle writer/reader ownership, merge precedence, optional/default/empty cases and failure semantics. Use one decisive boundary check before an expensive run.
- Check evaluator/data comparability and raw evidence before attributing failures to model structure. A validator failure is not automatically a producer failure; fix an incorrect check and reuse valid artifacts before regenerating them.
- Truth and component IDs belong in supervision and offline evaluation, never the model's inference forward features. For v4 keep nonzero weak positives, true-off negatives and unknown/boundary masks distinct; preserve the fixed-background paired-scene contract.
- Do not add threshold/checkpoint/range sweeps, redundant short runs or extra modules without a decision-relevant reason and task authorization. Freeze thresholds on val and keep test independent.

## Commands

- Select the container-specific interpreter above explicitly. In hx4, syntax check: `/workplace/conda/bin/python -m py_compile <file.py>`; focused tests: `/workplace/conda/bin/python -m pytest tests/<selected_test>.py`.
- New GPU config/shape checks and experiments use podID=4 first, from `/huangxian/cds/exp_lite` with `/opt/conda/bin/python`. Use hx4 only under the fallback rule above, from `/data/gpfs/huangxian/cds/exp_lite` with `/workplace/conda/bin/python`.
- PG-LGNet Hydra entrypoint in podID=4: `/opt/conda/bin/python train.py --config-name train_pglg_online`. The v4 experiment uses `--config-name train_v4_mainline`; select the runtime/data roots for the chosen mount. This is an entrypoint reference, not authorization to duplicate the existing queue.
