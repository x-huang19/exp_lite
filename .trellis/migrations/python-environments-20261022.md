# Python / Conda environment audit — 2026-10-22

Scope: hx4 and the dynamically resolved Running pods with podID=1/2/3/4 in namespace huangxian. Checks covered interpreter identity, prefix/base_prefix, Conda registrations and named directories, temporary package directories, login-shell selection and Python process identity. No environment was installed, activated, removed or modified; no training or GPU computation was launched.

Raw inventories, isolated import probes and small audit scripts are retained under [runs/environment-audit-20261022](../../runs/environment-audit-20261022/). This is an ignored generated audit directory, not a migrated historical run. The imported modules were Torch, Lightning, torchaudio, Hydra, OmegaConf, NumPy and SciPy; imports were performed in child processes with bytecode disabled and without user-site/PYTHONPATH overlays.

## Interpreter matrix

| Container | Interpreter | Python | Torch / CUDA build | Lightning | Conda package | Assessment |
| --- | --- | --- | --- | --- | --- | --- |
| hx4 | /workplace/conda/bin/python | 3.9.7 | 2.0.1+cu117 / 11.7 | 2.0.9 | 4.10.3 | Actual exp_lite formal runtime; core imports passed |
| hx4 | /opt/conda/bin/python | 3.9.7 | 1.11.0+cu113 / 11.3 | 1.6.5 | 4.10.3 | Older independent base; core imports passed, different protocol environment |
| hx4 | /workplace/conda-query3d-modern/bin/python | 3.9.7 | 2.0.1+cu117 / 11.7 | 2.0.9 | absent | Runnable separate prefix without conda-meta or a conda launcher; NumPy 1.20.3 differs from formal 1.22.4 |
| hx4 | /opt/conda/envs/qwen3_tf/bin/python | 3.10.20 | 2.3.1+cu118 / 11.8 | 2.6.5 | not installed in this child env | Registered Conda env; torchaudio, Hydra, OmegaConf and SciPy absent |
| hx4 | /workplace/.venvs/paperbanana/bin/python | 3.10.20 | absent | absent | absent | venv based on qwen3_tf Python; isolated package set, NumPy 2.2.6 |
| podID=4 | /opt/conda/bin/python | 3.9.7 | 2.0.1+cu117 / 11.7 | 2.0.9 | 4.10.3 | Core imports passed; /workplace/conda is an alias of this same prefix |
| podID=1 | /opt/conda/bin/python | 3.10.11 | 2.0.1 / 11.7 | 2.3.3 | 23.3.1 | Core imports passed; Hydra 1.3.2/OmegaConf 2.3.0 differ from formal |
| podID=2 | /opt/conda/bin/python | 3.11.7 | 2.3.1+cu121 / 12.1 | 2.3.0 | 24.1.2 | Core imports passed; different Python and training stack |
| podID=3 | /opt/conda/bin/python | 3.9.7 | 1.11.0+cu113 / 11.3 | 1.6.5 | 4.10.3 | Core imports passed; old stack matching hx4's /opt base |

Torch versions in this table come from actual module imports; distribution metadata may omit the +cu117 suffix. In podID=4, samefile and realpath checks confirmed /workplace/conda and /opt/conda are the same prefix and Python binary. In hx4 they are separate prefixes and separate Python binaries. Matching a path string between containers is therefore insufficient.

No full exp_lite forward/backward, DDP, CUDA-kernel or end-to-end experiment compatibility test was run for alternative environments. This audit does not authorize migrating a live formal run.

## Actual startup and current processes

- The live hx4 coordinator and formal launcher processes use /workplace/conda/bin/python. The two training roots were PID 2784156 (A2 seed42) and PID 2784157 (A2-S seed42) in the observed process groups, whose executable resolves to /workplace/conda/bin/python3.9.
- Their working directories are under the original /workplace/exp_lite/runs/v4_mainline tree. The process environment did not set CONDA_PREFIX, VIRTUAL_ENV, PYTHONHOME or PYTHONPATH. Explicit interpreter selection does not require conda activate.
- The inventory grouped processes with identical executable, entrypoint, cwd and selected environment keys; training groups include DataLoader/distributed children. It deliberately did not record full command arguments or unfiltered environment variables.
- At audit time no Python process groups were visible in the podID=1/2/3/4 process namespaces, apart from the short-lived audit probes. This is a snapshot, not a GPU reservation claim.
- hx4 and podID=2/3 login shells do not find bare python or conda. Their python3 resolves to the system Python: 3.8.10 in hx4/podID=3 and 3.10.12 in podID=2, without the project dependency stack.
- podID=1 and podID=4 login shells resolve /opt/conda/bin/python. podID=4's direct-exec PATH differs from its login-shell PATH, so use absolute interpreter paths for reproducibility.

## Conda launchers and incomplete directories

- hx4's /workplace/conda/bin/conda starts with #!/opt/conda/bin/python. Running this copied launcher does not establish that /workplace/conda is being managed; verify prefix ownership before any future package operation.
- /workplace/conda-query3d-modern is a runnable Python prefix, but has neither conda-meta nor bin/conda. Its directory name does not make it a Conda-managed environment.
- hx4 /workplace/conda/envs/base_clone contains assorted executable scripts but no bin/python, no bin/python3 and no conda-meta. It is not a usable Python environment.
- podID=4 exposes the same incomplete base_clone directory through both /opt/conda/envs and its /workplace/conda alias. It is one remnant, not two environments.
- No environment or remnant was deleted. A missing project dependency in the Qwen/paperbanana environments is a scope difference, not evidence that those environments are broken for their own tools.

## Temporary Python packages and durable overlays

| Location in hx4 | Contents | Classification and ABI |
| --- | --- | --- |
| /tmp/cds_scipy110 | SciPy 1.10.1 | pip target overlay, CPython 3.9 native wheel; no Python interpreter |
| /tmp/simulate_src_onnxruntime_nodeps | ONNX Runtime 1.19.2 | pip target overlay, CPython 3.9 native wheel; no Python interpreter |
| /tmp/simulate_src_onnxruntime | ONNX Runtime 1.19.2, NumPy 2.0.2 and helper packages | pip target overlay; contains CPython 3.9 native extensions and a different NumPy; no Python interpreter |
| /data/gpfs/huangxian/cds/cache/09-28-beam-resolution-stagea/torch2_overlay | Torch 2.0.1+cu117, torchaudio 2.0.2+cu117, torchvision 0.15.2+cu117, Lightning 2.0.9, torchmetrics 1.2.1, Triton 2.0.0 | Durable package overlay, not a Conda/venv prefix; Torch/audio/vision/Triton wheels target CPython 3.9 |

The durable overlay is visible in all four pods at /huangxian/cds/cache/09-28-beam-resolution-stagea/torch2_overlay. Existence does not mean it is enabled. No overlay was prepended or activated by this audit. The CPython 3.9 native wheels cannot simply be reused by podID=1's Python 3.10 or podID=2's Python 3.11; the presence of some pure-Python wheels does not make the whole overlay portable.

The /tmp targets are container-local and may disappear when the container is replaced. The /workplace environments are outside the migrated repository and still depend on the original parent mount. The cds overlay is durable, but its ABI, packages and intended task still need explicit selection.

## Launch rules for exp_lite

1. Continue the existing formal cohort on hx4 with /workplace/conda/bin/python. Do not activate another Conda env or add a temporary PYTHONPATH to a running or resumed formal experiment.
2. For a future explicitly selected podID=4 job, use /opt/conda/bin/python from /huangxian/cds/exp_lite and supply that mount's data/run-root overrides. Its /workplace/conda alias is equivalent, not an additional fallback.
3. Do not assume podID=1/2/3 are interchangeable with the formal runtime. Preserve experiment budgets and seed/data contracts when deciding any future environment change.
4. Do not use system python3, Qwen/paperbanana or incomplete base_clone for exp_lite training. Do not infer the selected interpreter from a copied conda launcher.
5. environment.yml records the older /opt/conda / Torch 1.11 stack. It is not a complete lock of the currently running Torch 2.0.1 formal environment; use the recorded runtime evidence when reproducing that cohort.

## Temporary/cache permissions and coverage limits

UID/GID 20240803:20240803 in hx4 cannot create a new child directly under the current shared cds/tmp or cds/cache parents, but can write under the migrated exp_lite/runs directory. The audit was therefore saved under exp_lite/runs/environment-audit-20261022. For future jobs use owned durable job-local runs/<run>/tmp and runs/<run>/cache, or an existing writable shared subdirectory; do not chmod/chown shared storage to work around this.

Discovery checked known Conda bases, named env directories and registries, /workplace/.venvs, /tmp, /var/tmp, /root, /opt and cds tmp/cache locations. It was bounded by directory count and depth and skipped model/data caches. hx4's broad /tmp traversal reached its 1600-directory cap; a targeted top-level environment-name check was also made. This is a catalog of observed candidates, not proof that no other environment exists anywhere on disk.

Kubernetes API DNS briefly failed during an inventory refresh; subsequent bounded probes completed for all four pods. No kubeconfig, proxy configuration, packages or container settings were changed. GPU initialization and environment installation were outside this check.
