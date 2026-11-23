# Engineering Guidelines

> Config system, testing, and repo hygiene — the "how to work here" layer.

---

## Guidelines Index

| Guide | Description |
|-------|-------------|
| [Hydra Config System](./hydra-config-system.md) | Group layout, `_target_` Config-surgery rule, train_type dispatch, defaults-list style, path conventions |
| [实验运行约束](./experiment-runtime.md) | 新实验的节点优先级、解释器、工作盘、归档和续跑 |
| [Testing](./testing.md) | pytest conventions, `_tiny_config` pattern, CPU-first rules, exact invocation form |
| [Repo Hygiene & Git](./repo-hygiene.md) | What never gets committed, commit message style, environment/container facts |

---

## Commands That Actually Work

```bash
python -m py_compile <file.py>          # syntax check (host-safe)
python -m pytest tests                  # full suite (run from repo root; form matters, see Testing)
python train.py --config-name train_freq_line_v3    # active training entrypoints
python check_gpu.py                     # CUDA availability
```

GPU 与完整依赖检查按[实验运行约束](./experiment-runtime.md)选用当前可用的节点和解释器。

## Historical environment pins

`environment.yml`: python 3.9.7, `torch==1.11.0+cu113`, `pytorch-lightning==1.6.5`, `hydra-core==1.2.0`, `omegaconf==2.2.2`, `torchmetrics==0.9.2`, pytest 6.2.4. There is no requirements.txt / pyproject / lint config — the project is not an installable package; modules resolve via CWD.
