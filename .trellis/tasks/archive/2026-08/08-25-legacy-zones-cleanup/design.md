# Design: legacy-zones cleanup

## Strategy

Risk-tiered deletion with mechanical reference verification before every removal.
Validation runs inside container `hx4` (bind-mounted same tree at `/workplace/exp_lite`,
interpreter `/opt/conda/bin/python` = py3.9.7 + torch 1.11.0+cu113 + pl 1.6.5).

## Reference-check method

For each Python module candidate `<name>`:

```bash
grep -rn --include='*.py' -w "<name>" src/ scripts/ tests/ train.py *.py | grep -v "^src/<path-to-candidate>"
grep -rn "<name>" config/ --include='*.yaml'   # _target_ references
```

For each yaml candidate `group/name`: grep the defaults lists of all top-level
`config/*.yaml` plus `scripts/*.sh` for `group: name` / `--config-name` /
dot-key overrides.

A candidate is deletable only when zero references remain **after** its
cohort (wrapper + its config) is considered as one unit.

## Known hard keep-list (verified during recon)

- `src/task/{base,classification,coral,data2vec,dino,ssl,ssl_sp,ssl_line_detection,Rebuild,LineSpecDetec}.py` — imported at module load by `src/build.py`.
- `src/model/FLDNet.py` — canonical OTA source; imported by `src/module/PGLGNet.py`, used by `main_wav.py`.
- All BiEG*/FreqLine*/PGLG* wrappers + configs; active datasets (`simulate_line_dataset*.py`, `mix_line_dataset.py`, `fixed_scene_online_dataset.py`, `offline_line_dataset.py`); `src/data/preprocess/`; active losses in `src/loss/`.
- `src/module/` legacy modules are OUT of scope this pass (cross-import risk not yet audited).
- If a kept file (e.g. `src/task/classification.py`) imports a Tier-2 loss, that loss stays.

## Commit partitioning

1. `docs(design)` — relocate upgrade plan (already committed 5722e12)
2. `chore(cleanup): drop tier-1 dead files`
3. `chore(cleanup): drop tier-2 speaker-era leftovers (verified unreferenced)`
4. `chore(cleanup): tier-3 doc updates and decisions`

## Rollback

Each tier is an isolated commit → `git revert <sha>` restores it fully. No data
migration involved; nothing outside git-tracked files is touched.
