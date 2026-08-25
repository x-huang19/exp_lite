# Repo Hygiene & Git

> What this repo commits, what it must never commit again, and how history is actually written.

---

## Never Commit (hard rule from AGENTS.md / CLAUDE.md)

- Generated data, checkpoints, ONNX files (`*.onnx`), bundle files (`*.bundle`), figures.
- Output dirs: `data/`, `log/`, `runs/`, `outputs/`, `result/`, `png/`, `lightning_logs/`, `__pycache__/`, `.pytest_cache/`.
- This repo previously had large artifacts purged from history — do not reintroduce them.

Current violations that already exist (do not add more of the same): tracked `model_test.py` (gitignored but tracked — rule ineffective), root-level one-off scripts and stray artifacts (`FLDNet.py.bak`, ONNX/bundle files, `temp/claude_code_update.md`). New tool scripts go in `scripts/`, not the repo root.

## Commit Message Style (observed convention)

Conventional Commits with project scopes, as in real history:

```
feat(traj-lg): add BiEGTrajLGNet model implementation
fix(line-sim): constrain track variation and prevent crossing
feat(line-loss): add masked local and evidence-support objectives
```

Scopes seen: `traj-lg`, `line-sim`, `line-loss`, `line-model`. Bodies list component bullets; a body + `Co-Authored-By` trailer is used for larger features. Counter-example from history: bare `aaaa` / `fix bug;` subjects — avoid.

## Branch & Environment Facts

- Working branch: `exp`; remote: github.com/x-huang19/exp_lite.
- Host repo `/data/home/huangxian/exp_lite`; validation/training runs inside container `hx4` at `/workplace/exp_lite`.
- Host shell has no Python ≥ 3.9 (system python3 = 3.8.10); Trellis tooling uses `/home/huangxian/.micromamba/envs/trellis-python/bin/python`.
- Project runtime env comes from container Python 3.9.7 + torch 1.11.0+cu113 (`environment.yml` is a raw conda-export dump — read pins from the pip section).

## Mixed-Language Comments

Core numeric code carries Chinese + English comments (e.g., `src/build.py:46-51`, `src/train.py:39-92`). Either language is acceptable; keep existing comments when editing rather than mass-translating.

## Trellis-Specific

- `.gitattributes` carries only `.trellis/workspace/*/journal-*.md merge=union` — journals append-only by design; don't add rules for `workspace/*/index.md` (fully regenerated each session).
- `.trellis/spec/` and `.trellis/tasks/` are meant to be committed once stable; session journals are auto-committed by Trellis scripts per `session_commit_message` in `.trellis/config.yaml`.
