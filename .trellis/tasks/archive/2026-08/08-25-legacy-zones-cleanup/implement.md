# Implement: legacy-zones cleanup

Pre-cleanup validation: `pytest tests` in hx4 → **82 passed** (baseline green).

## Checklist

- [x] 0. docs(design): relocate upgrade plan → commit 5722e12
- [ ] 1. Tier 1 pre-checks (grep importers per target)
- [ ] 2. Tier 1 delete + commit
- [ ] 3. Tier 2 scripted reference audit → record results below
- [ ] 4. Tier 2 delete verified set + commit
- [ ] 5. Tier 3: AGENTS.md / CLAUDE.md `configs/` mention removal; decisions for train.yaml / train_pglg_lite_online.yaml / stale top-level configs; commit
- [ ] 6. hx4 re-validation: pytest tests + hydra compose of 4 active entrypoints
- [ ] 7. Update `.trellis/spec/architecture/legacy-zones.md` to post-cleanup state
- [ ] 8. task.py finish + archive

## Tier 2 audit results

(record per-target findings here)

## Rollback points

Each tier commit is independently revertable.

## Tier 2 audit results
- 142 python candidates → 52 clean + 90 flagged on pass 1 (kept-set excluded held files — blind spot)
- Cohort-aware pass 2: 111 py + 60 model yaml deletable; 31 HOLD with live refs (tier2-manifest.txt)
- Groups: pipeline keep {default, default_serial_spec, default_serial_8k} / delete 12; experiment/speaker zero-ref deleted; algo lamb+lars deleted as cohort
- Validation gap found by hx4 pytest: kept focal_loss/mask_balanced_bce imported deleted base_classification_loss → restored in bc56093; AST import-closure scan now clean
- hx4 final: 82 tests passed; 4 entrypoints compose OK
