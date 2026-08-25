# Design — TrajLG Formal Benchmark and Stress Validation

## Benchmark Matrix

The frozen matrix is three model families by three model seeds. All other protocol dimensions are constants. Run order may be interleaved by seed/model to reduce time-correlated hardware effects, but the registered matrix cannot change based on intermediate outcomes.

## Comparability Controls

- Preflight hashes the model/variant, dataset manifest, evaluator, protocol, resolved config, and code state.
- A formal cohort ID groups the nine runs. A changed hash creates a new cohort instead of replacing a row.
- Efficiency is measured on the same hx4 hardware, input shape, precision, batch size, warmup, and repetition count; training and inference measurements are labeled separately.

## Statistical Summary

- Report each seed rather than only aggregate values.
- Compute mean/std and same-seed model deltas across `[6, 42, 7777]`.
- Use validation-sample bootstrap intervals as within-seed measurement context and seed dispersion as training-variability context; keep the two uncertainty sources separate.
- Treat three seeds as decision support, not proof of population-level significance.

## Stress Views

The evaluator slices frozen predictions by SNR, scene/track type, weak-visible status, and post-occlusion reappearance windows. H0 views include sample FAR, false components, and confidence. No slice changes training or threshold selection.

## Report Structure

1. Cohort identity and completeness.
2. Primary current-code comparison.
3. Paired seed deltas and efficiency trade-offs.
4. SNR/scene/weak/reappearance/H0 stress views.
5. Cross-seed inference-mechanism consistency.
6. Historical-reference appendix.
7. Final decision, limitations, and artifact index.

## Failure Handling

Infrastructure failures may be rerun with the same registered identity. Divergent configs, corrupted artifacts, or metric-version changes invalidate the affected cohort and require a fresh cohort decision. Poor model results are valid outcomes and are never grounds for selective reruns.
