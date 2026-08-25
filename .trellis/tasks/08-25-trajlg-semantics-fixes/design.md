# Design — TrajLG Semantic and Graph Correctness

## Variant Construction

Introduce one authoritative variant specification that controls module construction and decoder inputs. Avoid deriving training variants from `inference_ablation` booleans.

| Variant | L3 decoder input | Memory/restore | Decoder/head |
|---|---|---|---|
| A1 | direct temporal L3 | none | shared plain/shared head |
| A2 | trajectory-aligned L3 | none | same as A1 |
| A3 | aligned L3 restored at L3 | Memory + L3 | same as A1 |
| A4 | restored L3 and L2 | Memory + L3/L2 | same as A1 |
| A5a | restored L3 and L2 | same as A4 | + directional refine |
| A5b | restored L3 and L2 | same as A4 | A5a + ThinLineHead |

The variant builder emits active modules and expected trainable parameter prefixes. A validation helper compares the resolved graph against this contract before optimizer creation.

## Correlation Boundary Contract

`TrajectoryCorrelation` emits logits/features and a boolean validity tensor with identical candidate axes. Invalid correlation values are zeroed before structure encoding. `TrajectoryAlignedMixer` uses masked exponentiation and valid-only renormalization. Where valid mass is zero, attention and aligned residual are zero and the block returns the identity/local path.

This fallback avoids both NaNs and the current semantic error where a finite sentinel softmax can distribute mass across invalid replicated samples.

## Data Flow

`input -> shared local encoder -> L3 temporal path -> [optional correlation/alignment] -> [optional Memory + restore] -> shared decoder -> [optional directional refine] -> [optional ThinLineHead]`

Local logits may condition Memory/Restore but cannot be the only loss path for the module under test. Restore-L3 is the first Memory readout by definition.

## Diagnostics and Compatibility

- Return a structured diagnostics mapping alongside logits without changing the external train/validation output contract.
- Keep current inference switches in a separate runtime probe layer. `disable_memory` continues to imply no restore for inference safety.
- Strict-load tests define which construction variants are checkpoint-compatible; do not silently accept missing/unexpected keys.

## Likely Files

- `src/model/BiEGTrajLGNet.py`
- `src/module/blocks/trajectory_correlation.py`
- `src/module/blocks/trajectory_aligned_mixer.py`
- `src/module/blocks/trajectory_memory.py`
- `src/module/blocks/relation_gated_restore.py`
- `src/module/blocks/thin_line_decoder.py`
- `config/model/bi_eg_traj_lg.yaml`
- focused `tests/test_bi_eg_traj_lg_*` and trajectory block tests

## Rollback

Keep variant routing separate from boundary normalization where practical. If compatibility breaks, revert the construction-time manifest independently while retaining numerically safe masking.
