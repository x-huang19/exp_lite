# Existing baseline and external-data availability

Historical initial inspection below is retained as evidence, not live status.
2026-10-22 continuation correction: author weights are **not** required for
from-scratch CAU training. The primary paper was located; the reproduction,
official Supplement S4 access failure and explicit auxiliary choices are in
`cau-reproduction.md`. Existing verified SIO reader and uncompressed recordings
were found read-only in cds/3d_query. Both North recordings were decoded with
official 3276.8 Hz metadata; 60 injected samples and native qualitative figures
exist under cds/exp_lite/runs/v4_followup/real. Native reliable labels remain
incomplete; this does not block the semi-synthetic chain. See the versioned
unified report and external_status.json there for current evidence.

## Reusable traditional baseline

`/data/home/huangxian/hmm_line_spec/hmm_line_extractor.py` is readable in the `hx4` mount at `/workplace/hmm_line_spec/hmm_line_extractor.py`. It exports `make_line_spectrum_tuned_config` and `detect_lines_hmm`, with a frequency-by-time 256×256 interface and binary track mask. The existing local CLI in `hmm_line_spec/main.py` uses this implementation. `scripts/v4_external_baseline.py` adapts its mask to v4 `[T,F]` and preserves its tuned defaults; there is no training or newly invented scoring rule. It can run as a common baseline once passed the same paired v4 spectra and split manifests. Because its output is binary, threshold calibration for probability metrics does not apply; report its mask metrics and runtime as a separate traditional row.

The older `hmm_test.py` imports `HMMSpecLineDetector` from a sibling tree but fixes `segment_length=64` and contains a different historical evaluation recipe. The current local HMM CLI/API is preferred because it directly accepts full 256×256 samples and avoids its missing-import invocation path.

## Real recording availability

Three large archives are present under `/data/home/huangxian/data` and mounted into `hx4`:

- `J1312340.hla.north.sio.gz` (378,066,375 compressed bytes)
- `J1341145.hla.north.sio.gz` (481,411,423 bytes)
- `J1341145.hla.south.sio.gz` (498,618,120 bytes)

`positions_hlanorth.txt` accompanies the North recordings. The `.sio.gz` files decompress to binary SIO records; their first bytes include a header, but this repository and the nearby HMM project contain no reader/decoder or local format specification. Therefore they are not currently safe to pass as waveform arrays, and no real-background injection or native-real evaluation has been claimed. These files need an authorized/verified SIO reader and sampling/channel metadata first. The separate old formal dataset root `/data/gpfs/panguanglin/cds/huangxian/freq_line_new_0724` fails in `hx4` with “Too many levels of symbolic links.”

## CAU-Net availability

There is no CAU implementation/config/checkpoint in the `exp_lite` repository or the explicitly inspected adjacent HMM project. Without the cited official source artifact and a compatible checkpoint, CAU training is not reproducibly available in this execution environment. Continue the v4 A2 / A2-S comparison and record CAU as a missing primary-comparison row rather than claiming parity.

## 3d_query boundary

Only the file listing and format header of the named SIO inputs were inspected. No 3d_query runtime, outputs, model cache, or pseudo-labels were read or changed.
