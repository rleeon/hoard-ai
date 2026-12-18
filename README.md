# hoard-ai

Lightweight, pure-Rust AI models for [Hoard](https://github.com/rleeon/hoard):

1. **Save-path triage (`models/hoard_triage.bin`)**: classifies candidate save folders into `TRACK`, `REVIEW`, or `REJECT`, plus a learned `DESCEND` head for adaptive directory exploration.
2. **Game executable detection (`models/hoard_proc.bin`)**: classifies live processes into `GAME`, `UNCERTAIN`, or `NON_GAME` using process name, path zone, parent process, and cached level-1 binary directory signals (never reading memory, command line, or environment).
3. **Adaptive compression selector (`models/hoard_compress.bin`)**: cold-start tabular policy over a 3x4 KiB multi-window byte probe paired with bounded local recipe memory (zero server changes).

All three models share one zero-ML-dependency pure-Rust flat decision-tree engine (`rust/src/core.rs`), occupy under 160 KB combined in RAM, and run in microseconds on CPU.

## Layout

- `core/`: shared Python FNV-1a hashing, quantized `i8` linear layer, 12-byte `FlatNode` serializer/evaluator, Platt calibration, and conformal thresholds.
- `saves/`: save-path triage feature extractor, dataset builder, trainer, stress suite, and 102-case anti-parent torture suite.
- `executables/`: game process/executable feature extractor, trainer, adversarial stress suite, and live `/proc` audit.
- `compression/`: single-pass 3x4 KiB probe, cold-start trainer, local recipe memory, and head-to-head `zstd` / `hoard-deflate` benchmark.
- `bridge/`: unified bounded local memory and bidirectional Saves <-> Executables handshake tests.
- `rust/`: pure-Rust unified evaluator for all three models, shared local memory, and CLI (`hoard-triage`).
- `colab/`: Google Colab training notebook.
- `models/`: prebuilt binaries (`hoard_triage.bin`, `hoard_proc.bin`, `hoard_compress.bin`), 1:1 Python/Rust parity fixtures, and aggregate metrics.
- `scripts/verify.sh`: local pre-release verification across all three models.

## Quick start

Verify everything locally (takes a few seconds):

```sh
./scripts/verify.sh
```

Run the CLI against an existing Hoard installation's `detection.json`:

```sh
./rust/target/release/hoard-triage from-detection
./rust/target/release/hoard-triage bench
./rust/target/release/hoard-triage scan ~/Documents/My\ Games --depth 2
```

On Windows:

```powershell
.\run-windows.ps1
```

## Releases

Pushes to `main` do not run CI. Run `./scripts/verify.sh` locally, commit the updated `models/hoard_triage.bin`, and push a `v*` tag to trigger `.github/workflows/release.yml`, which verifies the committed binary and drafts a GitHub release with `hoard_triage.bin`, its SHA-256 checksum, and `metrics.json`.
