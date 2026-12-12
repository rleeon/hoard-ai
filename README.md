# hoard-ai

Lightweight save-path triage model for [Hoard](https://github.com/rleeon/hoard).

Given a candidate directory produced by Hoard's catalog and heuristic stages, the model classifies it into three buckets:

- `TRACK`: safe to auto-track.
- `REVIEW`: uncertain or empty; hold in probe mode or leave for the user.
- `REJECT`: regenerable cache, backup mirror, game installation, parent container, or stub.

Inference runs in pure Rust with zero ML runtime dependencies, under 100 KB of RAM, and roughly 12-20 microseconds per candidate on CPU.

## Layout

- `python/features.py`: canonical path normalizer, signed FNV-1a feature hashing, and tabular feature extractor (mirrored in `rust/src/features.rs`).
- `python/build_dataset.py`: dataset builder reading catalog and wiki inputs from local paths or environment variables.
- `python/train_and_export.py`: trains the two-stage stack (quantized `i8` linear text layer + two compact LightGBM ensembles), fits Platt calibration and class-conditional conformal thresholds, and exports `models/hoard_triage.bin`.
- `python/stress_test.py`: on-disk test suite covering real save shapes, emulators, engines, localized paths, and adversarial traps.
- `python/parent_torture_test.py`: 100-case parent-folder test verifying that install roots, studio folders, prefixes, and OS roots never leak to `TRACK`.
- `rust/`: pure-Rust reference evaluator and CLI (`hoard-triage`).
- `colab/`: Google Colab training notebook.
- `models/`: prebuilt `hoard_triage.bin`, parity fixtures, and aggregate test metrics.
- `scripts/verify.sh`: local pre-release check (build, parity, bench, stress tests, parent torture tests).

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
