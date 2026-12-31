# hoard-ai

Lightweight, pure-Rust AI models for [Hoard](https://github.com/rleeon/hoard):

1. **Save-path triage (`models/hoard_triage.bin`)**: classifies candidate save folders into `TRACK`, `REVIEW`, or `REJECT`, plus a learned `DESCEND` head for adaptive directory exploration.
2. **Game executable detection (`models/hoard_proc.bin`)**: classifies live processes into `GAME`, `UNCERTAIN`, or `NON_GAME` using process name, path zone, parent process, and cached level-1 binary directory signals (never reading memory, command line, or environment).
3. **Adaptive compression selector (`models/hoard_compress.bin`)**: cold-start tabular policy over a 3x4 KiB multi-window byte probe paired with bounded local recipe memory (zero server changes).
4. **Save writer (`models/hoard_writer.bin`)**: answers whether a given program is the one that writes a given save folder, from the program's path, its catalogue title and the folder's path alone (no file is opened). A game that happens to be open while another game's folder changes does not get tied to it.

The first three models share one zero-ML-dependency pure-Rust flat decision-tree engine (`rust/src/core.rs`), occupy under 160 KB combined in RAM, and run in microseconds on CPU. The save writer is 62 KB in the same tree format; it goes with the executable detection model, and its evaluator lives in Hoard (`crates/hoard-agent/src/ai/writer`).

## Layout

- `core/`: shared Python FNV-1a hashing, quantized `i8` linear layer, 12-byte `FlatNode` serializer/evaluator, Platt calibration, and conformal thresholds.
- `saves/`: save-path triage feature extractor, dataset builder, trainer, stress suite, and 102-case anti-parent torture suite.
- `executables/`: game process/executable feature extractor, trainer, adversarial stress suite, and live `/proc` audit.
- `compression/`: single-pass 3x4 KiB probe, cold-start trainer, local recipe memory, and head-to-head `zstd` / `hoard-deflate` benchmark.
- `writer/`: program and folder pair features, and the trainer, which builds its pairs from the public [Ludusavi manifest](https://github.com/mtkennerly/ludusavi-manifest).
- `bridge/`: unified bounded local memory and bidirectional Saves <-> Executables handshake tests.
- `rust/`: pure-Rust unified evaluator for the first three models, shared local memory, and CLI (`hoard-triage`).
- `colab/`: Google Colab training notebook.
- `models/`: prebuilt binaries (`hoard_triage.bin`, `hoard_proc.bin`, `hoard_compress.bin`, `hoard_writer.bin`), 1:1 Python/Rust parity fixtures, and aggregate metrics.
- `scripts/verify.sh`: local pre-release verification across the first three models.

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

Retrain the last head of the saves model on real folders, with the layer that reads file names (the same bytes every time from the same data; the data is private and stays out of the repository):

```sh
.venv/bin/python saves/train_names.py base.bin models/hoard_triage.bin --build 202612302 --data DIR
.venv/bin/python saves/refresh_fixtures.py models/hoard_triage.bin models/parity_fixtures.json
```

A saves model also carries rules: where to look, what to skip, what to ask about, from what score. Change them without training again:

```sh
.venv/bin/python saves/rules.py show models/hoard_triage.bin
.venv/bin/python saves/rules.py put models/hoard_triage.bin rules.json new.bin --build 202701151
```

Retrain the save writer (a few seconds, same binary every time from the same manifest):

```sh
.venv/bin/python writer/train.py --manifest manifest.yaml
```

On Windows:

```powershell
.\run-windows.ps1
```

## Releases

Pushes to `main` do not run CI. Run `./scripts/verify.sh` locally, commit the updated `models/hoard_triage.bin`, and push a `v*` tag to trigger `.github/workflows/release.yml`, which verifies the committed binary and drafts a GitHub release with `hoard_triage.bin`, its SHA-256 checksum, and `metrics.json`.

`models/hoard_triage.bin` is the model for the newest Hoard. `models/s<schema>/` keeps the one for Hoards that cannot read its format: the channel holds one per schema, and each Hoard takes its own. A build is a date and the turn of that day (`202612302`), so the later one is the larger number; `scripts/channel.py` refuses anything else, and one older than what is out unless told `--back`.
