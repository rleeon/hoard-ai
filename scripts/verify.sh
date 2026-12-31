#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# The model in models/ goes inside the tool. The ones in models/s<schema>/ are for Hoards
# that cannot read its format, and have to pass everything just the same.
OLDER=("$ROOT_DIR"/models/s[0-9]*/hoard_triage.bin)

PYTHON="python3"
if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
  PYTHON="$ROOT_DIR/.venv/bin/python"
fi

echo "-- building hoard-triage (release)"
cargo build --release --manifest-path "$ROOT_DIR/rust/Cargo.toml"

BIN="$ROOT_DIR/rust/target/release/hoard-triage"
if [ -f "${BIN}.exe" ]; then
  BIN="${BIN}.exe"
fi
export HOARD_TRIAGE_BIN="$BIN"

echo ""
echo "-- checking python/rust parity"
for model in "$ROOT_DIR/models/hoard_triage.bin" "${OLDER[@]}"; do
  "$BIN" parity "$(dirname "$model")/parity_fixtures.json" --model "$model"
done

echo ""
echo "-- running benchmark"
"$BIN" bench

if [ -f "$ROOT_DIR/models/hoard_compress.bin" ] && [ -f "$ROOT_DIR/models/compress_parity_fixtures.json" ]; then
  echo ""
  echo "-- checking AI #3 (compression) python/rust parity and benchmark"
  "$BIN" compress-parity "$ROOT_DIR/models/compress_parity_fixtures.json"
  "$BIN" compress-bench
fi

echo ""
echo "-- running the publishing checks"
"$PYTHON" "$ROOT_DIR/scripts/channel_test.py"

for model in "$ROOT_DIR/models/hoard_triage.bin" "${OLDER[@]}"; do
  export HOARD_TRIAGE_MODEL="$model" HOARD_AI_MODEL_DIR="$(dirname "$model")"
  echo ""
  echo "== ${model#"$ROOT_DIR"/}"

  echo ""
  echo "-- running stress tests"
  "$PYTHON" "$ROOT_DIR/saves/stress_test.py"

  echo ""
  echo "-- running parent-path safety tests"
  "$PYTHON" "$ROOT_DIR/saves/parent_torture_test.py"

  echo ""
  echo "-- running architectural and behavioral invariants"
  "$PYTHON" "$ROOT_DIR/saves/invariants_test.py"

  echo ""
  echo "-- running train-serve alignment and budget audit"
  "$PYTHON" "$ROOT_DIR/saves/audit_train_serve.py"

  echo ""
  echo "-- running full synthetic PC end-to-end tests (Windows + Linux + macOS)"
  "$PYTHON" "$ROOT_DIR/saves/synthetic_pc_test.py"

  echo ""
  echo "-- running cloud-to-local N-to-M route matcher tests"
  "$PYTHON" "$ROOT_DIR/saves/cloud_match_test.py"
done
unset HOARD_TRIAGE_MODEL HOARD_AI_MODEL_DIR

echo ""
echo "-- running release health-check alarm gate"
HEALTH_ARGS=()
if [ "${1:-}" = "--live" ]; then
  HEALTH_ARGS+=(--explore-live)
fi
"$PYTHON" "$ROOT_DIR/saves/shadow_health_check.py" "${HEALTH_ARGS[@]}"

if [ -f "$ROOT_DIR/models/hoard_proc.bin" ] && [ -f "$ROOT_DIR/bridge/test_dialogue.py" ]; then
  echo ""
  echo "-- running saves <-> executables bridge dialogue tests"
  "$PYTHON" "$ROOT_DIR/bridge/test_dialogue.py"
fi

echo ""
echo "-- model artifact checksums"
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$ROOT_DIR/models" && sha256sum hoard_*.bin)
elif command -v shasum >/dev/null 2>&1; then
  (cd "$ROOT_DIR/models" && shasum -a 256 hoard_*.bin)
fi
echo "OK: all checks passed"
