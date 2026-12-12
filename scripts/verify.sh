#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_BIN="$ROOT_DIR/models/hoard_triage.bin"
FIXTURES="$ROOT_DIR/models/parity_fixtures.json"

echo "-- building hoard-triage (release)"
cargo build --release --manifest-path "$ROOT_DIR/rust/Cargo.toml"

BIN="$ROOT_DIR/rust/target/release/hoard-triage"
if [ -f "${BIN}.exe" ]; then
  BIN="${BIN}.exe"
fi
export HOARD_TRIAGE_BIN="$BIN"

echo ""
echo "-- checking python/rust parity"
"$BIN" parity "$FIXTURES"

echo ""
echo "-- running benchmark"
"$BIN" bench

echo ""
echo "-- running stress tests"
python3 "$ROOT_DIR/python/stress_test.py"

echo ""
echo "-- running parent-path safety tests"
python3 "$ROOT_DIR/python/parent_torture_test.py"

echo ""
echo "-- model artifact checksum"
if command -v sha256sum >/dev/null 2>&1; then
  (cd "$ROOT_DIR/models" && sha256sum hoard_triage.bin)
elif command -v shasum >/dev/null 2>&1; then
  (cd "$ROOT_DIR/models" && shasum -a 256 hoard_triage.bin)
fi
echo "OK: all checks passed"
