#!/usr/bin/env bash
# Run the AArch64 unit tests (and optional end-to-end CLI parity) under qemu.
#
# Usage:
#   tests/test_qemu.sh                                  # unit tests only
#   AF3_MODEL=/path/model.af3 tests/test_qemu.sh        # + greedy CLI parity vs native x86 build
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "== building aarch64 =="
make aarch64 -j"$(nproc)" >/dev/null

echo "== unit tests under qemu-aarch64-static =="
qemu-aarch64-static build/aarch64/bin/armlfm-test | tail -3

if [ -n "${AF3_MODEL:-}" ]; then
  echo "== greedy CLI parity: native x86 scalar vs aarch64 NEON (qemu) =="
  FX="$ROOT/tests/fixtures/prompt_short.txt"
  NATIVE="build/native/bin/armlfm-cli"
  if [ ! -x "$NATIVE" ]; then
    echo "native CLI not built; run 'make native' first" >&2
    exit 1
  fi
  "$NATIVE" -m "$AF3_MODEL" -f "$FX" -n "${N:-32}" -t 4 --temp 0 --repeat-penalty 1.0 --no-warmup 2>/dev/null > /tmp/armlfm_native.txt
  qemu-aarch64-static build/aarch64/bin/armlfm-cli -m "$AF3_MODEL" -f "$FX" -n "${N:-32}" -t 2 --temp 0 --repeat-penalty 1.0 --no-warmup 2>/dev/null > /tmp/armlfm_qemu.txt
  if diff -q /tmp/armlfm_native.txt /tmp/armlfm_qemu.txt >/dev/null; then
    echo "PASS: aarch64 NEON output matches x86 scalar output"
  else
    echo "FAIL: outputs differ"
    diff /tmp/armlfm_native.txt /tmp/armlfm_qemu.txt | head -5
    exit 1
  fi
fi
