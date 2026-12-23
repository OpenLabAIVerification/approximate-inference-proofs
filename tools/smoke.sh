#!/usr/bin/env bash
# tools/smoke.sh RELEASE WORK — the 1 + 1 smoke test of docs/BUILD.md, end to end: GPT-2 on the
# one-token prompt [796], the one-token reply [198], proved and verified with the settings of
# docs/PROTOCOL.md §0.4 (F_x = 47, the packed attention form, margin threshold T = 2^-23, the lean
# prover reading the compact matrix files). docs/BUILD.md section 5 has its time, disk and memory.
#
#   RELEASE  a directory with the GPT-2 release files of openai-community/gpt2 at revision
#            607a30d783dfa663caf39e06633721c8d4cfcd7e (the converter checks all seven sha256s)
#   WORK     a new directory for everything this test writes
#
# Environment (all optional):
#   BIN        the release binaries (default: <repo>/target/release, or $CARGO_TARGET_DIR/release)
#   PYTHON     the Python of docs/BUILD.md's venv (default: python3 on PATH)
#   CONVERTER  the pinned conversion script (default: tools/convert_gpt2.py)
#   RAYON_NUM_THREADS  as usual; the proof bytes do not depend on it
#
# Prints one line per step and, at the end, the proof's md5 against the expected one. Exit 0 only if
# the proof is accepted and its md5 and the weight commitment cm are the expected ones.
set -euo pipefail

EXPECT_CM="9f51bf43ac37445e3a86b9a5209f3a95274463ed0b46232eaa0ff3573497bd6e"
EXPECT_PROOF_MD5="b9e442d40fc073fdca615abdb3cd5546"
EXPECT_STATEMENT_MD5="ae222dbf8f43e6d2f5be4bf76c4f43a3"

RELEASE="${1:?usage: tools/smoke.sh RELEASE WORK}"
WORK="${2:?usage: tools/smoke.sh RELEASE WORK}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BIN:-${CARGO_TARGET_DIR:-$REPO/target}/release}"
PYTHON="${PYTHON:-python3}"
# Step 3 changes directory, so a path must be absolute. The link of a venv is kept, not resolved.
case "$PYTHON" in */*) PYTHON="$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")" ;; esac
CONVERTER="${CONVERTER:-$REPO/tools/convert_gpt2.py}"
[ -n "${CONVERTER:-}" ] && [ -f "$CONVERTER" ] || { echo "smoke: no conversion script (set CONVERTER)" >&2; exit 2; }
for b in theta-commit ni-v2-shape ni-v2-witness ni-prove ni-verify; do
  [ -x "$BIN/$b" ] || { echo "smoke: $BIN/$b is missing: build first (docs/BUILD.md)" >&2; exit 2; }
done
[ -e "$WORK" ] && { echo "smoke: $WORK exists; give a new directory" >&2; exit 2; }
RELEASE="$(cd "$RELEASE" && pwd)"
mkdir -p "$WORK"/{onnx,export,logs}
WORK="$(cd "$WORK" && pwd)"
L="$WORK/logs"
step() { printf '%-9s %s\n' "$1" "$2"; }
t0=$(date +%s)

# 1. The ONNX graph, from the release by the pinned conversion (it checks the release's digests).
"$PYTHON" "$CONVERTER" make 1 --out "$WORK/onnx/gpt2-v6-1x1.onnx" --release "$RELEASE" >"$L/convert.out" 2>"$L/convert.err"
step convert "$WORK/onnx/gpt2-v6-1x1.onnx md5 $(md5sum <"$WORK/onnx/gpt2-v6-1x1.onnx" | cut -c1-32)"

# 2. The weight store and its commitment cm.
"$BIN/theta-commit" --safetensors "$RELEASE/model.safetensors" --f-theta 32 --b-theta 38 --split 6/10 \
  --out "$WORK/theta" >"$L/theta.out" 2>"$L/theta.err"
CM="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["cm"])' "$WORK/theta/cm.json")"
step theta "cm $CM"

# 3. The compiler: the instance for prompt [796] and one reply token, F_x = 47, the flags of docs/PROTOCOL.md §0.4.
"$PYTHON" -c 'import numpy as np, sys; np.save(sys.argv[1], np.array([[796, 198]], dtype=np.int64))' "$WORK/export/input.npy"
(cd "$REPO/circuit" && PYTHONDONTWRITEBYTECODE=1 "$PYTHON" -m script.serialize gpt2-v6-1x1 --protocol-v2 \
  --out "$WORK/export" --onnx "$WORK/onnx/gpt2-v6-1x1.onnx" --theta-store "$WORK/theta" \
  --input-npy "$WORK/export/input.npy" --forms tril --f-x 47 --margin-t 47:2^-23 --packed-tril) \
  >"$L/compile.out" 2>"$L/compile.err"
rm -rf "$WORK/export/stage"
step compile "$WORK/export/F47"

# 4. The compact matrix files and the shape record.
"$BIN/ni-v2-shape" --instance "$WORK/export/F47" --out "$WORK/shape" >"$L/shape.out" 2>"$L/shape.err"
step shape "record_sha256 $("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["record_sha256"])' "$WORK/shape/shape.json")"

# 5. The executor: the witness for the reply [198] (refused if 198 is not the committed argmax).
"$BIN/ni-v2-witness" --exec "$WORK/export/exec" --out "$WORK/export/F47" --reply 198 >"$L/witness.out" 2>"$L/witness.err"
step witness "$(tail -1 "$L/witness.out" | cut -c1-120)"

# 6. Prove (protocol v2 and the lean prover, both the defaults; matrices streamed from the compact
# files) and verify.
"$BIN/ni-prove" --data-dir "$WORK/export" --model F47 --out "$WORK/proof" \
  --matrices stream --shape "$WORK/shape" >"$L/prove.out" 2>"$L/prove.err"
step prove "$WORK/proof/proof.bin ($(stat -c %s "$WORK/proof/proof.bin") B)"
set +e
"$BIN/ni-verify" --data-dir "$WORK/export" --model F47 --in "$WORK/proof" \
  --matrices stream --shape "$WORK/shape" >"$L/verify.out" 2>"$L/verify.err"
rc=$?
set -e
VERDICT="$("$PYTHON" -c 'import json,sys; print([json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")][-1].get("verdict"))' "$L/verify.out" 2>/dev/null || echo none)"
step verify "$VERDICT (exit $rc)"

PM="$(md5sum <"$WORK/proof/proof.bin" | cut -c1-32)"
SM="$(md5sum <"$WORK/proof/statement.bin" | cut -c1-32)"
ok=1
[ "$CM" = "$EXPECT_CM" ] || { echo "smoke: cm $CM, expected $EXPECT_CM" >&2; ok=0; }
[ "$PM" = "$EXPECT_PROOF_MD5" ] || { echo "smoke: proof.bin md5 $PM, expected $EXPECT_PROOF_MD5" >&2; ok=0; }
[ "$SM" = "$EXPECT_STATEMENT_MD5" ] || { echo "smoke: statement.bin md5 $SM, expected $EXPECT_STATEMENT_MD5" >&2; ok=0; }
[ "$VERDICT" = accept ] && [ $rc = 0 ] || { echo "smoke: the verifier did not accept (see $L/verify.out, verify.err)" >&2; ok=0; }
echo "proof.bin md5 $PM (expected $EXPECT_PROOF_MD5), statement.bin md5 $SM, $(( $(date +%s) - t0 )) s"
if [ $ok = 1 ]; then echo "SMOKE PASSED"; else echo "SMOKE FAILED"; exit 1; fi
