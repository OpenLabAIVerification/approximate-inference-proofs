#!/bin/sh
# tools/cpu-level.sh [--check LEVEL] — which build of docs/BUILD.md this CPU can run.
#   prints  avx512    if the CPU has AVX-512 F/BW/CD/DQ/VL, VPCLMULQDQ and PCLMULQDQ (the optional
#                     x86-64-v4 build, section 3: Intel Xeon since Ice Lake, AMD EPYC since Zen 4)
#           portable  if it has x86-64-v3 and PCLMULQDQ (the default build)
#           none      otherwise (exit 1)
#   --check LEVEL  exit 0 if this CPU can run LEVEL (avx512 or portable), 1 if not.
# Reads the flags of /proc/cpuinfo's first processor (Linux names LZCNT "abm"). The proof bytes
# are the same in every build; this only picks the faster build that runs here, e.g.
#   if tools/cpu-level.sh --check avx512; then BIN=target/avx512/release; else BIN=target/release; fi
set -eu
flags=" $(grep -m1 '^flags' /proc/cpuinfo | cut -d: -f2) "
has() { for f in "$@"; do case "$flags" in *" $f "*) ;; *) return 1;; esac; done; }
level=none
if has avx2 bmi1 bmi2 fma f16c abm movbe xsave pclmulqdq popcnt sse4_2 ssse3; then
  level=portable
  if has avx512f avx512bw avx512cd avx512dq avx512vl vpclmulqdq; then level=avx512; fi
fi
if [ "${1:-}" = --check ]; then
  case "${2:?--check needs avx512 or portable}:$level" in
    portable:portable|portable:avx512|avx512:avx512) exit 0;;
    *) exit 1;;
  esac
fi
echo "$level"
[ "$level" != none ]
