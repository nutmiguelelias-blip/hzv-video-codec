#!/usr/bin/env sh
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT:-$ROOT/build}"
ZIG="${ZIG:-zig}"
mkdir -p "$OUT"

CFLAGS="-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -DHZ_NO_THREADS"
SRCS="$ROOT/src/hz_common.c $ROOT/cli/hz_main.c"
DEFS=""

if [ -f "$ROOT/include/hza.h" ]; then
  HAS_HZA=0
  for f in "$ROOT"/src/hza_*.c; do
    if [ -f "$f" ]; then SRCS="$SRCS $f"; HAS_HZA=1; fi
  done
  [ "$HAS_HZA" = "1" ] && DEFS="$DEFS -DHZ_HAVE_HZA -DHZV_ENABLE_HZA"
fi

if [ -f "$ROOT/include/hzv.h" ]; then
  HAS_HZV=0
  for f in "$ROOT"/src/hzv_*.c; do
    if [ -f "$f" ]; then SRCS="$SRCS $f"; HAS_HZV=1; fi
  done
  [ "$HAS_HZV" = "1" ] && DEFS="$DEFS -DHZ_HAVE_HZV"
fi

# shellcheck disable=SC2086
"$ZIG" cc -target wasm32-wasi $CFLAGS $DEFS -I"$ROOT/include" $SRCS -lm -o "$OUT/hz-wasm32-wasi.wasm"
echo "Built $OUT/hz-wasm32-wasi.wasm"
