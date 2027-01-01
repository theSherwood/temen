#!/usr/bin/env bash
# Build `linux_rv64.temen` — the personality-agnostic RV64GC Linux reactor guest (#3549):
#   rustc -Zbuild-std=core,alloc --emit=llvm-ir -> llvm-link -> opt -> temen-llvm-translate
#   --binary --host-page 65536 --keep main,tick -> prep_temen.
# Invoked by `ONLY=linux_rv64 bash scripts/rebuild-assets.sh`.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
GUEST="$HERE/guest"
CACHE="${TEMEN_LINUX_RV64_CACHE:-/tmp/temen_linux_rv64_cache}"
TRIPLE="x86_64-unknown-linux-gnu"
mkdir -p "$CACHE"

# Prefer rustc's bundled llvm-link/opt so LLVM bitcode versions always match.
SYSROOT="$(rustc --print sysroot)"
LLVM_TOOLS_DIR="$SYSROOT/lib/rustlib/$TRIPLE/bin"
if [ -x "$LLVM_TOOLS_DIR/llvm-link" ]; then
  LINK="${LLVM_LINK:-$LLVM_TOOLS_DIR/llvm-link}"
else
  LINK="${LLVM_LINK:-llvm-link}"
fi
if [ -x "$LLVM_TOOLS_DIR/opt" ]; then
  OPT="${LLVM_OPT:-$LLVM_TOOLS_DIR/opt}"
else
  OPT="${LLVM_OPT:-opt}"
fi

echo "[1/4] build-std=core,alloc (linux-rv64-guest + temen-rv64) ..."
(
  cd "$GUEST" && \
  RUSTFLAGS='--emit=llvm-ir -Zunstable-options -Cpanic=immediate-abort' \
  CARGO_TARGET_DIR="$CACHE/target" \
  RUSTC_BOOTSTRAP=1 \
  cargo build --release -Zbuild-std=core,alloc --target "$TRIPLE" --ignore-rust-version
)

DEPS="$CACHE/target/$TRIPLE/release/deps"
mapfile -t LLS < <(ls "$DEPS"/*.ll | grep -v '/panic_unwind')
[ "${#LLS[@]}" -gt 0 ] || { echo "no .ll emitted" >&2; exit 1; }

echo "[2/4] llvm-link + opt (internalize,globaldce) ..."
"$LINK" -S "${LLS[@]}" -o "$CACHE/linux_rv64.linked.ll"
perl -0pi -e 's{^declare (void \@\S*__rust_no_alloc_shim_is_unstable\S*\(\))([^\n]*)$}
               {define $1$2 {\n  ret void\n}}gm' "$CACHE/linux_rv64.linked.ll"
"$OPT" -S -passes=internalize,globaldce \
  -internalize-public-api-list=main,tick,__temen_iface__fs \
  "$CACHE/linux_rv64.linked.ll" -o "$CACHE/linux_rv64.legal.ll"

echo "[2a/4] stub audit ..."
ONRAMP='^(read|write|bcmp|memcmp|memcpy|memmove|memset|malloc|calloc|realloc|free|__vm_[a-z_0-9]+|__temen_[a-z_0-9]+)$'
UNRESOLVED=0
while read -r sym; do
  [ -z "$sym" ] && continue
  case "$sym" in llvm.*) continue;; esac
  if ! [[ "$sym" =~ $ONRAMP ]]; then
    echo "  UNHANDLED extern: $sym" >&2
    UNRESOLVED=1
  fi
done < <(grep -E '^declare ' "$CACHE/linux_rv64.legal.ll" | grep -oE '@"?[A-Za-z0-9_.$]+' | tr -d '@"' | sort -u)
[ "$UNRESOLVED" -eq 0 ] || { echo "stub audit failed" >&2; exit 1; }

echo "[3/4] temen-llvm-translate --binary --host-page 65536 --keep main,tick ..."
TR="$REPO/crates/temen-llvm/target/release/temen-llvm-translate"
[ -x "$TR" ] || cargo build --release --bin temen-llvm-translate --manifest-path "$REPO/crates/temen-llvm/Cargo.toml"
"$TR" "$CACHE/linux_rv64.legal.ll" -o "$CACHE/linux_rv64_raw.temen" \
  --binary --host-page 65536 --null-guard --keep main,tick

echo "[4/4] prep_temen (decode/verify/bytecode-compile) ..."
cargo run --release -p temen-run --example prep_temen -- \
  "$CACHE/linux_rv64_raw.temen" "$CACHE/linux_rv64.temen"

echo "done: $CACHE/linux_rv64.temen ($(wc -c < "$CACHE/linux_rv64.temen") bytes)"
