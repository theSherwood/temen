#!/usr/bin/env bash
# Rebuild **every committed `.temen` playground/self-host asset** in one pass — the single entry point
# for the "a wire-format / encoder / IR change invalidated the prebuilt binary assets" chore (which
# recurs on every such change: the committed modules decode as `BadOpcode` under the new format and
# their asset-gate tests — leng_selfhost_asset, browser/tests/nimony.rs, and the
# real-browser play cards — go red until regenerated).
#
# This orchestrates the existing per-asset builders (it does NOT reimplement them) and, crucially,
# wires up the toolchain env each one expects — the tribal knowledge that otherwise gets rediscovered
# by hand every time: NIMONY_BIN / NIM_BIN for the nimony steps (what scripts/ci/provision-nimony.sh
# exports), reusing the vendored `nimony/bin` when present and a real Nim toolchain dir over a bare
# `nim` shim.
#
# Every step is **fail-soft**: a missing toolchain SKIPs that asset (matching each builder's own
# contract) so a partial environment still rebuilds what it can. Each rebuilt module is re-validated
# (decode → verify → bytecode-compile) via `prep_temen`. A final summary lists ✓ / SKIP / ✗.
#
#   Usage:  bash scripts/rebuild-assets.sh              # rebuild everything the toolchain allows
#           ONLY=leng,nim_card bash scripts/...         # rebuild a subset (comma-separated step names)
#   Steps:  leng chibicc pg_libc pg_heap libtemen_alloc libtemen_gc coop_grow onramp shell coreutils forth
#           fixtures uxn linux_rv64 nim_card lua_snapshot
#
# Toolchains, per step: leng needs rustc (+rust-src) & llvm; chibicc/onramp/pg_heap/libtemen_alloc/libtemen_gc/fixtures need
# clang & llvm-link (onramp also fetches QuickJS/SQLite/Lua sources — skipped offline); shell and
# fixtures need the in-tree chibicc; nim_card needs the nimony toolchain (Nim + nimony/bin, as
# scripts/ci/provision-nimony.sh builds it).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
cd "$REPO"

ONLY="${ONLY:-}"
want() { [ -z "$ONLY" ] || [[ ",$ONLY," == *",$1,"* ]]; }
declare -a RESULTS=()
note() { RESULTS+=("$1"); echo "  >> $1"; }

# --- toolchain env: the setup each nimony step assumes (see the header) ------------------------------
# Prefer a real Nim toolchain dir (its `lib/` beside `bin/`) over a bare `nim` shim.
pick_nim() {
  local c
  for c in \
    "$(command -v nim 2>/dev/null)" \
    "$REPO"/.nimtool/*/bin/nim \
    /root/.choosenim/toolchains/*/bin/nim \
    "$HOME"/.choosenim/toolchains/*/bin/nim; do
    [ -x "$c" ] || continue
    [ -f "$(dirname "$c")/../lib/nimbase.h" ] || continue
    echo "$c"; return 0
  done
  return 1
}
NIM_EXE="$(pick_nim || true)"
if [ -n "$NIM_EXE" ]; then
  export PATH="$(dirname "$NIM_EXE"):$PATH"
  export NIM_BIN="$(dirname "$NIM_EXE")"
fi
if [ -x "$REPO/nimony/bin/nimony" ]; then
  export PATH="$REPO/nimony/bin:$PATH"
  export NIMONY_BIN="$REPO/nimony/bin"
fi

# --- shared build products --------------------------------------------------------------------------
# Every step but nim_card uses the translator or prep_temen. The builders build the translator only
# when it is missing, so it is built fresh here, unless nim_card is all this run rebuilds (#2442).
if [ "$ONLY" != nim_card ]; then
  echo "=== building temen-llvm-translate + prep_temen (shared by every step but nim_card) ==="
  ( cd "$REPO/crates/temen-llvm" && cargo build --release --bin temen-llvm-translate ) || true
  cargo build --release -p temen-run --example prep_temen || true
fi
PREP="$REPO/target/release/examples/prep_temen"

# Validate that a produced .temen decodes+verifies (prep_temen exits non-zero / panics otherwise).
# Non-powerbox child modules (stage_runner/primes/upper) trip prep_temen's powerbox assertion *after*
# a clean decode — those are validated by their own generator, so this is only used where it applies.
validate() { "$PREP" "$1" /tmp/rebuild_assets_check.temen >/dev/null 2>&1; }

# --- 1) temen-leng.temen (Rust translator; build-std → on-ramp → prep_temen) -------------------------
if want leng; then
  echo "=== [leng] crates/temen-run/demos/leng_selfhost/build_leng_temen.sh ==="
  if bash crates/temen-run/demos/leng_selfhost/build_leng_temen.sh; then
    cp "${TEMEN_LENG_CACHE:-/tmp/temen_leng_cache}/temen-leng.temen" \
       crates/temen-run/demos/leng_selfhost/temen-leng.temen
    # The playground's leng card serves a copy. Refresh it here, not only in the onramp step, so a
    # leng-only rebuild cannot leave the card on an older translator.
    cp crates/temen-run/demos/leng_selfhost/temen-leng.temen browser/web/assets/temen-leng.temen
    validate crates/temen-run/demos/leng_selfhost/temen-leng.temen \
      && note "leng ✓ (temen-leng.temen and its browser copy)" \
      || note "leng ✗ (rebuilt but failed re-validate)"
  else
    note "leng SKIP/✗ (see output above — rustc + rust-src + llvm?)"
  fi
fi

# --- 2) chibicc.temen (in-tree chibicc → clang → translate) -----------------------------------------
if want chibicc; then
  echo "=== [chibicc] crates/temen-run/demos/chibicc_selfhost/build_chibicc_temen.sh ==="
  if bash crates/temen-run/demos/chibicc_selfhost/build_chibicc_temen.sh; then
    cp "${TEMEN_CHIBICC_CACHE:-/tmp/temen_chibicc_cache}/chibicc.temen" \
       browser/web/assets/chibicc.temen
    validate browser/web/assets/chibicc.temen \
      && note "chibicc ✓" || note "chibicc ✗ (rebuilt but failed re-validate)"
  else
    note "chibicc SKIP/✗ (clang / llvm-link?)"
  fi
fi

# --- 2b) pg_libc.temeno (the prebuilt seeded-libc unit, #1392) ---------------------------------------
# Self-hosted, no toolchain: runs the *committed* chibicc.temen (step 2's output) over
# `browser/playground-include/__pg_libc.c` through the on-ramp powerbox, and encodes the emitted
# object as a linkable unit. It is doubly wire-coupled (the chibicc asset it reads, the unit it
# writes), so it must be regenerated on any IR / encoder / wire change — `browser/tests/pg_libc_asset.rs`
# is the gate. `genlibc` re-decodes what it writes (exports + debug info), so no `validate` here:
# prep_temen's powerbox assertion does not apply to a library unit.
if want pg_libc; then
  echo "=== [pg_libc] browser: cargo run --bin genlibc (chibicc.temen over __pg_libc.c) ==="
  ( cd "$REPO/browser" && cargo run --release --bin genlibc ) \
    && note "pg_libc ✓ (web/assets/pg_libc.temeno)" \
    || note "pg_libc ✗ (chibicc.temen decodable? see output above)"
fi

# --- 2b') pg_heap.temeno (the playground's C heap, #2172) & libtemen_alloc.temeno (#3271) -----------
# Both share `crates/temen-llvm/dlmalloc/temen_alloc_core.h` (Invariant 15): clang, then
# `temen-llvm-translate --link-unit --host-page 65536`. A link unit does not run alone, so no
# `validate`: `browser/tests/pg_libc_asset.rs` and `crates/temen-runtime/tests/libtemen_alloc.rs`
# decode, verify, compile, link, and run them.
build_alloc_unit() {
  local src="$1" out="$2" label="$3" inc="${4:-crates/temen-llvm/dlmalloc}"
  local t
  t="$(mktemp -d)"
  mkdir -p "$(dirname "$out")"
  if clang -O2 -g0 -fno-strict-aliasing -fno-vectorize -fno-slp-vectorize "-I$inc" \
       -emit-llvm -S "$src" -o "$t/unit.ll" \
     && crates/temen-llvm/target/release/temen-llvm-translate "$t/unit.ll" --link-unit \
       --host-page 65536 -o "$out"; then
    note "$label ✓ ($out)"
  else
    note "$label SKIP/✗ (clang / temen-llvm-translate?)"
  fi
  rm -rf "$t"
}

if want pg_heap; then
  echo "=== [pg_heap] clang + temen-llvm-translate --link-unit (browser/playground-heap/pg_heap.c) ==="
  build_alloc_unit browser/playground-heap/pg_heap.c browser/web/assets/pg_heap.temeno pg_heap
fi

if want libtemen_alloc; then
  echo "=== [libtemen_alloc] clang + temen-llvm-translate --link-unit (crates/temen-llvm/dlmalloc/libtemen_alloc.c) ==="
  build_alloc_unit crates/temen-llvm/dlmalloc/libtemen_alloc.c crates/temen-runtime/assets/libtemen_alloc.temeno libtemen_alloc
fi

if want libtemen_gc; then
  echo "=== [libtemen_gc] clang + temen-llvm-translate --link-unit (crates/temen-llvm/gc/libtemen_gc.c) ==="
  build_alloc_unit crates/temen-llvm/gc/libtemen_gc.c crates/temen-runtime/assets/libtemen_gc.temeno libtemen_gc crates/temen-llvm/gc
fi

# --- 2c) coop_grow_past_window.temen (the #1312 coop-grow JS gate's guest, generated text IR) ---------
# No toolchain: `genfixture` writes the hand-built guest `browser-coop-grow-test.mjs` runs.
if want coop_grow; then
  echo "=== [coop_grow] browser: cargo run --bin genfixture (grow_past_window) ==="
  F=browser/tests/fixtures/coop_grow_past_window.temen
  ( cd "$REPO/browser" && cargo run --release --bin genfixture -- "$REPO/$F" grow_past_window ) \
    && validate "$F" \
    && note "coop_grow ✓ ($F)" \
    || note "coop_grow ✗ (see output above)"
fi

# --- 3) on-ramp C guests + qjs (build-onramp-assets.mjs; also copies temen-leng into web/assets) -----
if want onramp; then
  echo "=== [onramp] browser/build-onramp-assets.mjs (clang C guests; QuickJS/SQLite/Lua fetched) ==="
  ( cd "$REPO/browser" && env -u ONLY node build-onramp-assets.mjs ) \
    && note "onramp ✓ (hello_c/gradient/bounce/life/mandelzoom + qjs where sources fetched)" \
    || note "onramp partial/✗ (needs clang; network fetches skip offline)"
fi

# --- 4) shell fixtures (chibicc → POSIX; the canonical #[ignore] generator) --------------------------
if want shell; then
  echo "=== [shell] cargo test -p temen --test c_shell -- --ignored gen_browser_shell_fixture ==="
  cargo test -p temen --test c_shell -- --ignored --exact gen_browser_shell_fixture \
    && note "shell ✓ (shell/stage_runner/primes/upper fixtures)" \
    || note "shell ✗ (in-tree chibicc?)"
fi

# --- 4a) bin_*.temen (the 28 repo-owned coreutils bash runs from /bin — #1080 slice 2) ---------------
# Same toolchain as the shell fixtures (in-tree chibicc, no external deps); `browser/tests/bash.rs`
# and `browser/build-bash-assets.mjs` read them from `browser/tests/fixtures/`.
if want coreutils; then
  echo "=== [coreutils] cargo test -p temen --test c_shell -- --ignored gen_browser_bash_coreutils ==="
  cargo test -p temen --test c_shell -- --ignored --exact gen_browser_bash_coreutils \
    && note "coreutils ✓ (browser/tests/fixtures/bin_*.temen)" \
    || note "coreutils ✗ (in-tree chibicc?)"
fi

# --- 4b) forth.temen (the sectorforth-class Forth kernel, hand-written text IR — issue #1214) ----------
# No toolchain at all: `prep_temen` parses the `.temt`, verifies, bytecode-compiles, and writes the binary.
if want forth; then
  echo "=== [forth] prep_temen crates/temen-run/demos/forth/forth.temt → browser/web/assets/forth.temen ==="
  "$PREP" crates/temen-run/demos/forth/forth.temt browser/web/assets/forth.temen >/dev/null \
    && validate browser/web/assets/forth.temen \
    && note "forth ✓ (forth.temen)" \
    || note "forth ✗ (prep_temen failed on forth.temt?)"
fi

# --- 4b') browser/tests/fixtures: the display/reactor/onramp guests and the setjmp witness ---------
# The browser crate's tests decode these straight from the tree (display.rs, reactor*.rs, onramp.rs,
# coop_tierup_driver.rs, setjmp.rs). The C guests are built as the playground's on-ramp assets are
# (build-onramp-assets.mjs): clang to bitcode, translated for the 64 KiB wasm page, the NULL guard
# unconditional (#1094). The setjmp witness has its own #[ignore]d generator (chibicc).
if want fixtures; then
  echo "=== [fixtures] clang + temen-llvm-translate → browser/tests/fixtures; gen_browser_setjmp_fixture ==="
  T="$(mktemp -d)"
  TR="$REPO/crates/temen-llvm/target/release/temen-llvm-translate"
  FAILED=""
  # Each guest with the exports its host looks up (#2790): a program its `main`, a reactor `tick`.
  for g in gradient:display/gradient.c:main fsread:display/fsread.c:main,tick \
           bounce:display/bounce.c:main,tick life:display/life.c:main,tick \
           mandelzoom:display/mandelzoom.c:main,tick hello_onramp:hello.c:main; do
    IFS=: read -r name src keep <<< "$g"
    F="browser/tests/fixtures/$name.temen"
    clang -O2 -emit-llvm -c -fno-vectorize -fno-slp-vectorize "crates/temen-run/demos/$src" \
        -o "$T/$name.bc" \
      && "$TR" "$T/$name.bc" -o "$F" --host-page 65536 --keep "$keep" \
      && validate "$F" || FAILED="$FAILED $name"
  done
  cargo test -p temen --test c_frontend -- --ignored --exact gen_browser_setjmp_fixture \
    || FAILED="$FAILED setjmp_copy"
  [ -z "$FAILED" ] && note "fixtures ✓ (browser/tests/fixtures: the display demos, hello_onramp, setjmp_copy)" \
    || note "fixtures ✗ (failed:$FAILED — clang / temen-llvm-translate / chibicc?)"
  rm -rf "$T"
fi

# --- 4c) uxn.temen + uxn_demo.rom (crates/temen-run/demos/uxn: cc for the assembler, clang → translate) ---
if want uxn; then
  echo "=== [uxn] crates/temen-run/demos/uxn/build.sh → browser/web/assets/{uxn.temen,uxn_demo.rom} ==="
  UXN_OUT="${TEMEN_UXN_CACHE:-/tmp/temen_uxn_cache}"
  if sh crates/temen-run/demos/uxn/build.sh "$UXN_OUT"; then
    cp "$UXN_OUT/uxn.temen" browser/web/assets/uxn.temen
    cp "$UXN_OUT/uxn_demo.rom" browser/web/assets/uxn_demo.rom
    validate browser/web/assets/uxn.temen \
      && note "uxn ✓ (uxn.temen + uxn_demo.rom)" || note "uxn ✗ (rebuilt but failed re-validate)"
  else
    note "uxn SKIP/✗ (cc / clang / translator?)"
  fi
fi

# --- 4d) linux_rv64.temen (crates/temen-run/demos/linux_rv64: Rust build-std → translate, #3549) ---
if want linux_rv64; then
  echo "=== [linux_rv64] crates/temen-run/demos/linux_rv64/build.sh → browser/web/assets/linux_rv64.temen ==="
  RV64_OUT="${TEMEN_LINUX_RV64_CACHE:-/tmp/temen_linux_rv64_cache}"
  if TEMEN_LINUX_RV64_CACHE="$RV64_OUT" bash crates/temen-run/demos/linux_rv64/build.sh; then
    cp "$RV64_OUT/linux_rv64.temen" browser/web/assets/linux_rv64.temen
    validate browser/web/assets/linux_rv64.temen \
      && note "linux_rv64 ✓ (linux_rv64.temen)" || note "linux_rv64 ✗ (rebuilt but failed re-validate)"
  else
    note "linux_rv64 SKIP/✗ (rustc + rust-src + llvm-link + translator?)"
  fi
fi

# --- 6) nimony.blob.gz (the nim card's toolchain, #958): nimony's own tools, each built by nimony with
# no C compiler (scripts/nim-toolchain.sh — the self-hosted lane's), with nimony's library and that
# library prebuilt. temen-run's `nim_card_bundle` builds the program below with them at `/nim`, where
# the card builds, in-guest on the JIT with one guest CPU, so the pack comes out the same from every
# build of the same inputs (#2442). It writes what the build ran with plus the library pack it left.
# Nothing in the blob is wire-coupled but the tools, and all of it is rebuilt together, so the pack
# always matches them. -----
if want nim_card; then
  echo "=== [nim_card] scripts/nim-toolchain.sh + nim_card_bundle → web/assets/nimony.blob.gz ==="
  T="$(mktemp -d)"
  mkdir -p "$T/card"
  # The library a playground program reaches for, compiled once so a build compiles only its own
  # modules; the `const` makes compile-time evaluation build its helper too. `std/macros` brings the
  # plugins its grammar declares (parsegen, regex), which the pack carries built, so a program's
  # macro builds only its own plugin, in the program's cache (#2049). `std/json` costs the pack
  # 0.45 MB gzipped and saves a json program two-thirds of its build (#2070). `rawthreads`, `osproc`
  # and `cmdline` are what the card's Threads and Processes programs import (#2374). `parfor`'s `||`
  # is a plugin (`std/deps/parfor`): the prelude's parallel for makes the build compile it, so the
  # pack carries it built, and a parallel-for program builds in seconds (#2375). It is built as
  # `prog.nim`, the program the card builds, so the pack carries that program's options memo
  # (`nimcache/t/<main>/config.nif`, nim-lang/nimony#2616): a card build that found none would rerun
  # its whole backend stage, every module of the library lowered again.
  cat >"$T/card/prog.nim" <<'NIM'
import std/[syncio, strutils, sequtils, tables, sets, hashes, algorithm, math, options, deques,
  parseutils, bitops, intsets, macros, json, rawthreads, osproc, cmdline, parfor]

proc prelude(s: string): int = s.len
const atCompileTime = prelude("prebuilt")

proc squares(n: int): int =
  var s = newSeq[int](n)
  for i in `||<`(0, n, workload = CpuBound):
    s[i] = i * i
  result = 0
  for x in s: result += x

echo "prelude ", atCompileTime, " ", squares(4)
NIM
  # The card's tree is nimony's library and nimony's own sources, which the library imports: `std/json`
  # imports `src/lib`, `std/macros` reaches the nifler2 grammar, and a plugin's build puts `src/lib`
  # and `src/nimony/lib` on its path (#2033). All of `src/` (+1.4 MB gzipped), not a list of what those
  # imports reach today, which drifts whenever upstream's does. browser/tests/nimony.rs checks the
  # library's relative imports resolve.
  if [ -n "${NIMONY_BIN:-}" ] && [ -n "${NIM_BIN:-}" ] && bash scripts/nim-toolchain.sh "$T" \
     && ln -s "$T/nimony/lib" "$T/card/lib" && ln -s "$T/nimony/src" "$T/card/src" \
     && cargo build --release -q -p temen-run --example nim_card_bundle \
     && target/release/examples/nim_card_bundle "$T" "$T/card" prog.nim --at /nim --bundle "$T/nimony.blob" \
     && gzip -9 -n -c "$T/nimony.blob" > browser/web/assets/nimony.blob.gz; then
    note "nim_card ✓ (nimony.blob.gz — gated by browser/tests/nimony.rs)"
  else
    note "nim_card SKIP/✗ (nimony toolchain — NIMONY_BIN/NIM_BIN; see scripts/nim-toolchain.sh)"
  fi
  rm -rf "$T"
fi

# --- 7) lua_snapshot.temen (Lua 5.4.7 core+libs + the two-phase snapshot harness → translate) -------
# The warm-runtime-snapshot Lua card asset (issue #805). Lua source is fetched-and-cached; skipped
# offline. Fixtures live in crates/temen-llvm/tests/fixtures/lua; recipe mirrors that dir's README.
if want lua_snapshot; then
  echo "=== [lua_snapshot] Lua 5.4.7 core+libs + snapshot harness → temen-llvm-translate ==="
  LFIX="$REPO/crates/temen-llvm/tests/fixtures/lua"
  LDEMOS="$REPO/crates/temen-run/demos"
  TR="$REPO/crates/temen-llvm/target/release/temen-llvm-translate"
  LCACHE="${TEMEN_LUA_CACHE:-/tmp/temen_lua_snap}"; mkdir -p "$LCACHE"
  if [ ! -d "$LCACHE/lua-5.4.7/src" ]; then
    ( cd "$LCACHE" && curl -sSL https://www.lua.org/ftp/lua-5.4.7.tar.gz -o lua.tgz && tar xzf lua.tgz ) \
      || note "lua_snapshot SKIP (Lua 5.4.7 fetch failed — offline?)"
  fi
  if [ -d "$LCACHE/lua-5.4.7/src" ]; then
    ( set -e; cd "$LCACHE"
      NV="-fno-vectorize -fno-slp-vectorize"
      CORE="lapi lcode lctype ldebug ldo ldump lfunc lgc llex lmem lobject lopcodes lparser lstate lstring ltable ltm lundump lvm lzio"
      LIBS="lbaselib lstrlib ltablib lmathlib lauxlib lcorolib liolib loslib"
      for f in $CORE $LIBS; do clang -O2 $NV -emit-llvm -S -Ilua-5.4.7/src lua-5.4.7/src/$f.c -o $f.ll; done
      clang -O2 $NV              -emit-llvm -S -Ilua-5.4.7/src "$LFIX/lua_snapshot_harness.c" -o harness.ll
      clang -O2 $NV -fno-builtin -emit-llvm -S -Ilua-5.4.7/src "$LFIX/lua_files_stdio.c" -o guest_stdio.ll
      clang -O2 $NV -fno-builtin -emit-llvm -S -Ilua-5.4.7/src "$LFIX/lua_files_time.c"  -o guest_time.ll
      clang -O2 $NV -fno-builtin -emit-llvm -S -Ilua-5.4.7/src "$LFIX/lua_files_shim.c"  -o guest_shim.ll
      clang -O2 $NV -fno-builtin -fno-strict-aliasing -emit-llvm -S "$LFIX/lua_testsuite_trig.c" -o guest_trig.ll
      clang -O2 $NV -fno-builtin -emit-llvm -S "$LFIX/lua_fmt_snprintf.c" -o guest_snprintf.ll
      clang -O2 $NV -fno-builtin -emit-llvm -S "$LDEMOS/libm/libm.c"     -o guest_libm.ll
      clang -O2 $NV -fno-builtin -emit-llvm -S "$LDEMOS/strtod/strtod.c" -o guest_strtod.ll
      CORELL=""; for f in $CORE $LIBS; do CORELL="$CORELL $f.ll"; done
      llvm-link -S $CORELL harness.ll guest_stdio.ll guest_time.ll guest_shim.ll guest_trig.ll \
                guest_snprintf.ll guest_libm.ll guest_strtod.ll -o lua_snapshot.ll
      # The warm card runs `warmup` once, then `eval_run` per Run (#2790).
      "$TR" lua_snapshot.ll -o "$REPO/browser/web/assets/lua_snapshot.temen" --host-page 65536 --null-guard \
        --keep main,warmup,eval_run
    ) && { validate browser/web/assets/lua_snapshot.temen \
             && note "lua_snapshot ✓" || note "lua_snapshot ✗ (rebuilt but failed re-validate)"; } \
       || note "lua_snapshot ✗ (clang/llvm-link over the Lua core?)"
  fi
fi

echo
echo "=== rebuild-assets summary ==="
for r in "${RESULTS[@]}"; do echo "  $r"; done
echo
# A SKIP here is easy to read as "not applicable" when it actually means "this asset is now STALE and
# nothing regenerated it" — which is silent until CI fails on a byte-comparison gate. That happened
# on the v0.6.2 bump with the in-guest linker assets, which embedded temen-leng and so went stale
# whenever the linker changed, wire format or not. Call the skipped steps out again, separately, with
# what unblocks each.
SKIPPED=()
for r in "${RESULTS[@]}"; do case "$r" in *SKIP*|*✗*) SKIPPED+=("$r");; esac; done
if [ "${#SKIPPED[@]}" -gt 0 ]; then
  echo "!!! ${#SKIPPED[@]} step(s) did NOT regenerate — each may now be STALE:"
  for r in "${SKIPPED[@]}"; do echo "    $r"; done
  echo
  echo "    These are not advisory. An asset that embeds compiled code (temen-leng.temen embeds"
  echo "    temen-leng) goes stale on any change to what it embeds, and the gate that catches it is a"
  echo "    byte-comparison in CI, not here."
  echo "    The LLVM steps need the LLVM whose major matches rustc's on PATH"
  echo "    (scripts/ci/install-llvm.sh). CI puts it there via"
  echo "    GITHUB_PATH; locally nothing does, so if the distro\'s unversioned llvm-link is older"
  echo "    than rustc\'s LLVM (\`rustc -vV | grep LLVM\`) prefix the run with"
  echo "      PATH=/usr/lib/llvm-\$(grep -oP \'LLVM_MAJOR=\\K[0-9]+\' scripts/ci/install-llvm.sh)/bin:\$PATH"
  echo "    A mismatch reads as a *parse* error on rustc\'s own IR (\`expected \')\' at end of"
  echo "    argument list\` on an attribute the older tool has never heard of), not as a version"
  echo "    complaint \u2014 which is why the note above used to blame a missing toolchain."
  echo
fi
echo "Then: git add the changed browser/web/assets/*.temen(.gz) + fixtures, and commit."
