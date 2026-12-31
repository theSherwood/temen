# Linux on Temen (`linux_rv64`, `#3549`)

Personality-agnostic RV64GC + Sv39 virtual machine (`crates/temen-rv64`, `#![no_std]` + `alloc`,
zero external dependencies, `#![forbid(unsafe_code)]`) compiled through Temen's LLVM on-ramp into
`browser/web/assets/linux_rv64.temen` for native Cranelift, Bytecode, and browser `WasmJit`
execution with live canonical `v66` freeze/thaw support.

## Architecture

- **RV64GC + Sv39 core** (`crates/temen-rv64`): adapted from MIT `d0iasm/rvemu`, single-hart,
  direct S-mode boot + minimal SBI v0.2 `ecall` shim (`Base`, `Timer`, `RFNC`, `SRST`, Legacy),
  pure-Rust FDT v17 DTB generator, gated on 91 official `riscv-tests` vectors.
- **One shared VirtIO-MMIO v2 transport** (`crates/temen-rv64/src/virtio/mod.rs`, Invariant 15)
  wiring the 6 personality-agnostic host-I/O seams (`Rv64HostIo`) + read-only SquashFS `virtio-blk`:
  1. `virtio-gpu` (2D scanout + dirty rect + post-thaw `flush_display`)
  2. `virtio-input` (keyboard + `EV_ABS` absolute tablet pointer `0..=32767`)
  3. `virtio-9p` (9P2000.L, `cache=none`)
  4. `virtio-net` (raw Ethernet frames)
  5. `virtio-rng` (entropy for OpenSSL/GnuTLS)
  6. `goldfish-rtc` (seeded once on boot from `Clock`, advanced strictly by virtual running time)
- **Built-in Sv39 graphical boot guest + external Buildroot Linux 6.x support:**
  - When `Image` / `rootfs.squashfs` are absent from `fs`, boots the built-in RV64GC S-mode Sv39
    graphical kernel in `< 5 ms`.
  - To build a full unmodified Linux 6.6 + Xorg (`fbdev`) + Openbox + `mtPaint` + `Claws Mail`
    image, run `bash buildroot/build_buildroot.sh` and mount `Image` + `rootfs.squashfs` via `fs`.

## Rebuild `.temen` asset

```bash
ONLY=linux_rv64 bash scripts/rebuild-assets.sh
```
