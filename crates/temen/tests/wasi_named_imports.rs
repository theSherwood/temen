//! The WASI preview1 named-import path on **real WASI bytes** (§7) — the coverage that used to live in
//! the `temen-wasi` crate, folded here when that demo crate was retired (#919, audit §8).
//!
//! A deliberately tiny WASI preview1 shim (`fd_write` to stdout/stderr, `proc_exit`) as an embedder
//! host capability (`CapHandler` + `GrantKind::HostVtable`): `temen-wasm` transpiles a hand-written
//! WASI module (each WASI import becomes one §7 `"<module>.<name>"` manifest import), the powerbox
//! binds each slot to `(HOST_PROC, op)` over one granted handle, and [`WasiCap`] implements the ops
//! over the guest window. Both Bytecode and Cranelift run the whole path identically.
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use temen_ir::{cap_id, FuncType, ResolvedCap, ValType};
use temen_kernel::{CapOutcome, ContextExit, ContextId, DomainId, GuestMem, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, CapHandler, GrantKind, InitialGrant, RunConfig,
    RunMode,
};

/// Op numbers [`WasiCap`] dispatches on; [`resolve`] maps WASI names to these.
const OP_FD_WRITE: u32 = 0;
const OP_PROC_EXIT: u32 = 1;

/// `__WASI_ERRNO_SUCCESS` / `__WASI_ERRNO_INVAL` — fd_write returns these as its `i32` result.
const ERRNO_SUCCESS: i64 = 0;
const ERRNO_INVAL: i64 = 28;

/// Captured WASI output.
#[derive(Clone, Default)]
struct WasiOut {
    stdout: Arc<Mutex<Vec<u8>>>,
    stderr: Arc<Mutex<Vec<u8>>>,
}

/// The §7 import-name resolver for this WASI subset. Unknown names return `None`, so binding fails
/// closed.
fn resolve(name: &str) -> Option<ResolvedCap> {
    let op = match name {
        "wasi_snapshot_preview1.fd_write" => OP_FD_WRITE,
        "wasi_snapshot_preview1.proc_exit" => OP_PROC_EXIT,
        _ => return None,
    };
    Some(ResolvedCap {
        type_id: cap_id::GUEST_IMPL_BASE,
        op,
    })
}

fn wasi_vtable() -> Arc<(Vec<String>, Vec<FuncType>)> {
    Arc::new((
        vec![
            "wasi_snapshot_preview1.fd_write".into(),
            "wasi_snapshot_preview1.proc_exit".into(),
        ],
        vec![
            FuncType {
                params: vec![ValType::I32, ValType::I32, ValType::I32, ValType::I32],
                results: vec![ValType::I32],
            },
            FuncType {
                params: vec![ValType::I32],
                results: vec![],
            },
        ],
    ))
}

struct WasiCap {
    out: WasiOut,
}

impl CapHandler for WasiCap {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        match op {
            OP_FD_WRITE => match fd_write(&self.out, args, mem) {
                Ok(v) => CapOutcome::Ready(v),
                Err(t) => CapOutcome::Trap(t),
            },
            OP_PROC_EXIT => CapOutcome::Trap(Trap::Exit(args.first().copied().unwrap_or(0) as i32)),
            _ => CapOutcome::Trap(Trap::CapFault),
        }
    }
}

/// `fd_write(fd, iovs, iovs_len, nwritten) -> errno`: walk the iovec array in the guest window,
/// append each slice to the captured `fd` buffer, write the byte total to `*nwritten`, return 0.
/// Only `fd` 1 (stdout) / 2 (stderr) are supported here (anything else → `EINVAL`).
fn fd_write(out: &WasiOut, args: &[i64], mem: Option<&dyn GuestMem>) -> Result<Vec<i64>, Trap> {
    let mem = mem.ok_or(Trap::Malformed)?;
    let fd = *args.first().ok_or(Trap::Malformed)? as i32;
    let iovs = *args.get(1).ok_or(Trap::Malformed)? as u64;
    let iovs_len = (*args.get(2).ok_or(Trap::Malformed)?).max(0);
    let nwritten = *args.get(3).ok_or(Trap::Malformed)? as u64;
    let sink = match fd {
        1 => &out.stdout,
        2 => &out.stderr,
        _ => return Ok(vec![ERRNO_INVAL]),
    };
    let mut buf = sink.lock().unwrap_or_else(|e| e.into_inner());
    let mut total: u32 = 0;
    for i in 0..iovs_len as u64 {
        let entry = mem.read_vec(iovs + i * 8, 8).map_err(|_| Trap::Malformed)?;
        let ptr = u32::from_le_bytes(entry[0..4].try_into().unwrap()) as u64;
        let len = u32::from_le_bytes(entry[4..8].try_into().unwrap());
        if len > 0 {
            let data = mem.read_vec(ptr, len as u64).map_err(|_| Trap::Malformed)?;
            buf.extend_from_slice(&data);
            total = total.saturating_add(len);
        }
    }
    mem.write_bytes(nwritten, &total.to_le_bytes())
        .map_err(|_| Trap::Malformed)?;
    Ok(vec![ERRNO_SUCCESS])
}

fn run_wasi(m: &temen_ir::Module, entry: u32, cranelift: bool) -> (ContextExit, WasiOut) {
    let out = WasiOut::default();
    let engine = if cranelift {
        compile_cranelift(m).expect("compile cranelift")
    } else {
        compile_bytecode(m).expect("compile bytecode")
    };
    let cfg = RunConfig {
        mode: if cranelift {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        },
        caps: Arc::new(WasiCap { out: out.clone() }),
        initial_grants: vec![InitialGrant {
            name: "wasi".into(),
            kind: GrantKind::HostVtable {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: 0,
                vtable: wasi_vtable(),
            },
        }],
        ..RunConfig::default()
    };
    let exit = run(engine, entry, &[], cfg).exit;
    (exit, out)
}

/// A real WASI preview1 **"hello world"**: imports `wasi_snapshot_preview1.fd_write`, builds an
/// `iovec` pointing at "hello\n", and writes it to fd 1.
const HELLO_WAT: &str = r#"
  (module
    (import "wasi_snapshot_preview1" "fd_write"
      (func $fd_write (param i32 i32 i32 i32) (result i32)))
    (memory 1)
    (data (i32.const 16400) "hello\n")
    (func (export "_start")
      (i32.store (i32.const 16384) (i32.const 16400)) ;; iov.buf      = 16400 (above the #1094 NULL guard)
      (i32.store (i32.const 16388) (i32.const 6))     ;; iov.buf_len  = 6
      (drop (call $fd_write
        (i32.const 1)            ;; fd          = stdout
        (i32.const 16384)        ;; iovs        = &iov
        (i32.const 1)            ;; iovs_len    = 1
        (i32.const 16392)))))    ;; nwritten    -> mem[16392]
"#;

#[test]
fn wasi_hello_world() {
    let wasm = wat::parse_str(HELLO_WAT).expect("assemble wat");
    let t = temen_wasm::transpile(&wasm).expect("transpile WASI module");
    assert_eq!(t.module.imports.len(), 1);
    assert_eq!(t.module.imports[0].name, "wasi_snapshot_preview1.fd_write");
    temen_verify::verify_module(&t.module).expect("verify manifest module");
    let entry = t
        .exports
        .iter()
        .find(|(n, _)| n == "_start")
        .expect("_start export")
        .1;

    let (bc_exit, bc_out) = run_wasi(&t.module, entry, false);
    assert!(
        matches!(bc_exit, ContextExit::Returned(_)),
        "bytecode did not return: {bc_exit:?}"
    );
    assert_eq!(
        &*bc_out.stdout.lock().unwrap(),
        b"hello\n",
        "WASI fd_write reached the captured stdout (bytecode)"
    );

    let (jit_exit, jit_out) = run_wasi(&t.module, entry, true);
    assert!(
        matches!(jit_exit, ContextExit::Returned(_)),
        "jit did not return: {jit_exit:?}"
    );
    assert_eq!(
        &*jit_out.stdout.lock().unwrap(),
        b"hello\n",
        "WASI fd_write reached the captured stdout (JIT)"
    );
}

/// `proc_exit(code)` terminates the domain with that code (a non-error `Trap::Exit`).
#[test]
fn wasi_proc_exit_sets_code() {
    let wat = r#"
      (module
        (import "wasi_snapshot_preview1" "proc_exit" (func $exit (param i32)))
        (memory 1)
        (func (export "_start") (call $exit (i32.const 7))))
    "#;
    let wasm = wat::parse_str(wat).expect("assemble wat");
    let t = temen_wasm::transpile(&wasm).expect("transpile");
    temen_verify::verify_module(&t.module).expect("verify");
    let entry = t.exports.iter().find(|(n, _)| n == "_start").unwrap().1;

    for (label, cranelift) in [("bytecode", false), ("jit", true)] {
        let (exit, _) = run_wasi(&t.module, entry, cranelift);
        assert_eq!(
            exit,
            ContextExit::Trapped(Trap::Exit(7)),
            "{label}: proc_exit(7) → Trap::Exit(7); got {exit:?}"
        );
    }
}

/// An unknown WASI import is fail-closed at load (the resolver returns `None`).
#[test]
fn unknown_wasi_import_fails_closed() {
    assert!(resolve("wasi_snapshot_preview1.sock_accept").is_none());
}
