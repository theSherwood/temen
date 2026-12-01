//! #2481 / #2536 — end-to-end check of the fail-closed machine-code validator through the real
//! compile path.
//!
//! The temen-jit unit tests cross-check the decoder against iced-x86 on captured bytes and verify
//! rejection of forbidden instructions and tampered `CodeDir` replays; this drives the production
//! fail-closed gate (`compile_verified` → `validate::check_compiled` → `validate::define_checked`)
//! over a spread of modules and asserts every clean Cranelift compile is accepted and runs without
//! returning `JitError::Rejected`.

#![cfg(all(unix, target_arch = "x86_64"))]

use temen_jit::{compile_and_run, JitError};
use temen_text::parse_module;

/// A spread of modules exercising the instruction families Cranelift emits: integer ALU, the
/// memory-access confinement lowering (cmp/cmov/branch), loops (rel8/rel32 jmp/jcc + block starts),
/// `br_table` (indirect jmp + a jump-table island), `select`/extends (cmov/setcc/movsx/movzx),
/// floats (SSE + a constant pool), and direct and tail calls through their callee's code word
/// (#2594).
const MODULES: &[&str] = &[
    "func (i64, i64) -> (i64) {\nblock 0 (v0: i64, v1: i64) {\n  v2 = i64.add v0 v1\n  \
     v3 = i64.mul v2 v0\n  v4 = i64.sub v3 v1\n  return v4\n  }\n}\n",
    "memory 16\nfunc (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.load v0\n  \
     v2 = i64.const 8\n  v3 = i64.add v0 v2\n  i64.store v3 v1\n  return v1\n  }\n}\n",
    "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 0\n  br 1(v0, v1)\n  }\n\
     block 1 (v2: i64, v3: i64) {\n  v4 = i64.const 0\n  v5 = i64.eq v2 v4\n  \
     br_if v5 3(v3) 2(v2, v3)\n  }\nblock 2 (v6: i64, v7: i64) {\n  v8 = i64.const 1\n  \
     v9 = i64.sub v6 v8\n  v10 = i64.add v7 v6\n  br 1(v9, v10)\n  }\n\
     block 3 (v11: i64) {\n  return v11\n  }\n}\n",
    "func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  br_table v0 [1(), 2(), 3()] 4()\n  }\n\
     block 1 () {\n  v1 = i32.const 10\n  return v1\n  }\nblock 2 () {\n  v2 = i32.const 20\n  \
     return v2\n  }\nblock 3 () {\n  v3 = i32.const 30\n  return v3\n  }\n\
     block 4 () {\n  v4 = i32.const 99\n  return v4\n  }\n}\n",
    "func (i32, i32) -> (i64) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i32.eq v0 v1\n  \
     v3 = i32.const 5\n  v4 = i32.const 9\n  v5 = select v2 v3 v4\n  v6 = i64.extend_i32_s v5\n  \
     v7 = i64.extend_i32_u v0\n  v8 = i64.add v6 v7\n  return v8\n  }\n}\n",
    "func (f64, f64) -> (f64) {\nblock 0 (v0: f64, v1: f64) {\n  v2 = f64.add v0 v1\n  \
     v3 = f64.mul v2 v0\n  v4 = f64.const 2.5\n  v5 = f64.div v3 v4\n  return v5\n  }\n}\n",
    "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = call 1 (v0)\n  v2 = call 2 (v1, v0)\n  \
     return_call 1(v2)\n  }\n}\nfunc (i64) -> (i64) {\nblock 0 (v0: i64) {\n  \
     v1 = i64.const 1\n  v2 = i64.add v0 v1\n  return v2\n  }\n}\n\
     func (i64, i64) -> (i64) {\nblock 0 (v0: i64, v1: i64) {\n  v2 = i64.mul v0 v1\n  \
     return v2\n  }\n}\n",
];

#[test]
fn fail_closed_validator_accepts_clean_cranelift_output() {
    for (i, src) in MODULES.iter().enumerate() {
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse module {i}: {e:?}"));
        let n_params = m.funcs[0].params.len();
        let args = vec![0i64; n_params];
        match compile_and_run(&m, 0, &args) {
            Ok(_) => {}
            Err(JitError::Rejected(msg)) => {
                panic!("fail-closed validator rejected clean Cranelift output on module {i}: {msg}")
            }
            Err(e) => panic!("unexpected compile error on module {i}: {e:?}"),
        }
    }
}

fn parse_registry_blob(mut data: &[u8]) -> Vec<(&str, &[u8])> {
    let take_u32 = |d: &mut &[u8]| -> u32 {
        let v = u32::from_le_bytes(d[..4].try_into().unwrap());
        *d = &d[4..];
        v
    };
    let n = take_u32(&mut data) as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let nlen = take_u32(&mut data) as usize;
        let name = std::str::from_utf8(&data[..nlen]).unwrap();
        data = &data[nlen..];
        let vlen = take_u32(&mut data) as usize;
        let val = &data[..vlen];
        data = &data[vlen..];
        out.push((name, val));
    }
    out
}

#[test]
fn fail_closed_validator_accepts_committed_assets() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../browser/web/assets");
    let assets = [
        "forth.temen",
        "uxn.temen",
        "chibicc.temen",
        "temen-leng.temen",
        "lua_snapshot.temen",
        "micropython_snapshot.temen",
        "qjs_repl.temen",
    ];
    let mut failures = Vec::new();
    for name in assets {
        let bytes = std::fs::read(root.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
        let m =
            temen_encode::decode_module(&bytes).unwrap_or_else(|e| panic!("decode {name}: {e:?}"));
        match temen_jit::compile(&m, 0) {
            Ok(cm) => {
                if cm.compiles_lazily() && !cm.wait_linked() {
                    failures.push(format!("{name}: background whole-module compile failed"));
                }
            }
            Err(e) => failures.push(format!("{name}: {e:?}")),
        }
    }
    // Also compile the committed Nim toolchain binaries (nimony, nifmake, nimsem, nifler2, shoggoth).
    let gz = std::fs::read(root.join("nimony.blob.gz")).expect("read nimony.blob.gz");
    if let Ok(mut child) = std::process::Command::new("gzip")
        .arg("-dc")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
    {
        {
            use std::io::Write;
            let mut stdin = child.stdin.take().unwrap();
            std::thread::spawn(move || {
                let _ = stdin.write_all(&gz);
            });
        }
        let out = child.wait_with_output().expect("gzip wait");
        assert!(out.status.success(), "gzip -dc failed");
        let top = parse_registry_blob(&out.stdout);
        let cmds_blob = top
            .iter()
            .find(|&&(k, _)| k == "commands")
            .expect("commands entry")
            .1;
        let mut seen = std::collections::HashSet::new();
        for (name, val) in parse_registry_blob(cmds_blob) {
            if name.ends_with("/sh") || !val.starts_with(b"TMN") {
                continue;
            }
            let base = name.rsplit('/').next().unwrap_or(name);
            if !seen.insert(base.to_string()) {
                continue;
            }
            let m =
                temen_encode::decode_module(val).unwrap_or_else(|e| panic!("decode {base}: {e:?}"));
            match temen_jit::compile(&m, 0) {
                Ok(cm) => {
                    if cm.compiles_lazily() && !cm.wait_linked() {
                        failures.push(format!(
                            "nimony.blob/{base}: background whole-module compile failed"
                        ));
                    }
                }
                Err(e) => failures.push(format!("nimony.blob/{base}: {e:?}")),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "fail-closed validator rejected committed asset(s):\n{}",
        failures.join("\n")
    );
}

#[test]
fn fail_closed_validator_accepts_kernel_engine_assets() {
    use temen_jit::kernel_engine::{compile_kernel_module, BoundMode};
    let modes = [BoundMode::BakedImmediate, BoundMode::DynamicVmCtx];

    for (i, src) in MODULES.iter().enumerate() {
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse module {i}: {e:?}"));
        for mode in modes {
            compile_kernel_module(&m, mode).unwrap_or_else(|e| {
                panic!("kernel_engine ({mode:?}) rejected clean module {i}: {e}")
            });
        }
    }

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../browser/web/assets");
    let assets = [
        "forth.temen",
        "uxn.temen",
        "chibicc.temen",
        "temen-leng.temen",
    ];
    let mut failures = Vec::new();
    for name in assets {
        let bytes = std::fs::read(root.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
        let m =
            temen_encode::decode_module(&bytes).unwrap_or_else(|e| panic!("decode {name}: {e:?}"));
        for mode in modes {
            if let Err(e) = compile_kernel_module(&m, mode) {
                failures.push(format!("{name} ({mode:?}): {e}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "kernel_engine fail-closed validator rejected committed asset(s):\n{}",
        failures.join("\n")
    );
}
