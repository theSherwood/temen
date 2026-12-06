//! Umbrella crate: re-exports the Phase-1 components and ties them into the
//! end-to-end pipeline `text -> binary -> verify -> interp` (`DESIGN.md` §18).
//!
//! `load` mirrors the start of the instantiation contract (§3b): decode, then
//! verify, **fail-closed** — only a module that passes both is runnable.
#![forbid(unsafe_code)]

pub use temen_encode as encode;
#[cfg(feature = "legacy-interp")]
pub use temen_interp as interp;
pub use temen_ir as ir;
pub use temen_kernel as kernel;
pub use temen_runtime as runtime;
pub use temen_text as text;
pub use temen_verify as verify;

/// The embedding runtime — instantiate a verified module with the powerbox and run it. Behind the
/// off-by-default `run` feature (#918) so the umbrella crate's default build stays the Cranelift-free
/// pipeline core; `temen_run` itself re-exports `parse_module`/`decode_module`/`verify_module`, so an
/// embedder that enables `run` needs only this one crate.
#[cfg(feature = "run")]
pub use temen_run as run;

use temen_ir::{FuncIdx, Module, ValType, Value};

/// Any failure along the pipeline — a compile-time reject (parse/decode/verify) **or** a runtime
/// [`Trap`](temen_kernel::Trap) from running the verified module.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    Parse(temen_text::ParseError),
    Decode(temen_encode::DecodeError),
    Verify(temen_verify::VerifyError),
    Trap(temen_kernel::Trap),
}

impl From<temen_text::ParseError> for Error {
    fn from(e: temen_text::ParseError) -> Self {
        Error::Parse(e)
    }
}
impl From<temen_encode::DecodeError> for Error {
    fn from(e: temen_encode::DecodeError) -> Self {
        Error::Decode(e)
    }
}
impl From<temen_verify::VerifyError> for Error {
    fn from(e: temen_verify::VerifyError) -> Self {
        Error::Verify(e)
    }
}
impl From<temen_kernel::Trap> for Error {
    fn from(t: temen_kernel::Trap) -> Self {
        Error::Trap(t)
    }
}

/// Parse text and encode it to the binary form.
pub fn assemble(src: &str) -> Result<Vec<u8>, Error> {
    let m = temen_text::parse_module(src)?;
    Ok(temen_encode::encode_module(&m))
}

/// Decode **and verify** a binary module (the runnable precondition, §3b).
pub fn load(bytes: &[u8]) -> Result<Module, Error> {
    let m = temen_encode::decode_module(bytes)?;
    temen_verify::verify_module(&m)?;
    Ok(m)
}

/// Convenience: assemble, load (decode+verify), and run a function on `temen-runtime`'s bytecode
/// engine.
pub fn run_text(src: &str, func: FuncIdx, args: &[Value], fuel: u64) -> Result<Vec<Value>, Error> {
    let bytes = assemble(src)?;
    let m = load(&bytes)?;
    let slots: Vec<i64> = args
        .iter()
        .map(|v| match *v {
            Value::I32(x) => i64::from(x),
            Value::I64(x) => x,
            Value::F32(x) => i64::from(x.to_bits()),
            Value::F64(x) => x.to_bits() as i64,
            Value::Ref(x) => x as i64,
            Value::V128(_) => 0,
        })
        .collect();
    let engine = temen_runtime::compile_bytecode(&m).map_err(|_| temen_kernel::Trap::Malformed)?;
    let cfg = temen_runtime::RunConfig {
        limits: temen_kernel::Limits {
            fuel,
            ..temen_kernel::Limits::default()
        },
        mode: temen_runtime::RunMode::Cooperative,
        ..temen_runtime::RunConfig::default()
    };
    let out = temen_runtime::run(engine, func, &slots, cfg);
    match out.exit {
        temen_kernel::ContextExit::Returned(raw) => {
            let tys = &m.funcs[func as usize].results;
            Ok(tys
                .iter()
                .zip(raw)
                .map(|(t, s)| match t {
                    ValType::I32 | ValType::Cap => Value::I32(s as i32),
                    ValType::I64 => Value::I64(s),
                    ValType::F32 => Value::F32(f32::from_bits(s as u32)),
                    ValType::F64 => Value::F64(f64::from_bits(s as u64)),
                    ValType::Ref => Value::Ref(s as u64),
                    ValType::V128 => Value::V128([0; 16]),
                })
                .collect())
        }
        temen_kernel::ContextExit::Exited(code) => Err(Error::Trap(temen_kernel::Trap::Exit(code))),
        temen_kernel::ContextExit::Trapped(t) => Err(Error::Trap(t)),
    }
}

/// A zeroed value of each parameter type — handy for fuzzing/driving arbitrary funcs.
pub fn default_args(params: &[ValType]) -> Vec<Value> {
    params
        .iter()
        .map(|t| match t {
            ValType::I32 => Value::I32(0),
            ValType::I64 => Value::I64(0),
            ValType::F32 => Value::F32(0.0),
            ValType::F64 => Value::F64(0.0),
            ValType::V128 => Value::V128([0; 16]),
            ValType::Ref => Value::Ref(0),
            ValType::Cap => Value::I32(0),
        })
        .collect()
}
