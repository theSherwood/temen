//! Pure stackless bytecode compiler and execution engine (`Engine::Bytecode`, `#3187` / `#3195`).
//!
//! `temen-bytecode` compiles a verified [`temen_ir::Module`] into a flat register-window opcode
//! stream and steps any [`temen_kernel::Context`] over a shared [`temen_mem::Region`] +
//! [`temen_mask::Window`], returning [`temen_kernel::Step`] at every kernel boundary
//! (futex wait/notify, thread spawn/join, fiber new/resume/suspend, capability call, fuel refill,
//! poll safepoint, or completion).
//!
//! It is `#![forbid(unsafe_code)]`, wasm32/wasm64-clean, and carries no scheduler, host table,
//! or OS-thread code — all of those live once in `temen-kernel` + `temen-runtime` (Invariant 15).

#![forbid(unsafe_code)]

pub mod compile;
pub mod debug;
pub mod ops;
pub mod tierup;
pub mod vm;

pub use compile::{
    compile_library, compile_module, compile_module_arc, compile_module_with_ref_slots, BcPicMeta,
    Code, CompileError, CompiledFunc,
};
pub use debug::{
    bind_line, bind_line_with_line, func_name, inspect_mem_access, inspect_mem_event,
    poll_value_watch, read_var, resolve_value_watch, source_loc, var_addr, write_var, IrPc,
    MemAccess, MemEvent, MemWatch, ValueSite, ValueWatch, VarValue, WatchKind,
};
pub use ops::Reg;
pub use tierup::{Hotness, ProgramEmit, TierUpTracker};
pub use vm::{
    step, step_one, step_one_with_table, step_with_table, BackedPage, BytecodeFnTable, BytecodeGot,
    BytecodeGotCall, ExecState, MemView, StepConfig, PIC_SLOT_UNIT_ID,
};

#[cfg(feature = "callprof")]
pub(crate) mod callprof {
    use std::sync::Mutex;

    static COUNTS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

    pub fn reset(n: usize) {
        let mut g = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        g.clear();
        g.resize(n, 0);
    }

    #[inline]
    pub fn hit(func: u32) {
        if let Ok(mut g) = COUNTS.lock() {
            if let Some(slot) = g.get_mut(func as usize) {
                *slot = slot.saturating_add(1);
            }
        }
    }

    pub fn snapshot() -> Vec<u64> {
        COUNTS.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Arm the per-function call profiler with a zeroed `n`-function histogram (opt-in `callprof`).
#[cfg(feature = "callprof")]
pub fn callprof_reset(n: usize) {
    callprof::reset(n);
}

/// Snapshot per-function call counts since the last [`callprof_reset`].
#[cfg(feature = "callprof")]
pub fn callprof_snapshot() -> Vec<u64> {
    callprof::snapshot()
}
