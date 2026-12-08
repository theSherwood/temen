//! #1235 — **the Forth REPL under `DomainSession` compaction.**
//!
//! Every top-level line compiles a fresh §22 unit (compile → install → `call.dyn` → uninstall →
//! release) and every `: … ;` redefinition leaves the old word's code behind. `cranelift-jit` has no
//! per-function free, so a long session walks the code arena up to the compile quota and then prints
//! `compile error -12` (`-ENOMEM`). Running the kernel through `temen_runtime::DomainSession` —
//! re-entering its `prompt` entry per line and auto-compacting past a byte watermark — is what
//! bounds it.
#![cfg(all(unix, target_arch = "x86_64"))]

use std::sync::Arc;
use temen_ir::{cap_id, DEFAULT_RESERVED_LOG2};
use temen_kernel::ContextExit;
use temen_runtime::{
    compile_cranelift, DomainSession, GrantKind, InitialGrant, JitGrantConfig, RunConfig, RunMode,
    StdPowerbox, STD_HANDLE_STDIN, STD_HANDLE_STDOUT,
};

/// The kernel's `call.dyn` install table, matching what the CLI reserves for a `Jit.install` guest.
const JIT_TABLE_LOG2: u8 = 10;
/// The `prompt` entry's index (`export 1 func "prompt" 74`).
const PROMPT_ENTRY: u32 = 74;
/// Where the driver stages each line — the kernel's prompt-staging region.
const LINE_OFF: usize = 0x3C000;

fn kernel() -> temen_ir::Module {
    let m = temen_text::parse_module(include_str!("../demos/forth/forth.temt"))
        .expect("forth.temt parses");
    temen_verify::verify_module(&m).expect("forth.temt verifies");
    m
}

struct ForthSession {
    session: DomainSession,
    pb: Arc<StdPowerbox>,
    watermark: usize,
    compactions: usize,
}

impl ForthSession {
    fn new(m: &temen_ir::Module, watermark: usize) -> Self {
        let eng = compile_cranelift(m).expect("forth compiles");
        let pb = StdPowerbox::new(Vec::new());
        let jit_cfg = JitGrantConfig::new(JIT_TABLE_LOG2).with_hosts_threads(false);
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
            caps: pb.clone(),
            initial_grants: vec![
                InitialGrant {
                    name: "stdout".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::STREAM,
                        inner_handle: STD_HANDLE_STDOUT,
                    },
                },
                InitialGrant {
                    name: "stdin".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::STREAM,
                        inner_handle: STD_HANDLE_STDIN,
                    },
                },
                InitialGrant {
                    name: "jit".into(),
                    kind: GrantKind::Jit(jit_cfg),
                },
            ],
            ..RunConfig::default()
        };
        let session = DomainSession::new(eng, cfg).expect("session");
        Self {
            session,
            pb,
            watermark,
            compactions: 0,
        }
    }

    fn prompt(&mut self, line: &str) {
        self.session.seed_window(LINE_OFF, line.as_bytes());
        let out = self
            .session
            .call_func(PROMPT_ENTRY, &[LINE_OFF as i64, line.len() as i64]);
        match out.exit {
            ContextExit::Returned(_) => {}
            other => panic!("prompt {line:?} returned {other:?}"),
        }
        if self.watermark > 0 && self.session.jit_code_bytes() >= self.watermark {
            let _ = self.session.compact_jit();
            self.compactions += 1;
        }
    }

    fn compact(&mut self) {
        let _ = self.session.compact_jit();
        self.compactions += 1;
    }

    fn occupancy(&self) -> usize {
        self.session.jit_code_bytes()
    }

    fn stdout(&self) -> String {
        String::from_utf8(self.pb.stdout()).expect("utf-8")
    }
}

/// **The REPL carries its world across prompts.** Words defined on one prompt are callable on the
/// next, the data stack persists, and `variable`/`!`/`@` survive.
#[test]
fn forth_session_carries_the_repl_across_prompts() {
    let m = kernel();
    let mut s = ForthSession::new(&m, 0);
    s.prompt(": sq ( n -- n ) dup * ;\n");
    s.prompt("7 sq . cr\n");
    s.prompt("variable x  42 x !\n");
    s.prompt("x @ . cr\n");
    // The data stack persists between prompts, the way it does between lines under `_start`.
    s.prompt("1 2\n");
    s.prompt("+ . cr\n");
    assert_eq!(
        s.stdout(),
        "49 \n42 \n3 \n",
        "the world must carry across prompts"
    );
}

/// **Slice 1 — auto-compaction bounds the arena, transparently.**
#[test]
fn forth_session_auto_compacts_without_the_guest_noticing() {
    let m = kernel();
    let transcript: Vec<String> = (0..24)
        .map(|i| format!(": w ( n -- n ) {} + ;\n{} w . cr\n", i, i))
        .collect();

    let run = |watermark: usize| -> (String, usize, usize) {
        let mut s = ForthSession::new(&m, watermark);
        for line in &transcript {
            s.prompt(line);
        }
        (s.stdout(), s.occupancy(), s.compactions)
    };

    let (out_off, occ_off, comp_off) = run(0);
    assert_eq!(comp_off, 0, "watermark 0 disables auto-compaction");
    assert!(occ_off > 0, "the session must have compiled something");

    // A watermark of ~a quarter of the uncompacted run, so it fires several times.
    let (out_on, occ_on, comp_on) = run(occ_off / 4);
    assert_eq!(
        out_on, out_off,
        "the guest must not observe the reclaim — compacted transcript must match"
    );
    assert!(
        comp_on > 0,
        "the session must have compacted at least once (occupancy off={occ_off})"
    );
    assert!(
        occ_on < occ_off,
        "compaction must bound the arena: on={occ_on} vs off={occ_off}"
    );
}

/// **Slice 2 — does compaction preserve live code under a *suspended fiber*?**
#[test]
fn forth_session_resumes_a_fiber_across_a_compaction() {
    let m = kernel();
    let drive = |compact: bool| -> String {
        let mut s = ForthSession::new(&m, 0);
        s.prompt(": counter ( x -- y ) begin 1+ dup yield drop again ;\n");
        s.prompt("' counter task\n");
        s.prompt("dup 0 resume . . cr\n");
        if compact {
            let before = s.occupancy();
            s.compact();
            assert!(
                s.compactions == 1 && before > 0,
                "non-vacuity: the compaction must have run over a non-empty arena \
                 (before={before}, compactions={})",
                s.compactions
            );
        }
        s.prompt("dup 0 resume . . cr\n");
        s.prompt("drop\n");
        s.stdout()
    };
    let plain = drive(false);
    assert_eq!(
        drive(true),
        plain,
        "a suspended fiber must survive a compaction"
    );
    assert!(
        plain.contains('1') && plain.contains('2'),
        "non-vacuity: the generator must actually have advanced, got {plain:?}"
    );
}

/// **Slice 3 — install slots are reused, so a redefinition-heavy session does not exhaust the
/// table.**
#[test]
fn forth_session_reuses_install_slots_under_redefinition() {
    let m = kernel();
    let mut s = ForthSession::new(&m, 0);
    // 1 << JIT_TABLE_LOG2 = 1024 slots; go well past it.
    for i in 0..1400 {
        s.prompt(&format!(": w ( n -- n ) {i} + ;\n"));
    }
    s.prompt("5 w . cr\n");
    let out = s.stdout();
    assert_eq!(
        out, "1404 \n",
        "after 1400 redefinitions the latest `w` must still install and run (got {out:?})"
    );
}
