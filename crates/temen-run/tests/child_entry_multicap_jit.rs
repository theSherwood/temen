//! **Multi-record grant marshaling, on `Engine::Cranelift` and `Engine::Bytecode`** (#1221).
//!
//! A parent hands a §14 child a **four**-record grant list through [`temen_run::conductor`],
//! ordered `[extra, exit, stdout, fs]`, so the two caps the child actually exercises sit at
//! records 2 and 3.

use temen_fs::MemFsHandle;
use temen_ir::{cap_id, handles};
use temen_kernel::Limits;
use temen_runtime::{
    compile_bytecode, compile_cranelift, exit_values, run,
    std_caps::{StdPowerbox, STD_HANDLE_EXIT, STD_HANDLE_STDOUT},
    GrantKind, InitialGrant, RunConfig, RunMode,
};

const FILE_BODY: &str = "jit-multicap";
const STREAM_BODY: &str = "ok";

const CHILD: &str = r#"
memory 16
data 16384 "fs.msg"
data 16392 "stdout"
data 16400 "out.bin"
data 16416 "jit-multicap"
data 16432 "ok"
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { open: 0, write: 0, close: 1 }
import 0 interface "fs" 2
func (i64) -> (i64) {
block 0 (vstarter: i64) {
  vmp = i64.const 16384
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vpath = i64.const 16400
  vplen = i64.const 7
  mem.copy vbase vpath vplen
  vflags = i64.const 26
  vfd = call.import 0.open (vz, vplen, vflags)
  vbuf = i64.const 16416
  vblen = i64.const 12
  mem.copy vbase vbuf vblen
  vn = call.import 0.write (vfd, vz, vblen)
  vc = call.import 0.close (vfd)
  vsp = i64.const 16392
  vsl = i64.const 6
  vs = self.resolve vsp vsl
  vob = i64.const 16432
  vol = i64.const 2
  vw = call.cap 0 1 (i64, i64) -> (i64) vs (vob, vol)
  return vn
  }
}
"#;

fn run_multicap(cranelift: bool, mode: RunMode, label: &str) {
    let child = temen_text::parse_module(CHILD).expect("parse child");
    temen_verify::verify_module(&child).expect("child verifies");
    let parent = temen_run::conductor(&["extra", "exit", "stdout", "fs"], &[]);
    let (parent_eng, child_eng) = if cranelift {
        (
            compile_cranelift(&parent).expect("compile parent"),
            compile_cranelift(&child).expect("compile child"),
        )
    } else {
        (
            compile_bytecode(&parent).expect("compile parent"),
            compile_bytecode(&child).expect("compile child"),
        )
    };

    let fs = MemFsHandle::new(false);
    let std_pb = StdPowerbox::new(Vec::new());

    let grants = vec![
        InitialGrant {
            name: "instantiator".into(),
            kind: GrantKind::Instantiator,
        },
        InitialGrant {
            name: "child".into(),
            kind: GrantKind::Module(child_eng),
        },
        InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(Limits {
                mem: 1 << 24,
                fuel: u64::MAX,
                tasks: u64::MAX,
                lanes: u32::MAX,
            }),
        },
        InitialGrant {
            name: "extra".into(),
            kind: GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        },
        InitialGrant {
            name: "exit".into(),
            kind: GrantKind::Host {
                type_id: cap_id::EXIT,
                inner_handle: STD_HANDLE_EXIT,
            },
        },
        InitialGrant {
            name: "stdout".into(),
            kind: GrantKind::Host {
                type_id: cap_id::STREAM,
                inner_handle: STD_HANDLE_STDOUT,
            },
        },
        fs.initial_grant("fs"),
    ];
    let args: [i64; 7] = std::array::from_fn(|i| handles::pack(i as u32, 1) as i32 as i64);
    let cfg = RunConfig {
        mode,
        caps: std_pb.clone(),
        initial_grants: grants,
        ..RunConfig::default()
    };
    let out = run(parent_eng, 0, &args, cfg);
    let joined = match exit_values(&out.exit) {
        Some([0, v]) => *v,
        _ => panic!("the child did not return on {label}: {:?}", out.exit),
    };
    assert_eq!(
        joined,
        FILE_BODY.len() as i64,
        "{label}: the child joined back with the byte count its granted `fs` write returned"
    );
    let (files, _dirs) = fs.seed();
    let emitted = files
        .into_iter()
        .find(|(k, _)| k == "out.bin")
        .map(|(_, b)| b)
        .unwrap_or_else(|| {
            panic!("{label}: the child wrote no out.bin — record 3 (`fs`) did not resolve")
        });
    assert_eq!(emitted, FILE_BODY.as_bytes());
    let streamed = std_pb.take_stdout();
    assert_eq!(
        String::from_utf8_lossy(&streamed),
        STREAM_BODY,
        "{label}: the child wrote nothing to `stdout` — record 2 did not resolve"
    );
}

#[test]
fn multi_record_grant_list_marshals_on_the_jit() {
    run_multicap(true, RunMode::Parallel, "jit");
}

#[test]
fn multi_record_grant_list_marshals_on_the_bytecode_engine() {
    run_multicap(false, RunMode::Cooperative, "bytecode-coop");
    run_multicap(false, RunMode::Parallel, "bytecode-par");
}
