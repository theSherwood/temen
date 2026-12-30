//! End-to-end verification of `#2330` Gates B & C and `#2839` Invariant 14 axes on a real
//! WebGPU adapter (lavapipe in CI):
//!
//! - **Gate B.1 (`#2330`):** GPU memory metering (buffers + textures + pending readbacks) returns
//!   `-ENOMEM`, leaves session state untouched on refusal, and refunds cleanly on `Destroy` and
//!   readback completion.
//! - **Gate B.2 (`#2330`):** Shader loop fuel terminates an infinite WGSL `loop {}` cleanly after
//!   `max_shader_loop_iters` iterations without hanging or losing the device.
//! - **Gate B.3 (`#2330`):** Bounded in-flight submits (`max_in_flight_submits`) drain cleanly across
//!   repeated dispatches.
//! - **Gate C (`#2330`):** Deterministic `ReadZeroSkipWrite` OOB semantics on every host — OOB
//!   reads (positive and negative signed indices) deterministically return `0` and OOB stores are
//!   deterministically skipped without overwriting the last element.
//! - **Invariant 14 axes (`#2839`):** Bytecode Cooperative, Bytecode Parallel, Cranelift, Held
//!   (`CoopPump`), `DomainSession` (persistent multi-frame GPU objects), `RuntimeDebugSession`,
//!   §14 Child Nesting (re-granted `"webgpu"`), and §22 Guest-JIT Code Origin (`Jit::install`).

#[allow(dead_code)]
mod common;

use std::sync::Arc;

use temen_gpu::command::{BindEntry, Command, Encoder, Resource};
use temen_gpu::enums::buffer_usage;
use temen_gpu::{errno, op, Backend, Gpu, GpuLimits};
use temen_kernel::{BudgetId, ContextExit};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, CapRouter, CoopPump, DebugStop, DomainSession,
    Engine, GrantKind, InitialGrant, JitGrantConfig, PumpStep, RunConfig, RunMode,
    RuntimeDebugSession,
};
use temen_webgpu::{Surface, WebGpuHub, Wgpu};

fn encode_stream(cmds: &[Command<'_>]) -> Vec<u8> {
    let mut enc = Encoder::new();
    for c in cmds {
        enc.push(c);
    }
    enc.bytes
}

fn parse_verified(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse IR");
    temen_verify::verify_module(&m).expect("verify IR");
    m
}

fn readback_sync(gpu: &mut Gpu<Wgpu>, buf_id: u32) -> Vec<u8> {
    for _ in 0..10_000 {
        match gpu.backend.readback(buf_id) {
            temen_gpu::Readback::Ready(bytes) => {
                gpu.session.complete_readback(buf_id);
                return bytes;
            }
            temen_gpu::Readback::Pending => std::thread::yield_now(),
            temen_gpu::Readback::None => panic!("readback for buffer {buf_id} missing or failed"),
        }
    }
    panic!("readback for buffer {buf_id} timed out");
}

fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn gate_b_gpu_memory_metering_loop_fuel_and_in_flight_queue_2330() {
    common::require_adapter();

    // 1. Gate B.1: tight 512-byte GPU memory budget enforces -ENOMEM atomically and refunds on
    //    Destroy and readback completion.
    let limits = GpuLimits {
        max_gpu_bytes: 512,
        max_pending_readbacks: 1,
        max_shader_loop_iters: 250,
        max_in_flight_submits: 2,
        ..GpuLimits::default()
    };
    let hub = WebGpuHub::with_limits(limits);
    let mut gpu = Gpu::with_limits(Wgpu::new_in_hub(hub, Surface::None), limits);

    // 256-byte buffer fits; a second 300-byte buffer exceeds 512 -> -ENOMEM, session untouched.
    let storage = buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST;
    assert_eq!(
        gpu.submit(&encode_stream(&[Command::CreateBuffer {
            id: 1,
            size: 256,
            usage: storage,
        }])),
        0
    );
    assert_eq!(gpu.session.used_bytes(), 256);
    assert_eq!(
        gpu.submit(&encode_stream(&[Command::CreateBuffer {
            id: 2,
            size: 300,
            usage: storage,
        }])),
        errno::ENOMEM
    );
    assert_eq!(gpu.session.kind(2), None);
    assert_eq!(gpu.session.used_bytes(), 256);

    // Destroy buffer 1 -> refunds to 0 -> 300-byte buffer now succeeds!
    assert_eq!(
        gpu.submit(&encode_stream(&[
            Command::Destroy { id: 1 },
            Command::CreateBuffer {
                id: 2,
                size: 300,
                usage: storage,
            },
            Command::Destroy { id: 2 },
        ])),
        0
    );
    assert_eq!(gpu.session.used_bytes(), 0);

    // 2. Gate B.2: an infinite WGSL `loop {}` terminates deterministically at
    //    `max_shader_loop_iters = 250` without hanging or losing the device!
    let infinite_wgsl = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(1)
fn main() {
    var count: u32 = 0u;
    loop {
        count = count + 1u;
    }
    out[0] = count;
}
"#;
    let init = 0u32.to_le_bytes();
    assert_eq!(
        gpu.submit(&encode_stream(&[
            Command::CreateBuffer {
                id: 10,
                size: 16,
                usage: storage,
            },
            Command::WriteBuffer {
                buffer: 10,
                offset: 0,
                data: &init,
            },
            Command::CreateShaderModule {
                id: 11,
                wgsl: infinite_wgsl,
            },
            Command::CreateComputePipeline {
                id: 12,
                module: 11,
                entry: "main",
            },
            Command::BindGroupLayoutOf {
                id: 13,
                pipeline: 12,
                group: 0,
            },
            Command::CreateBindGroup {
                id: 14,
                layout: 13,
                entries: vec![BindEntry {
                    binding: 0,
                    resource: Resource::Buffer {
                        id: 10,
                        offset: 0,
                        size: 0,
                    },
                }],
            },
            Command::BeginComputePass,
            Command::SetPipeline { pipeline: 12 },
            Command::SetBindGroup {
                index: 0,
                group: 14,
            },
            Command::Dispatch { x: 1, y: 1, z: 1 },
            Command::EndPass,
            Command::Readback {
                buffer: 10,
                offset: 0,
                size: 16,
            },
        ])),
        0
    );
    let words = read_u32s(&readback_sync(&mut gpu, 10));
    assert_eq!(
        words[0], 250,
        "infinite WGSL loop must break at exact max_shader_loop_iters=250"
    );

    // 3. Gate B.3: 10 consecutive dispatches with `max_in_flight_submits = 2` drain cleanly.
    let inc_wgsl = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1)
fn main() {
    out[0] = out[0] + 1u;
}
"#;
    assert_eq!(
        gpu.submit(&encode_stream(&[
            Command::CreateShaderModule {
                id: 20,
                wgsl: inc_wgsl,
            },
            Command::CreateComputePipeline {
                id: 21,
                module: 20,
                entry: "main",
            },
            Command::BindGroupLayoutOf {
                id: 22,
                pipeline: 21,
                group: 0,
            },
            Command::CreateBindGroup {
                id: 23,
                layout: 22,
                entries: vec![BindEntry {
                    binding: 0,
                    resource: Resource::Buffer {
                        id: 10,
                        offset: 0,
                        size: 0,
                    },
                }],
            },
        ])),
        0
    );
    for _ in 0..10 {
        assert_eq!(
            gpu.submit(&encode_stream(&[
                Command::BeginComputePass,
                Command::SetPipeline { pipeline: 21 },
                Command::SetBindGroup {
                    index: 0,
                    group: 23,
                },
                Command::Dispatch { x: 1, y: 1, z: 1 },
                Command::EndPass,
            ])),
            0
        );
    }
    assert_eq!(
        gpu.submit(&encode_stream(&[Command::Readback {
            buffer: 10,
            offset: 0,
            size: 16,
        }])),
        0
    );
    let words = read_u32s(&readback_sync(&mut gpu, 10));
    assert_eq!(words[0], 260, "250 + 10 metered submits");
}

#[test]
fn gate_c_deterministic_read_zero_skip_write_oob_semantics_2330() {
    common::require_adapter();

    let mut gpu = Gpu::new(Wgpu::new(Surface::None));
    let storage = buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST;

    // 4-element `src` = [10, 20, 30, 40], 4-element `dst` = [10, 20, 30, 40].
    // Shader performs:
    //  - OOB read `src[999u]` (must yield 0, never clamped 40)
    //  - negative-index OOB read `src[neg]` (must yield 0, never clamped 10)
    //  - OOB write `dst[999u] = 0xDEADu` (must be skipped, never overwrite dst[3] = 40!)
    //  - negative-index OOB write `dst[neg] = 0xBEEFu` (must be skipped, never overwrite dst[0]!)
    //  - valid in-bounds writes recording the OOB read results into dst[0] and dst[1], and
    //    `src[2] + 7u` into dst[2].
    let oob_wgsl = r#"
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let hi: u32 = id.x + 999u;
    let neg: i32 = i32(id.x) - 1;
    let r_hi: u32 = src[hi];
    let r_neg: u32 = src[neg];
    dst[hi] = 0xDEADu;
    dst[neg] = 0xBEEFu;
    dst[0] = r_hi + 100u;
    dst[1] = r_neg + 200u;
    dst[2] = src[2] + 7u;
}
"#;
    let seed: Vec<u8> = [10u32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(
        gpu.submit(&encode_stream(&[
            Command::CreateBuffer {
                id: 1,
                size: 16,
                usage: storage,
            },
            Command::CreateBuffer {
                id: 2,
                size: 16,
                usage: storage,
            },
            Command::WriteBuffer {
                buffer: 1,
                offset: 0,
                data: &seed,
            },
            Command::WriteBuffer {
                buffer: 2,
                offset: 0,
                data: &seed,
            },
            Command::CreateShaderModule {
                id: 3,
                wgsl: oob_wgsl,
            },
            Command::CreateComputePipeline {
                id: 4,
                module: 3,
                entry: "main",
            },
            Command::BindGroupLayoutOf {
                id: 5,
                pipeline: 4,
                group: 0,
            },
            Command::CreateBindGroup {
                id: 6,
                layout: 5,
                entries: vec![
                    BindEntry {
                        binding: 0,
                        resource: Resource::Buffer {
                            id: 1,
                            offset: 0,
                            size: 0,
                        },
                    },
                    BindEntry {
                        binding: 1,
                        resource: Resource::Buffer {
                            id: 2,
                            offset: 0,
                            size: 0,
                        },
                    },
                ],
            },
            Command::BeginComputePass,
            Command::SetPipeline { pipeline: 4 },
            Command::SetBindGroup { index: 0, group: 6 },
            Command::Dispatch { x: 1, y: 1, z: 1 },
            Command::EndPass,
            Command::Readback {
                buffer: 2,
                offset: 0,
                size: 16,
            },
        ])),
        0
    );
    let words = read_u32s(&readback_sync(&mut gpu, 2));
    assert_eq!(
        words,
        vec![100, 200, 37, 40],
        "OOB reads must return 0 and OOB writes must leave dst[3]=40 untouched"
    );
}

/// Builds a compact compute stream that creates buffer 1 (`[10, 20, 30, 40]`), runs `x * 2 + 1`,
/// and requests a 16-byte readback of buffer 1.
fn sample_compute_stream() -> Vec<u8> {
    let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    data[id.x] = data[id.x] * 2u + 1u;
}
"#;
    let seed: Vec<u8> = [10u32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let storage = buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST;
    encode_stream(&[
        Command::CreateBuffer {
            id: 1,
            size: 16,
            usage: storage,
        },
        Command::WriteBuffer {
            buffer: 1,
            offset: 0,
            data: &seed,
        },
        Command::CreateShaderModule { id: 2, wgsl },
        Command::CreateComputePipeline {
            id: 3,
            module: 2,
            entry: "main",
        },
        Command::BindGroupLayoutOf {
            id: 4,
            pipeline: 3,
            group: 0,
        },
        Command::CreateBindGroup {
            id: 5,
            layout: 4,
            entries: vec![BindEntry {
                binding: 0,
                resource: Resource::Buffer {
                    id: 1,
                    offset: 0,
                    size: 0,
                },
            }],
        },
        Command::BeginComputePass,
        Command::SetPipeline { pipeline: 3 },
        Command::SetBindGroup { index: 0, group: 5 },
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::EndPass,
        Command::Readback {
            buffer: 1,
            offset: 0,
            size: 16,
        },
    ])
}

/// Builds a pure-IR guest module whose function 0 resolves `"webgpu"` via `self.resolve`, submits
/// `stream` (placed at offset `32768`), polls `op::READ` into offset `40960` until ready, and
/// returns the sum of the 4 readback `u32` words (`21 + 41 + 61 + 81 = 204`).
fn webgpu_compute_guest_module(stream: &[u8]) -> temen_ir::Module {
    let tid = temen_ir::cap_id::GUEST_IMPL_BASE;
    let self_tid = u32::MAX;
    let stream_len = stream.len();
    let mut m = parse_verified(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vnp = i64.const 32760
  vnl = i64.const 6
  vh = call.cap {self_tid} 2 (i64, i64) -> (i32) vh0 (vnp, vnl)
  vp = i64.const 32768
  vlen = i64.const {stream_len}
  vrc = call.cap {tid} {sub} (i64, i64) -> (i64) vh (vp, vlen)
  vz = i64.const 0
  vbad = i64.ne vrc vz
  br_if vbad 2 () 1 (vh)
}}
block 1 (vh: i32) {{
  vbid = i64.const 1
  vout = i64.const 40960
  volen = i64.const 16
  vn = call.cap {tid} {rd} (i64, i64, i64) -> (i64) vh (vbid, vout, volen)
  veagain = i64.const {eagain}
  vpend = i64.eq vn veagain
  br_if vpend 1 (vh) 3 ()
}}
block 2 () {{
  vfail = i64.const -999
  return vfail
}}
block 3 () {{
  vp0 = i64.const 40960
  vp1 = i64.const 40964
  vp2 = i64.const 40968
  vp3 = i64.const 40972
  w0 = i32.load vp0
  w1 = i32.load vp1
  w2 = i32.load vp2
  w3 = i32.load vp3
  s01 = i32.add w0 w1
  s23 = i32.add w2 w3
  s = i32.add s01 s23
  s64 = i64.extend_i32_u s
  return s64
}}
}}
"#,
        sub = op::SUBMIT,
        rd = op::READ,
        eagain = errno::EAGAIN,
    ));
    m.data.push(temen_ir::Data {
        readonly: false,
        offset: 32760,
        bytes: b"webgpu".to_vec(),
    });
    m.data.push(temen_ir::Data {
        readonly: false,
        offset: 32768,
        bytes: stream.to_vec(),
    });
    temen_verify::verify_module(&m).expect("verify guest");
    m
}

fn webgpu_run_config(mode: RunMode, hub: &WebGpuHub) -> RunConfig {
    let mut router = CapRouter::new();
    router.route_handle(
        temen_ir::cap_id::GUEST_IMPL_BASE,
        100,
        hub.cap_handler(Surface::None),
    );
    RunConfig {
        mode,
        caps: Arc::new(router),
        initial_grants: vec![InitialGrant {
            name: "webgpu".to_string(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle: 100,
            },
        }],
        ..RunConfig::default()
    }
}

fn all_engines(m: &temen_ir::Module) -> Vec<(&'static str, RunMode, Engine)> {
    vec![
        (
            "bc-coop",
            RunMode::Cooperative,
            compile_bytecode(m).expect("compile bc"),
        ),
        (
            "bc-par",
            RunMode::Parallel,
            compile_bytecode(m).expect("compile bc par"),
        ),
        (
            "cranelift",
            RunMode::Parallel,
            compile_cranelift(m).expect("compile clif"),
        ),
    ]
}

#[test]
fn webgpu_runs_across_coop_parallel_cranelift_held_and_debugger_2839() {
    common::require_adapter();

    let stream = sample_compute_stream();
    let m = webgpu_compute_guest_module(&stream);
    let hub = WebGpuHub::new();

    // 1. Bytecode Coop, Bytecode Parallel, Cranelift:
    for (label, mode, eng) in all_engines(&m) {
        let out = run(eng, 0, &[], webgpu_run_config(mode, &hub));
        assert_eq!(out.exit, ContextExit::Returned(vec![204]), "{label}");
    }

    // 2. Held (`CoopPump`) on Bytecode Coop:
    let mut pump = CoopPump::new(
        compile_bytecode(&m).expect("compile bc"),
        0,
        &[],
        webgpu_run_config(RunMode::Cooperative, &hub),
    )
    .expect("CoopPump");
    let step = pump.pump();
    match step {
        PumpStep::Done(out) => assert_eq!(out.exit, ContextExit::Returned(vec![204])),
        _ => panic!("expected Done from Held WebGPU CoopPump"),
    }

    // 3. Debugger (`RuntimeDebugSession`): step several instructions then continue to completion!
    let mut dbg = RuntimeDebugSession::new(
        compile_bytecode(&m).expect("compile bc"),
        0,
        &[],
        webgpu_run_config(RunMode::Cooperative, &hub),
    )
    .expect("RuntimeDebugSession");
    for _ in 0..4 {
        let stop = dbg.step_in();
        assert!(!matches!(stop, DebugStop::Exited(_)));
    }
    match dbg.run_until_stop() {
        DebugStop::Exited(exit) => assert_eq!(exit, ContextExit::Returned(vec![204])),
        other => panic!("expected Exited from WebGPU debugger, got {other:?}"),
    }
}

#[test]
fn webgpu_domain_session_persists_gpu_objects_across_frames_2839() {
    common::require_adapter();

    let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    data[id.x] = data[id.x] * 2u + 1u;
}
"#;
    let seed: Vec<u8> = [10u32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let storage = buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST;

    let setup_stream = encode_stream(&[
        Command::CreateBuffer {
            id: 1,
            size: 16,
            usage: storage,
        },
        Command::WriteBuffer {
            buffer: 1,
            offset: 0,
            data: &seed,
        },
        Command::CreateShaderModule { id: 2, wgsl },
        Command::CreateComputePipeline {
            id: 3,
            module: 2,
            entry: "main",
        },
        Command::BindGroupLayoutOf {
            id: 4,
            pipeline: 3,
            group: 0,
        },
        Command::CreateBindGroup {
            id: 5,
            layout: 4,
            entries: vec![BindEntry {
                binding: 0,
                resource: Resource::Buffer {
                    id: 1,
                    offset: 0,
                    size: 0,
                },
            }],
        },
    ]);
    let dispatch_stream = encode_stream(&[
        Command::BeginComputePass,
        Command::SetPipeline { pipeline: 3 },
        Command::SetBindGroup { index: 0, group: 5 },
        Command::Dispatch { x: 1, y: 1, z: 1 },
        Command::EndPass,
        Command::Readback {
            buffer: 1,
            offset: 0,
            size: 16,
        },
    ]);

    let h_gpu = temen_ir::handles::pack(0, 1);
    let tid = temen_ir::cap_id::GUEST_IMPL_BASE;
    let setup_len = setup_stream.len();
    let disp_len = dispatch_stream.len();
    let mut m = parse_verified(&format!(
        r#"
memory 16
export 0 func "setup" 0
export 1 func "step" 1
func () -> (i64) {{
block 0 () {{
  vh = i32.const {h_gpu}
  vp = i64.const 32768
  vlen = i64.const {setup_len}
  vrc = call.cap {tid} {sub} (i64, i64) -> (i64) vh (vp, vlen)
  return vrc
}}
}}
func () -> (i64) {{
block 0 () {{
  vh = i32.const {h_gpu}
  vp = i64.const 36864
  vlen = i64.const {disp_len}
  vrc = call.cap {tid} {sub} (i64, i64) -> (i64) vh (vp, vlen)
  vz = i64.const 0
  vbad = i64.ne vrc vz
  br_if vbad 2 () 1 ()
}}
block 1 () {{
  vh = i32.const {h_gpu}
  vbid = i64.const 1
  vout = i64.const 40960
  volen = i64.const 16
  vn = call.cap {tid} {rd} (i64, i64, i64) -> (i64) vh (vbid, vout, volen)
  veagain = i64.const {eagain}
  vpend = i64.eq vn veagain
  br_if vpend 1 () 3 ()
}}
block 2 () {{
  vfail = i64.const -999
  return vfail
}}
block 3 () {{
  vp0 = i64.const 40960
  vp1 = i64.const 40964
  vp2 = i64.const 40968
  vp3 = i64.const 40972
  w0 = i32.load vp0
  w1 = i32.load vp1
  w2 = i32.load vp2
  w3 = i32.load vp3
  s01 = i32.add w0 w1
  s23 = i32.add w2 w3
  s = i32.add s01 s23
  s64 = i64.extend_i32_u s
  return s64
}}
}}
"#,
        sub = op::SUBMIT,
        rd = op::READ,
        eagain = errno::EAGAIN,
    ));
    m.data.push(temen_ir::Data {
        readonly: false,
        offset: 32768,
        bytes: setup_stream,
    });
    m.data.push(temen_ir::Data {
        readonly: false,
        offset: 36864,
        bytes: dispatch_stream,
    });
    temen_verify::verify_module(&m).expect("verify session guest");

    let hub = WebGpuHub::new();
    for (label, mode, eng) in all_engines(&m) {
        let mut sess =
            DomainSession::new(eng, webgpu_run_config(mode, &hub)).expect("DomainSession");
        let r0 = sess.call_export("setup", &[]).expect("setup");
        assert_eq!(r0.exit, ContextExit::Returned(vec![0]), "{label}");
        // Frame 1: [10, 20, 30, 40] -> [21, 41, 61, 81], sum = 204.
        let r1 = sess.call_export("step", &[]).expect("step 1");
        assert_eq!(r1.exit, ContextExit::Returned(vec![204]), "{label}");
        // Frame 2 reuses the exact live GPU buffer + pipeline: [43, 83, 123, 163], sum = 412.
        let r2 = sess.call_export("step", &[]).expect("step 2");
        assert_eq!(r2.exit, ContextExit::Returned(vec![412]), "{label}");
    }
}

#[test]
fn webgpu_nested_child_domain_and_guest_jit_code_origin_2839() {
    common::require_adapter();

    let stream = sample_compute_stream();
    let hub = WebGpuHub::new();

    // ---- 1. Nesting (§14 child granted `"webgpu"` via Instantiator op 0) ----
    let child_mod = Arc::new(webgpu_compute_guest_module(&stream));
    let h_inst = temen_ir::handles::pack(0, 1);
    let h_mod = temen_ir::handles::pack(1, 1);
    let h_bud = temen_ir::handles::pack(2, 1);
    let h_gpu = temen_ir::handles::pack(3, 1);
    let inst_tid = temen_ir::cap_id::INSTANTIATOR;

    let rec = temen_ir::SpawnRec {
        modh: h_mod,
        budget: h_bud,
        grants_ptr: 33024,
        grants_n: 1,
        ..temen_ir::SpawnRec::default()
    }
    .encode();

    // GrantEntry (16 bytes): { name_off: u32, name_len: u32, handle: i32, pad: u32 }
    let mut grant_entry = vec![0u8; 16];
    grant_entry[0..4].copy_from_slice(&33280u32.to_le_bytes());
    grant_entry[4..8].copy_from_slice(&6u32.to_le_bytes());
    grant_entry[8..12].copy_from_slice(&h_gpu.to_le_bytes());

    let mut parent_mod = parse_verified(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh_inst = i32.const {h_inst}
  vrec = i64.const 32768
  vchild = call.cap {inst_tid} 0 (i64) -> (i64) vh_inst (vrec)
  vstatus, vval = call.cap {inst_tid} 1 (i64) -> (i64, i64) vh_inst (vchild)
  return vval
}}
}}
"#
    ));
    parent_mod.data.push(temen_ir::Data {
        readonly: false,
        offset: 32768,
        bytes: rec,
    });
    parent_mod.data.push(temen_ir::Data {
        readonly: false,
        offset: 33024,
        bytes: grant_entry,
    });
    parent_mod.data.push(temen_ir::Data {
        readonly: false,
        offset: 33280,
        bytes: b"webgpu".to_vec(),
    });
    temen_verify::verify_module(&parent_mod).expect("verify parent");

    for (label, mode, eng) in all_engines(&parent_mod) {
        let child_eng = match eng {
            Engine::Bytecode(_) => compile_bytecode(&child_mod).expect("compile child bc"),
            Engine::Cranelift(_) => compile_cranelift(&child_mod).expect("compile child clif"),
        };
        let mut router = CapRouter::new();
        router.route_handle(
            temen_ir::cap_id::GUEST_IMPL_BASE,
            100,
            hub.cap_handler(Surface::None),
        );
        let cfg = RunConfig {
            mode,
            caps: Arc::new(router),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "child_mod".into(),
                    kind: GrantKind::Module(child_eng),
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::Budget(BudgetId(0)),
                },
                InitialGrant {
                    name: "webgpu".into(),
                    kind: GrantKind::Host {
                        type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                        inner_handle: 100,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![204]),
            "nesting {label}"
        );
    }

    // ---- 2. Code Origin (§22 guest-JIT unit invoking `"webgpu"`) ----
    let tid = temen_ir::cap_id::GUEST_IMPL_BASE;
    let stream_len = stream.len();
    let unit_mod = parse_verified(&format!(
        r#"
memory 16
func (i64) -> (i64) {{
block 0 (vh64: i64) {{
  vh = i32.wrap_i64 vh64
  vp = i64.const 32768
  vlen = i64.const {stream_len}
  vrc = call.cap {tid} {sub} (i64, i64) -> (i64) vh (vp, vlen)
  vz = i64.const 0
  vbad = i64.ne vrc vz
  br_if vbad 2 () 1 ()
}}
block 1 () {{
  vh = i32.wrap_i64 vh64
  vbid = i64.const 1
  vout = i64.const 40960
  volen = i64.const 16
  vn = call.cap {tid} {rd} (i64, i64, i64) -> (i64) vh (vbid, vout, volen)
  veagain = i64.const {eagain}
  vpend = i64.eq vn veagain
  br_if vpend 1 () 3 ()
}}
block 2 () {{
  vfail = i64.const -999
  return vfail
}}
block 3 () {{
  vp0 = i64.const 40960
  vp1 = i64.const 40964
  vp2 = i64.const 40968
  vp3 = i64.const 40972
  w0 = i32.load vp0
  w1 = i32.load vp1
  w2 = i32.load vp2
  w3 = i32.load vp3
  s01 = i32.add w0 w1
  s23 = i32.add w2 w3
  s = i32.add s01 s23
  s64 = i64.extend_i32_u s
  return s64
}}
}}
"#,
        sub = op::SUBMIT,
        rd = op::READ,
        eagain = errno::EAGAIN,
    ));
    let unit_blob = temen_encode::encode_module(&unit_mod);
    let h_jit = temen_ir::handles::pack(0, 1);
    let h_code = temen_ir::handles::pack(1, 1);
    let h_gpu_jit = temen_ir::handles::pack(2, 1);
    let jit_tid = temen_ir::cap_id::JIT;
    let mut host_mod = parse_verified(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vjit = i32.const {h_jit}
  vcode = i64.const {h_code}
  vslot = call.cap {jit_tid} 3 (i64) -> (i64) vjit (vcode)
  vs32 = i32.wrap_i64 vslot
  vh = i64.const {h_gpu_jit}
  vr = call.dyn (i64) -> (i64) vs32 (vh)
  return vr
}}
}}
"#
    ));
    host_mod.data.push(temen_ir::Data {
        readonly: false,
        offset: 32768,
        bytes: stream,
    });
    temen_verify::verify_module(&host_mod).expect("verify jit host");

    for (label, mode, eng) in all_engines(&host_mod) {
        let mut router = CapRouter::new();
        router.route_handle(
            temen_ir::cap_id::GUEST_IMPL_BASE,
            100,
            hub.cap_handler(Surface::None),
        );
        let cfg = RunConfig {
            mode,
            caps: Arc::new(router),
            initial_grants: vec![
                InitialGrant {
                    name: "jit".into(),
                    kind: GrantKind::Jit(JitGrantConfig::new(4)),
                },
                InitialGrant {
                    name: "unit".into(),
                    kind: GrantKind::JitCode {
                        jit_name: "jit".into(),
                        blob: unit_blob.clone(),
                        symtab: None,
                    },
                },
                InitialGrant {
                    name: "webgpu".into(),
                    kind: GrantKind::Host {
                        type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                        inner_handle: 100,
                    },
                },
            ],
            ..RunConfig::default()
        };
        let out = run(eng, 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![204]),
            "code_origin {label}"
        );
    }
}

/// `#2838`: `op::WAIT(buffer)` parks the calling guest context until the GPU readback map completes,
/// allowing a single non-polling `op::READ` (no `-EAGAIN` spin loop) across Bytecode Cooperative,
/// Bytecode Parallel, and Cranelift Parallel, and returns `-ENOENT` / `-EINVAL` on invalid waits.
#[test]
fn webgpu_op_wait_parks_without_eagain_polling_2838() {
    common::require_adapter();

    let stream = sample_compute_stream();
    let tid = temen_ir::cap_id::GUEST_IMPL_BASE;
    let self_tid = u32::MAX;
    let stream_len = stream.len();
    let mut m = parse_verified(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vnp = i64.const 32760
  vnl = i64.const 6
  vh = call.cap {self_tid} 2 (i64, i64) -> (i32) vh0 (vnp, vnl)

  ; Negative buffer id -> -EINVAL
  vneg = i64.const -1
  vr_neg = call.cap {tid} {wt} (i64) -> (i64) vh (vneg)
  veinval = i64.const {einval}
  vbad_neg = i64.ne vr_neg veinval
  br_if vbad_neg 1 () 2 (vh)
}}
block 1 () {{
  vf = i64.const -901
  return vf
}}
block 2 (vh: i32) {{
  ; Nonexistent readback -> -ENOENT
  vnone = i64.const 999
  vr_none = call.cap {tid} {wt} (i64) -> (i64) vh (vnone)
  venoent = i64.const {enoent}
  vbad_none = i64.ne vr_none venoent
  br_if vbad_none 3 () 4 (vh)
}}
block 3 () {{
  vf = i64.const -902
  return vf
}}
block 4 (vh: i32) {{
  vp = i64.const 32768
  vlen = i64.const {stream_len}
  vrc = call.cap {tid} {sub} (i64, i64) -> (i64) vh (vp, vlen)
  vz = i64.const 0
  vbad_sub = i64.ne vrc vz
  br_if vbad_sub 5 () 6 (vh)
}}
block 5 () {{
  vf = i64.const -903
  return vf
}}
block 6 (vh: i32) {{
  ; Park until buffer 1 readback arrives, then issue a SINGLE op::READ (no -EAGAIN loop!).
  vbid = i64.const 1
  vw = call.cap {tid} {wt} (i64) -> (i64) vh (vbid)
  vz = i64.const 0
  vbad_w = i64.ne vw vz
  br_if vbad_w 7 () 8 (vh)
}}
block 7 () {{
  vf = i64.const -904
  return vf
}}
block 8 (vh: i32) {{
  vbid = i64.const 1
  vout = i64.const 40960
  volen = i64.const 16
  vn = call.cap {tid} {rd} (i64, i64, i64) -> (i64) vh (vbid, vout, volen)
  v16 = i64.const 16
  vbad_r = i64.ne vn v16
  br_if vbad_r 9 () 10 ()
}}
block 9 () {{
  vf = i64.const -905
  return vf
}}
block 10 () {{
  vp0 = i64.const 40960
  vp1 = i64.const 40964
  vp2 = i64.const 40968
  vp3 = i64.const 40972
  w0 = i32.load vp0
  w1 = i32.load vp1
  w2 = i32.load vp2
  w3 = i32.load vp3
  s01 = i32.add w0 w1
  s23 = i32.add w2 w3
  s = i32.add s01 s23
  s64 = i64.extend_i32_u s
  return s64
}}
}}
"#,
        sub = op::SUBMIT,
        rd = op::READ,
        wt = op::WAIT,
        einval = errno::EINVAL,
        enoent = errno::ENOENT,
    ));
    m.data.push(temen_ir::Data {
        readonly: false,
        offset: 32760,
        bytes: b"webgpu".to_vec(),
    });
    m.data.push(temen_ir::Data {
        readonly: false,
        offset: 32768,
        bytes: stream,
    });
    temen_verify::verify_module(&m).expect("verify op::WAIT guest");

    let hub = WebGpuHub::new();
    for (label, mode, eng) in all_engines(&m) {
        let out = run(eng, 0, &[], webgpu_run_config(mode, &hub));
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![204]),
            "op::WAIT single-shot readback on {label}"
        );
    }
}

/// `#2838`: a §12 guest fiber calling `op::WAIT(buffer)` parks cleanly across the GPU readback
/// without spinning, then completes a single `op::READ` on Bytecode Cooperative, Bytecode Parallel,
/// and Cranelift Parallel.
#[test]
fn webgpu_op_wait_parks_guest_fiber_2838() {
    common::require_adapter();

    let stream = sample_compute_stream();
    let tid = temen_ir::cap_id::GUEST_IMPL_BASE;
    let self_tid = u32::MAX;
    let stream_len = stream.len();
    let mut m = parse_verified(&format!(
        r#"
memory 16
func () -> (i64) {{
block 0 () {{
  vfn = ref.func 1
  vstk = i64.const 4096
  vf = cont.new vfn vstk
  br 1 (vf)
}}
block 1 (vf: i64) {{
  varg = i64.const 0
  vtag, vval = cont.resume.block vf varg
  vpark = i32.const 3
  vis_park = i32.eq vtag vpark
  br_if vis_park 1 (vf) 2 (vtag, vval)
}}
block 2 (vtag: i32, vval: i64) {{
  vret = i32.const 1
  vbad = i32.ne vtag vret
  br_if vbad 3 () 4 (vval)
}}
block 3 () {{
  vfail = i64.const -997
  return vfail
}}
block 4 (vval: i64) {{
  return vval
}}
}}
func (i64, i64) -> (i64) {{
block 0 (va: i64, vb: i64) {{
  vh0 = i32.const 0
  vnp = i64.const 32760
  vnl = i64.const 6
  vh = call.cap {self_tid} 2 (i64, i64) -> (i32) vh0 (vnp, vnl)
  vp = i64.const 32768
  vlen = i64.const {stream_len}
  vrc = call.cap {tid} {sub} (i64, i64) -> (i64) vh (vp, vlen)
  vbid = i64.const 1
  vw = call.cap {tid} {wt} (i64) -> (i64) vh (vbid)
  vout = i64.const 40960
  volen = i64.const 16
  vn = call.cap {tid} {rd} (i64, i64, i64) -> (i64) vh (vbid, vout, volen)
  v16 = i64.const 16
  vbad = i64.ne vn v16
  br_if vbad 1 () 2 ()
}}
block 1 () {{
  vfail = i64.const -998
  return vfail
}}
block 2 () {{
  vp0 = i64.const 40960
  vp1 = i64.const 40964
  vp2 = i64.const 40968
  vp3 = i64.const 40972
  w0 = i32.load vp0
  w1 = i32.load vp1
  w2 = i32.load vp2
  w3 = i32.load vp3
  s01 = i32.add w0 w1
  s23 = i32.add w2 w3
  s = i32.add s01 s23
  s64 = i64.extend_i32_u s
  return s64
}}
}}
"#,
        sub = op::SUBMIT,
        rd = op::READ,
        wt = op::WAIT,
    ));
    m.data.push(temen_ir::Data {
        readonly: false,
        offset: 32760,
        bytes: b"webgpu".to_vec(),
    });
    m.data.push(temen_ir::Data {
        readonly: false,
        offset: 32768,
        bytes: stream,
    });
    temen_verify::verify_module(&m).expect("verify fiber op::WAIT guest");

    let hub = WebGpuHub::new();
    for (label, mode, eng) in all_engines(&m) {
        let out = run(eng, 0, &[], webgpu_run_config(mode, &hub));
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![204]),
            "fiber op::WAIT on {label}"
        );
    }
}
