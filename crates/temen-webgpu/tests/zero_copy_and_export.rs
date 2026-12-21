//! End-to-end lavapipe tests for:
//! - `#3329`: Out-of-band `WriteBufferFromGuest` & `WriteTextureFromGuest` uploads (pixel-exact
//!   parity with inline writes, 1080p/1 MiB upload benchmark, bounds/overflow/hole negative tests).
//! - `#3330`: Capability-scoped cross-domain read-only offscreen texture export/import via
//!   `WebGpuHub`, `Instantiator.spawn`, and `ValType::Cap` `child_offer` (zero CPU readback,
//!   producer-exit fault isolation, read-only enforcement, revocation, and handle forgery traps).

#[allow(dead_code)]
mod common;

use std::sync::Arc;
use std::time::Instant;

use temen_gpu::command::*;
use temen_gpu::enums::*;
use temen_gpu::{errno, op, tex_op, Encoder, Gpu, TextureFormat, Window};
use temen_ir::{cap_id, SpawnRec, SPAWN_REC_LEN};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as runtime_run, CapRouter, Engine, GrantKind,
    InitialGrant, RunConfig, RunMode,
};
use temen_webgpu::{Frames, Size, Surface, WebGpuHub, Wgpu};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

struct VecWindow {
    mem: Vec<u8>,
    /// Optional unmapped hole `[start, end)` simulating a sparse reservation gap.
    hole: Option<(u64, u64)>,
}

impl VecWindow {
    fn new(size: usize) -> Self {
        Self {
            mem: vec![0u8; size],
            hole: None,
        }
    }

    fn hits_hole(&self, ptr: u64, len: u64) -> bool {
        let Some((hs, he)) = self.hole else {
            return false;
        };
        let Some(end) = ptr.checked_add(len) else {
            return true;
        };
        len > 0 && ptr < he && end > hs
    }
}

impl Window for VecWindow {
    fn read(&mut self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        if self.hits_hole(ptr, len) {
            return None;
        }
        let end = usize::try_from(ptr.checked_add(len)?).ok()?;
        let start = usize::try_from(ptr).ok()?;
        self.mem.get(start..end).map(|s| s.to_vec())
    }

    fn write(&mut self, ptr: u64, bytes: &[u8]) -> Option<()> {
        if self.hits_hole(ptr, bytes.len() as u64) {
            return None;
        }
        let start = usize::try_from(ptr).ok()?;
        let end = start.checked_add(bytes.len())?;
        self.mem.get_mut(start..end)?.copy_from_slice(bytes);
        Some(())
    }

    fn read_into(&mut self, ptr: u64, dst: &mut [u8]) -> Option<()> {
        if self.hits_hole(ptr, dst.len() as u64) {
            return None;
        }
        let start = usize::try_from(ptr).ok()?;
        let end = start.checked_add(dst.len())?;
        dst.copy_from_slice(self.mem.get(start..end)?);
        Some(())
    }

    fn check_range(&mut self, ptr: u64, len: u64) -> bool {
        if self.hits_hole(ptr, len) {
            return false;
        }
        ptr.checked_add(len)
            .is_some_and(|end| end <= self.mem.len() as u64)
    }
}

fn encode_cmds(cmds: &[Command<'_>]) -> Vec<u8> {
    let mut e = Encoder::new();
    for c in cmds {
        e.push(c);
    }
    e.bytes
}

/// Formats raw bytes as a Temen text `data` escape literal (`"..."`).
fn ir_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 4 + 2);
    out.push('"');
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(out, "\\x{b:02x}");
    }
    out.push('"');
    out
}

fn parse_verified(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e}\n{src}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e:?}\n{src}"));
    m
}

fn compile_engine(m: &temen_ir::Module, jit: bool) -> Engine {
    if jit {
        compile_cranelift(m).expect("compile_cranelift")
    } else {
        compile_bytecode(m).expect("compile_bytecode")
    }
}

fn render_textured_quad_wgsl() -> &'static str {
    r#"
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex fn vs(@location(0) p: vec2<f32>, @location(1) uv: vec2<f32>) -> VsOut {
  var o: VsOut;
  o.pos = vec4<f32>(p, 0.0, 1.0);
  o.uv = uv;
  return o;
}
@group(0) @binding(0) var s: sampler;
@group(0) @binding(1) var t: texture_2d<f32>;
@fragment fn fs(v: VsOut) -> @location(0) vec4<f32> {
  return textureSample(t, s, v.uv);
}
"#
}

// ---------------------------------------------------------------------------
// #3329 Tests: Out-of-band guest-memory uploads
// ---------------------------------------------------------------------------

#[test]
fn out_of_band_guest_uploads_parity_and_negative_bounds() {
    common::require_adapter();

    let w = 64u32;
    let h = 64u32;
    let mut pixels = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            pixels[i] = ((x * 4) & 0xFF) as u8;
            pixels[i + 1] = ((y * 4) & 0xFF) as u8;
            pixels[i + 2] = ((x ^ y) * 3) as u8;
            pixels[i + 3] = 0xFF;
        }
    }
    // Fullscreen quad as 2 triangles: [x, y, u, v] f32 * 6 vertices = 96 bytes.
    let verts: [f32; 24] = [
        -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0, 1.0, 1.0,
        1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 0.0,
    ];
    let vert_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_le_bytes()).collect();

    let run_case = |use_from_guest: bool| -> Vec<u8> {
        let frames = Frames::default();
        let surface = Surface::Offscreen {
            size: Size::new(w, h),
            format: TextureFormat::Rgba8Unorm,
            frames: frames.clone(),
        };
        let mut gpu = Gpu::new(Wgpu::new(surface));
        let mut win = VecWindow::new(256 * 1024);
        let vert_off = 65536u64;
        let tex_off = 131072u64;
        win.mem[vert_off as usize..vert_off as usize + vert_bytes.len()]
            .copy_from_slice(&vert_bytes);
        win.mem[tex_off as usize..tex_off as usize + pixels.len()].copy_from_slice(&pixels);

        let mut cmds = vec![
            Command::CreateBuffer {
                id: 1,
                size: vert_bytes.len() as u64,
                usage: buffer_usage::VERTEX | buffer_usage::COPY_DST,
            },
            Command::CreateTexture(Texture {
                id: 2,
                format: TextureFormat::Rgba8Unorm,
                usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST,
                dimension: TextureDimension::D2,
                size: [w, h, 1],
                mips: 1,
                samples: 1,
            }),
            Command::CreateView { id: 3, texture: 2 },
            Command::CreateSampler(Sampler {
                id: 4,
                address: [AddressMode::ClampToEdge; 3],
                mag: FilterMode::Nearest,
                min: FilterMode::Nearest,
                mipmap: FilterMode::Nearest,
                compare: None,
                anisotropy: 1,
                lod_min: 0.0,
                lod_max: 32.0,
            }),
            Command::CreateShaderModule {
                id: 5,
                wgsl: render_textured_quad_wgsl(),
            },
            Command::CreateRenderPipeline(RenderPipeline {
                id: 6,
                module: 5,
                vertex: "vs",
                fragment: "fs",
                topology: Topology::TriangleList,
                strip_index_format: None,
                front_face: FrontFace::Ccw,
                cull: None,
                samples: 1,
                buffers: vec![VertexBuffer {
                    stride: 16,
                    step: StepMode::Vertex,
                    attributes: vec![
                        VertexAttribute {
                            format: VertexFormat::Float32x2,
                            location: 0,
                            offset: 0,
                        },
                        VertexAttribute {
                            format: VertexFormat::Float32x2,
                            location: 1,
                            offset: 8,
                        },
                    ],
                }],
                targets: vec![ColorTarget {
                    format: TextureFormat::Rgba8Unorm,
                    write_mask: color_write::ALL,
                    blend: None,
                }],
            }),
            Command::BindGroupLayoutOf {
                id: 7,
                pipeline: 6,
                group: 0,
            },
            Command::CreateBindGroup {
                id: 8,
                layout: 7,
                entries: vec![
                    BindEntry {
                        binding: 0,
                        resource: Resource::Sampler(4),
                    },
                    BindEntry {
                        binding: 1,
                        resource: Resource::View(3),
                    },
                ],
            },
        ];
        if use_from_guest {
            cmds.push(Command::WriteBufferFromGuest {
                buffer: 1,
                offset: 0,
                guest_ptr: vert_off,
                len: vert_bytes.len() as u64,
            });
            cmds.push(Command::WriteTextureFromGuest {
                texture: TextureCopy {
                    texture: 2,
                    mip: 0,
                    origin: [0, 0, 0],
                },
                size: [w, h, 1],
                bytes_per_row: w * 4,
                rows_per_image: h,
                guest_ptr: tex_off,
                len: pixels.len() as u64,
            });
        } else {
            cmds.push(Command::WriteBuffer {
                buffer: 1,
                offset: 0,
                data: &vert_bytes,
            });
            cmds.push(Command::WriteTexture {
                texture: TextureCopy {
                    texture: 2,
                    mip: 0,
                    origin: [0, 0, 0],
                },
                size: [w, h, 1],
                bytes_per_row: w * 4,
                rows_per_image: h,
                data: &pixels,
            });
        }
        cmds.extend([
            Command::Acquire {
                texture: 9,
                view: 10,
            },
            Command::BeginRenderPass {
                colors: vec![ColorAttachment {
                    view: 10,
                    resolve: None,
                    load: LoadOp::Clear,
                    store: StoreOp::Store,
                    clear: [0.0, 0.0, 0.0, 1.0],
                }],
            },
            Command::SetPipeline { pipeline: 6 },
            Command::SetBindGroup { index: 0, group: 8 },
            Command::SetVertexBuffer {
                slot: 0,
                buffer: 1,
                offset: 0,
                size: 0,
            },
            Command::Draw {
                vertices: 6,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            Command::EndPass,
            Command::Present {
                texture: 9,
                view: 10,
            },
        ]);

        let stream = encode_cmds(&cmds);
        win.mem[..stream.len()].copy_from_slice(&stream);
        assert_eq!(
            gpu.call(op::SUBMIT, &[0, stream.len() as i64], Some(&mut win)),
            0,
            "submit failed"
        );
        let mut err_buf = [0u8; 256];
        let err_len = gpu.call(op::ERROR, &[16, 256], Some(&mut win));
        assert_eq!(err_len, 0, "unexpected GPU error");
        let _ = &mut err_buf;

        // Negative bounds & sparse-hole tests on the live device (must fail closed, never panic,
        // and leave the device healthy).
        if use_from_guest {
            let neg_cases: Vec<(Vec<Command<'_>>, i64)> = vec![
                // OOB past end of guest window -> EFAULT
                (
                    vec![Command::WriteBufferFromGuest {
                        buffer: 1,
                        offset: 0,
                        guest_ptr: (win.mem.len() - 8) as u64,
                        len: 16,
                    }],
                    errno::EFAULT,
                ),
                // Overflowing ptr + len -> EINVAL
                (
                    vec![Command::WriteBufferFromGuest {
                        buffer: 1,
                        offset: 0,
                        guest_ptr: u64::MAX - 4,
                        len: 16,
                    }],
                    errno::EINVAL,
                ),
                // Zero len -> EINVAL
                (
                    vec![Command::WriteTextureFromGuest {
                        texture: TextureCopy {
                            texture: 2,
                            mip: 0,
                            origin: [0, 0, 0],
                        },
                        size: [1, 1, 1],
                        bytes_per_row: 4,
                        rows_per_image: 1,
                        guest_ptr: tex_off,
                        len: 0,
                    }],
                    errno::EINVAL,
                ),
                // Over MAX_STREAM -> EINVAL
                (
                    vec![Command::WriteTextureFromGuest {
                        texture: TextureCopy {
                            texture: 2,
                            mip: 0,
                            origin: [0, 0, 0],
                        },
                        size: [1, 1, 1],
                        bytes_per_row: 4,
                        rows_per_image: 1,
                        guest_ptr: tex_off,
                        len: (MAX_STREAM as u64) + 8,
                    }],
                    errno::EINVAL,
                ),
            ];
            for (bad_cmds, want) in neg_cases {
                let s = encode_cmds(&bad_cmds);
                win.mem[..s.len()].copy_from_slice(&s);
                assert_eq!(
                    gpu.call(op::SUBMIT, &[0, s.len() as i64], Some(&mut win)),
                    want
                );
                // Drain recorded error string.
                let n = gpu.call(op::ERROR, &[4096, 256], Some(&mut win));
                assert!(n > 0);
            }

            // Sparse hole in the middle of a multi-page texture range -> EFAULT before running
            // any command (buffer id 77 must NOT be created in Session!).
            win.hole = Some((tex_off + 8192, tex_off + 12288));
            let hole_stream = encode_cmds(&[
                Command::CreateBuffer {
                    id: 77,
                    size: 64,
                    usage: buffer_usage::COPY_DST,
                },
                Command::WriteTextureFromGuest {
                    texture: TextureCopy {
                        texture: 2,
                        mip: 0,
                        origin: [0, 0, 0],
                    },
                    size: [w, h, 1],
                    bytes_per_row: w * 4,
                    rows_per_image: h,
                    guest_ptr: tex_off,
                    len: pixels.len() as u64,
                },
            ]);
            win.mem[..hole_stream.len()].copy_from_slice(&hole_stream);
            assert_eq!(
                gpu.call(op::SUBMIT, &[0, hole_stream.len() as i64], Some(&mut win)),
                errno::EFAULT
            );
            assert_eq!(
                gpu.session.kind(77),
                None,
                "sparse-hole EFAULT must not mutate Session"
            );
            win.hole = None;
            let _ = gpu.call(op::ERROR, &[4096, 256], Some(&mut win));

            // Unaligned 3-byte WriteBufferFromGuest must report a WebGPU validation error without
            // panicking the host, and leave the device healthy for a subsequent aligned write.
            let unaligned = encode_cmds(&[Command::WriteBufferFromGuest {
                buffer: 1,
                offset: 0,
                guest_ptr: vert_off,
                len: 3,
            }]);
            win.mem[..unaligned.len()].copy_from_slice(&unaligned);
            assert_eq!(
                gpu.call(op::SUBMIT, &[0, unaligned.len() as i64], Some(&mut win)),
                0
            );
            assert!(
                gpu.call(op::ERROR, &[4096, 256], Some(&mut win)) > 0,
                "unaligned WriteBufferFromGuest must surface wgpu validation error"
            );
            let good_again = encode_cmds(&[Command::WriteBufferFromGuest {
                buffer: 1,
                offset: 0,
                guest_ptr: vert_off,
                len: vert_bytes.len() as u64,
            }]);
            win.mem[..good_again.len()].copy_from_slice(&good_again);
            assert_eq!(
                gpu.call(op::SUBMIT, &[0, good_again.len() as i64], Some(&mut win)),
                0
            );
            assert_eq!(gpu.call(op::ERROR, &[4096, 256], Some(&mut win)), 0);
        }

        let (count, frame) = frames.last();
        assert_eq!(count, 1);
        frame.unwrap().texels
    };

    let inline_texels = run_case(false);
    let oob_texels = run_case(true);
    assert_eq!(
        inline_texels, oob_texels,
        "WriteBufferFromGuest + WriteTextureFromGuest must match inline uploads pixel-for-pixel"
    );
}

#[test]
fn bench_inline_vs_out_of_band_1080p_and_1mib_buffer() {
    common::require_adapter();

    let (w, h) = (1920u32, 1080u32);
    let tex_bytes = (w * h * 4) as usize; // ~8.29 MiB
    let buf_bytes = 1usize << 20; // 1 MiB
    let mut win = VecWindow::new(28 << 20);
    let stream_off = 0u64;
    let buf_off = (12usize << 20) as u64;
    let tex_off = (14usize << 20) as u64;
    for (i, b) in win.mem[buf_off as usize..buf_off as usize + buf_bytes]
        .iter_mut()
        .enumerate()
    {
        *b = (i as u8).wrapping_mul(31).wrapping_add(7);
    }
    for (i, b) in win.mem[tex_off as usize..tex_off as usize + tex_bytes]
        .iter_mut()
        .enumerate()
    {
        *b = (i as u8).wrapping_mul(17).wrapping_add(3);
    }

    let mut gpu = Gpu::new(Wgpu::new(Surface::None));
    let setup = encode_cmds(&[
        Command::CreateBuffer {
            id: 1,
            size: buf_bytes as u64,
            usage: buffer_usage::COPY_DST | buffer_usage::COPY_SRC,
        },
        Command::CreateTexture(Texture {
            id: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING,
            dimension: TextureDimension::D2,
            size: [w, h, 1],
            mips: 1,
            samples: 1,
        }),
    ]);
    assert_eq!(gpu.submit(&setup), 0);

    // Warm up one iteration on both paths so lazy staging belts & scratch buffers are steady-state.
    let iters = 5u32;
    let mut inline_stream_len = 0usize;
    let mut run_inline = |gpu: &mut Gpu<Wgpu>, win: &mut VecWindow| {
        let s = encode_cmds(&[
            Command::WriteBuffer {
                buffer: 1,
                offset: 0,
                data: &win.mem[buf_off as usize..buf_off as usize + buf_bytes],
            },
            Command::WriteTexture {
                texture: TextureCopy {
                    texture: 2,
                    mip: 0,
                    origin: [0, 0, 0],
                },
                size: [w, h, 1],
                bytes_per_row: w * 4,
                rows_per_image: h,
                data: &win.mem[tex_off as usize..tex_off as usize + tex_bytes],
            },
        ]);
        inline_stream_len = s.len();
        win.mem[stream_off as usize..stream_off as usize + s.len()].copy_from_slice(&s);
        assert_eq!(
            gpu.call(op::SUBMIT, &[stream_off as i64, s.len() as i64], Some(win)),
            0
        );
    };
    let mut oob_stream_len = 0usize;
    let mut run_oob = |gpu: &mut Gpu<Wgpu>, win: &mut VecWindow| {
        let s = encode_cmds(&[
            Command::WriteBufferFromGuest {
                buffer: 1,
                offset: 0,
                guest_ptr: buf_off,
                len: buf_bytes as u64,
            },
            Command::WriteTextureFromGuest {
                texture: TextureCopy {
                    texture: 2,
                    mip: 0,
                    origin: [0, 0, 0],
                },
                size: [w, h, 1],
                bytes_per_row: w * 4,
                rows_per_image: h,
                guest_ptr: tex_off,
                len: tex_bytes as u64,
            },
        ]);
        oob_stream_len = s.len();
        win.mem[stream_off as usize..stream_off as usize + s.len()].copy_from_slice(&s);
        assert_eq!(
            gpu.call(op::SUBMIT, &[stream_off as i64, s.len() as i64], Some(win)),
            0
        );
    };

    run_inline(&mut gpu, &mut win);
    run_oob(&mut gpu, &mut win);

    let t_inline = Instant::now();
    for _ in 0..iters {
        run_inline(&mut gpu, &mut win);
    }
    let dt_inline = t_inline.elapsed();

    let t_oob = Instant::now();
    for _ in 0..iters {
        run_oob(&mut gpu, &mut win);
    }
    let dt_oob = t_oob.elapsed();

    // Verify the 1 MiB buffer upload matches byte-for-byte via Readback.
    let rb = encode_cmds(&[Command::Readback {
        buffer: 1,
        offset: 0,
        size: buf_bytes as u64,
    }]);
    assert_eq!(gpu.submit(&rb), 0);
    let mut got = vec![0u8; buf_bytes];
    loop {
        let r = gpu.call(op::READ, &[1, 0, buf_bytes as i64], Some(&mut win));
        if r == errno::EAGAIN {
            continue;
        }
        assert_eq!(r, buf_bytes as i64);
        got.copy_from_slice(&win.mem[..buf_bytes]);
        break;
    }
    assert_eq!(
        got,
        &win.mem[buf_off as usize..buf_off as usize + buf_bytes]
    );
    assert!(
        oob_stream_len <= 128 && inline_stream_len > 9_000_000,
        "expected tiny out-of-band stream ({oob_stream_len} B) vs multi-MiB inline ({inline_stream_len} B)"
    );
    eprintln!(
        "#3329 upload bench ({iters}x 1MiB buf + 1080p RGBA tex): inline={dt_inline:?} ({inline_stream_len} B/stream), from_guest={dt_oob:?} ({oob_stream_len} B/stream)"
    );
}

// ---------------------------------------------------------------------------
// #3330 Tests: Cross-domain capability-scoped read-only texture export/import
// ---------------------------------------------------------------------------

/// Builds the producer's command stream: creates a 32x32 `RENDER_ATTACHMENT | TEXTURE_BINDING`
/// offscreen texture (id 1) and view (id 2), renders a solid RGBA color `(0x22, 0xCC, 0x66, 0xFF)`
/// into it via a fullscreen triangle WGSL pass.
fn producer_render_stream() -> Vec<u8> {
    let wgsl = r#"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let x = f32((i & 1u) * 4u) - 1.0;
  let y = f32((i & 2u) * 2u) - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
  return vec4<f32>(34.0 / 255.0, 204.0 / 255.0, 102.0 / 255.0, 1.0);
}
"#;
    encode_cmds(&[
        Command::CreateTexture(Texture {
            id: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
            dimension: TextureDimension::D2,
            size: [32, 32, 1],
            mips: 1,
            samples: 1,
        }),
        Command::CreateView { id: 2, texture: 1 },
        Command::CreateShaderModule { id: 3, wgsl },
        Command::CreateRenderPipeline(RenderPipeline {
            id: 4,
            module: 3,
            vertex: "vs",
            fragment: "fs",
            topology: Topology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull: None,
            samples: 1,
            buffers: vec![],
            targets: vec![ColorTarget {
                format: TextureFormat::Rgba8Unorm,
                write_mask: color_write::ALL,
                blend: None,
            }],
        }),
        Command::BeginRenderPass {
            colors: vec![ColorAttachment {
                view: 2,
                resolve: None,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear: [0.0, 0.0, 0.0, 1.0],
            }],
        },
        Command::SetPipeline { pipeline: 4 },
        Command::Draw {
            vertices: 3,
            instances: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        Command::EndPass,
    ])
}

/// Builds the compositor's command stream: samples imported texture view `11` via WGSL
/// `textureSample` into the acquired offscreen surface and presents it (0 CPU readback).
fn compositor_draw_stream() -> Vec<u8> {
    let wgsl = r#"
struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};
@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
  var o: VsOut;
  let x = f32((i & 1u) * 4u) - 1.0;
  let y = f32((i & 2u) * 2u) - 1.0;
  o.pos = vec4<f32>(x, y, 0.0, 1.0);
  o.uv = vec2<f32>(clamp(x * 0.5 + 0.5, 0.0, 1.0), clamp(0.5 - y * 0.5, 0.0, 1.0));
  return o;
}
@group(0) @binding(0) var s: sampler;
@group(0) @binding(1) var t: texture_2d<f32>;
@fragment fn fs(v: VsOut) -> @location(0) vec4<f32> {
  return textureSample(t, s, v.uv);
}
"#;
    encode_cmds(&[
        Command::CreateSampler(Sampler {
            id: 1,
            address: [AddressMode::ClampToEdge; 3],
            mag: FilterMode::Nearest,
            min: FilterMode::Nearest,
            mipmap: FilterMode::Nearest,
            compare: None,
            anisotropy: 1,
            lod_min: 0.0,
            lod_max: 32.0,
        }),
        Command::CreateShaderModule { id: 2, wgsl },
        Command::CreateRenderPipeline(RenderPipeline {
            id: 3,
            module: 2,
            vertex: "vs",
            fragment: "fs",
            topology: Topology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull: None,
            samples: 1,
            buffers: vec![],
            targets: vec![ColorTarget {
                format: TextureFormat::Rgba8Unorm,
                write_mask: color_write::ALL,
                blend: None,
            }],
        }),
        Command::BindGroupLayoutOf {
            id: 4,
            pipeline: 3,
            group: 0,
        },
        Command::CreateBindGroup {
            id: 5,
            layout: 4,
            entries: vec![
                BindEntry {
                    binding: 0,
                    resource: Resource::Sampler(1),
                },
                BindEntry {
                    binding: 1,
                    resource: Resource::View(11),
                },
            ],
        },
        Command::Acquire {
            texture: 20,
            view: 21,
        },
        Command::BeginRenderPass {
            colors: vec![ColorAttachment {
                view: 21,
                resolve: None,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear: [0.0, 0.0, 0.0, 1.0],
            }],
        },
        Command::SetPipeline { pipeline: 3 },
        Command::SetBindGroup { index: 0, group: 5 },
        Command::Draw {
            vertices: 3,
            instances: 1,
            first_vertex: 0,
            first_instance: 0,
        },
        Command::EndPass,
        Command::Present {
            texture: 20,
            view: 21,
        },
    ])
}

#[test]
fn cross_domain_readonly_texture_export_import_and_security() {
    common::require_adapter();

    let prod_stream = producer_render_stream();
    let comp_stream = compositor_draw_stream();
    // Forbidden streams the compositor must see refused with -EINVAL (read-only imported texture).
    let forbid_write = encode_cmds(&[Command::WriteTexture {
        texture: TextureCopy {
            texture: 10,
            mip: 0,
            origin: [0, 0, 0],
        },
        size: [1, 1, 1],
        bytes_per_row: 4,
        rows_per_image: 1,
        data: &[0xFF; 4],
    }]);
    let forbid_render = encode_cmds(&[
        Command::BeginRenderPass {
            colors: vec![ColorAttachment {
                view: 11,
                resolve: None,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear: [1.0, 0.0, 0.0, 1.0],
            }],
        },
        Command::EndPass,
    ]);
    let forbid_derived_render = encode_cmds(&[
        Command::CreateView {
            id: 12,
            texture: 10,
        },
        Command::BeginRenderPass {
            colors: vec![ColorAttachment {
                view: 12,
                resolve: None,
                load: LoadOp::Clear,
                store: StoreOp::Store,
                clear: [1.0, 0.0, 0.0, 1.0],
            }],
        },
        Command::EndPass,
    ]);

    let host_tid = cap_id::GUEST_IMPL_BASE;
    let producer_ir = format!(
        r#"
memory 18
type 0 () -> (cap)
type 1 interface {{ export_tex: 0 }}
export 0 interface "gpu_out" 1 {{ 1 }}
data 32768 "webgpu"
data 36864 {prod_data}
func () -> (i64) {{
block 0 () {{
  ; Serve exactly one `export_tex()` request, then exit (dropping producer's Wgpu session!).
  vh0 = i32.const 0
  vn = svc.wait vh0
  return vn
}}
}}
func () -> (cap) {{
block 0 () {{
  vh0 = i32.const 0
  vp = i64.const 32768
  vl = i64.const 6
  vgpu = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp, vl)
  vs = i64.const 36864
  vslen = i64.const {prod_len}
  vr = call.cap {host_tid} {op_submit} (i64, i64) -> (i64) vgpu (vs, vslen)
  v1 = i64.const 1
  vtex = call.cap {host_tid} {op_export} (i64) -> (i64) vgpu (v1)
  vcap = i32.wrap_i64 vtex
  return vcap
}}
}}
"#,
        prod_data = ir_bytes(&prod_stream),
        prod_len = prod_stream.len(),
        op_submit = op::SUBMIT,
        op_export = op::EXPORT_TEXTURE,
    );

    let compositor_ir = format!(
        r#"
memory 18
data 32768 "webgpu"
data 32784 "client_tex"
data 36864 {comp_data}
data 45056 {forbid_write_data}
data 45568 {forbid_render_data}
data 46080 {forbid_derived_data}
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vpg = i64.const 32768
  vlg = i64.const 6
  vgpu = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpg, vlg)
  vpt = i64.const 32784
  vlt = i64.const 10
  vtex = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpt, vlt)

  ; 1. Query tex_op::INFO into offset 32800 -> {{w=32, h=32, fmt=3 (Rgba8Unorm), flags=0}}
  vinfo = i64.const 32800
  vr_info = call.cap {host_tid} {tex_info} (i64) -> (i64) vtex (vinfo)
  vw = i32.load vinfo offset=0
  vh = i32.load vinfo offset=4
  vfmt = i32.load vinfo offset=8
  vflg = i32.load vinfo offset=12

  ; 2. Stage read-only texture for this domain & import as (tex=10, view=11).
  vticket = call.cap {host_tid} {tex_stage} () -> (i64) vtex ()
  v10 = i64.const 10
  v11 = i64.const 11
  vr_imp = call.cap {host_tid} {op_import} (i64, i64, i64) -> (i64) vgpu (vticket, v10, v11)

  ; 3. Negative security checks:
  ;    - forged ticket -> -ENOENT (-2)
  vbad_t = i64.const 999999
  v20 = i64.const 20
  v21 = i64.const 21
  vr_forged = call.cap {host_tid} {op_import} (i64, i64, i64) -> (i64) vgpu (vbad_t, v20, v21)
  ;    - re-exporting imported texture 10 -> -EINVAL (-22)
  vr_reexp = call.cap {host_tid} {op_export} (i64) -> (i64) vgpu (v10)
  ;    - WriteTexture into imported texture 10 -> -EINVAL (-22)
  vfw = i64.const 45056
  vfwl = i64.const {fw_len}
  vr_fw = call.cap {host_tid} {op_submit} (i64, i64) -> (i64) vgpu (vfw, vfwl)
  ;    - BeginRenderPass targeting imported view 11 -> -EINVAL (-22)
  vfr = i64.const 45568
  vfrl = i64.const {fr_len}
  vr_fr = call.cap {host_tid} {op_submit} (i64, i64) -> (i64) vgpu (vfr, vfrl)
  ;    - CreateView(12, 10) + BeginRenderPass targeting derived view 12 -> -EINVAL (-22)
  vfd = i64.const 46080
  vfdl = i64.const {fd_len}
  vr_fd = call.cap {host_tid} {op_submit} (i64, i64) -> (i64) vgpu (vfd, vfdl)
  ; Drain error buffer so draw starts clean.
  verr = i64.const 33000
  vecap = i64.const 256
  ve0 = call.cap {host_tid} {op_error} (i64, i64) -> (i64) vgpu (verr, vecap)

  ; 4. Composite imported texture view 11 onto acquired offscreen surface and present!
  vcs = i64.const 36864
  vcsl = i64.const {comp_len}
  vr_draw = call.cap {host_tid} {op_submit} (i64, i64) -> (i64) vgpu (vcs, vcsl)
  ve1 = call.cap {host_tid} {op_error} (i64, i64) -> (i64) vgpu (verr, vecap)

  ; Pack a checksum proving every check returned its exact expected value.
  v0 = i64.const 0
  v32 = i32.const 32
  v3 = i32.const 3
  v0_32 = i32.const 0
  vm2 = i64.const -2
  vm22 = i64.const -22
  c0 = i64.eq vr_info v0
  c1 = i32.eq vw v32
  c2 = i32.eq vh v32
  c3 = i32.eq vfmt v3
  c4 = i32.eq vflg v0_32
  c5 = i64.eq vr_imp v0
  c6 = i64.eq vr_forged vm2
  c7 = i64.eq vr_reexp vm22
  c8 = i64.eq vr_fw vm22
  c9 = i64.eq vr_fr vm22
  c10 = i64.eq vr_fd vm22
  c11 = i64.eq vr_draw v0
  c12 = i64.eq ve1 v0
  a0 = i32.and c0 c1
  a1 = i32.and a0 c2
  a2 = i32.and a1 c3
  a3 = i32.and a2 c4
  a4 = i32.and a3 c5
  a5 = i32.and a4 c6
  a6 = i32.and a5 c7
  a7 = i32.and a6 c8
  a8 = i32.and a7 c9
  a9 = i32.and a8 c10
  a10 = i32.and a9 c11
  a11 = i32.and a10 c12
  vout = i64.extend_i32_u a11
  return vout
}}
}}
"#,
        comp_data = ir_bytes(&comp_stream),
        comp_len = comp_stream.len(),
        forbid_write_data = ir_bytes(&forbid_write),
        fw_len = forbid_write.len(),
        forbid_render_data = ir_bytes(&forbid_render),
        fr_len = forbid_render.len(),
        forbid_derived_data = ir_bytes(&forbid_derived_render),
        fd_len = forbid_derived_render.len(),
        tex_info = tex_op::INFO,
        tex_stage = tex_op::STAGE,
        op_import = op::IMPORT_TEXTURE,
        op_export = op::EXPORT_TEXTURE,
        op_submit = op::SUBMIT,
        op_error = op::ERROR,
    );

    // Parent module:
    //   1. Spawns Producer granting `webgpu_prod` as `"webgpu"`.
    //   2. Calls Producer's `child_offer(prod, 0).export_tex() -> (cap)` (ValType::Cap!).
    //   3. Joins Producer (so Producer has fully exited & dropped its Wgpu session!).
    //   4. Spawns Compositor granting `webgpu_comp` as `"webgpu"` AND `h_tex` as `"client_tex"`.
    //   5. Joins Compositor and returns Compositor's exit value (must be 1).
    let make_rec = |grants_ptr: u64, grants_n: u64| -> Vec<u8> {
        SpawnRec {
            size_log2: 0,
            pager: u32::MAX,
            modh: 0,
            budget: 0,
            grants_ptr,
            grants_n,
            args: (0, 0),
            region: -1,
            child_off: 0,
        }
        .encode()
    };
    let rec_prod = make_rec(40960, 1);
    let rec_comp = make_rec(41024, 2);
    assert_eq!(rec_prod.len(), SPAWN_REC_LEN);

    let parent_ir = format!(
        r#"
memory 18
type 0 () -> (cap)
type 1 interface {{ export_tex: 0 }}
data 32768 "inst"
data 32784 "budget"
data 32800 "producer"
data 32816 "compositor"
data 32832 "webgpu_prod"
data 32848 "webgpu_comp"
data 32864 "webgpu"
data 32880 "client_tex"
data 36864 {rec_prod_data}
data 36992 {rec_comp_data}
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vz32 = i32.const 0
  vz64 = i64.const 0

  vpi = i64.const 32768
  vli = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpi, vli)

  vpb = i64.const 32784
  vlb = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpb, vlb)

  vpmp = i64.const 32800
  vlmp = i64.const 8
  vm_prod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpmp, vlmp)

  vpmc = i64.const 32816
  vlmc = i64.const 10
  vm_comp = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpmc, vlmc)

  vpgp = i64.const 32832
  vlgp = i64.const 11
  vg_prod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpgp, vlgp)

  vpgc = i64.const 32848
  vlgc = i64.const 11
  vg_comp = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpgc, vlgc)

  ; Patch producer SpawnRec (at 36864): module at +8, budget at +12
  vrp = i64.const 36864
  i32.store vrp vm_prod offset=8
  i32.store vrp vbud offset=12
  ; Patch producer grant entry at 40960: {{u32 name_off, u32 name_len, i32 handle, u32 0}} (16 B)
  vgp_list = i64.const 40960
  vn_gpu = i32.const 32864
  vln_gpu = i32.const 6
  i32.store vgp_list vn_gpu offset=0
  i32.store vgp_list vln_gpu offset=4
  i32.store vgp_list vg_prod offset=8
  i32.store vgp_list vz32 offset=12

  ; Spawn producer (Instantiator op 0)
  vc_prod = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  ; Acquire child_offer 0 (Instantiator op 5) and invoke export_tex() -> (cap)
  voffer = call.cap 6 5 (i32, i64) -> (i32) vinst (vc_prod, vz64)
  vhtex = call.import.dyn 1.export_tex voffer ()

  ; Join producer (Instantiator op 1) so producer has fully exited before compositor runs!
  vp_st, vp_val = call.cap 6 1 (i32) -> (i64, i64) vinst (vc_prod)

  ; Patch compositor SpawnRec (at 36992): module at +8, budget at +12
  vrc = i64.const 36992
  i32.store vrc vm_comp offset=8
  i32.store vrc vbud offset=12
  ; Grant 0 at +0: "webgpu" -> vg_comp
  vgc_list = i64.const 41024
  i32.store vgc_list vn_gpu offset=0
  i32.store vgc_list vln_gpu offset=4
  i32.store vgc_list vg_comp offset=8
  i32.store vgc_list vz32 offset=12
  ; Grant 1 at +16: "client_tex" -> vhtex
  vn_ct = i32.const 32880
  vln_ct = i32.const 10
  i32.store vgc_list vn_ct offset=16
  i32.store vgc_list vln_ct offset=20
  i32.store vgc_list vhtex offset=24
  i32.store vgc_list vz32 offset=28

  ; Spawn compositor and join it
  vc_comp = call.cap 6 0 (i64) -> (i32) vinst (vrc)
  vc_st, vc_val = call.cap 6 1 (i32) -> (i64, i64) vinst (vc_comp)
  return vc_val
}}
}}
"#,
        rec_prod_data = ir_bytes(&rec_prod),
        rec_comp_data = ir_bytes(&rec_comp),
    );

    let prod_mod = parse_verified(&producer_ir);
    let comp_mod = parse_verified(&compositor_ir);
    let parent_mod = parse_verified(&parent_ir);

    for (label, jit) in [("bytecode", false), ("cranelift", true)] {
        let hub = WebGpuHub::new();
        let frames = Frames::default();
        let prod_cap = hub.cap_handler(Surface::None);
        let comp_cap = hub.cap_handler(Surface::Offscreen {
            size: Size::new(32, 32),
            format: TextureFormat::Rgba8Unorm,
            frames: frames.clone(),
        });

        let mut router = CapRouter::new();
        router.route_handle(cap_id::GUEST_IMPL_BASE, 10, prod_cap);
        router.route_handle(cap_id::GUEST_IMPL_BASE, 11, comp_cap);

        let cfg = RunConfig {
            mode: RunMode::Parallel,
            caps: Arc::new(router),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(Limits {
                        fuel: u64::MAX,
                        mem: 1 << 24,
                        tasks: u64::MAX,
                        lanes: u32::MAX,
                    }),
                },
                InitialGrant {
                    name: "producer".into(),
                    kind: GrantKind::Module(compile_engine(&prod_mod, jit)),
                },
                InitialGrant {
                    name: "compositor".into(),
                    kind: GrantKind::Module(compile_engine(&comp_mod, jit)),
                },
                InitialGrant {
                    name: "webgpu_prod".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::GUEST_IMPL_BASE,
                        inner_handle: 10,
                    },
                },
                InitialGrant {
                    name: "webgpu_comp".into(),
                    kind: GrantKind::Host {
                        type_id: cap_id::GUEST_IMPL_BASE,
                        inner_handle: 11,
                    },
                },
            ],
            ..RunConfig::default()
        };

        let out = runtime_run(compile_engine(&parent_mod, jit), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![1]),
            "{label}: cross-domain export/import/security checks failed: {:?}",
            out.exit
        );

        // Verify the compositor's presented 32x32 frame matches the producer's GPU-rendered color
        // (0x22, 0xCC, 0x66, 0xFF) with zero CPU readback on the producer side!
        let (count, frame) = frames.last();
        assert_eq!(count, 1, "{label}: expected 1 presented frame");
        let frame = frame.expect("presented frame");
        assert_eq!((frame.width, frame.height), (32, 32));
        for px in frame.texels.chunks_exact(4) {
            assert_eq!(
                px,
                &[0x22, 0xCC, 0x66, 0xFF],
                "{label}: composited pixel mismatch"
            );
        }
    }
}

#[test]
fn revoked_and_forged_texture_caps_fail_closed() {
    common::require_adapter();

    let host_tid = cap_id::GUEST_IMPL_BASE;
    // Create two textures:
    //   id 1: valid exportable (RENDER_ATTACHMENT | TEXTURE_BINDING)
    //   id 2: storage texture (STORAGE_BINDING | TEXTURE_BINDING) -> export MUST fail (-EINVAL)
    let setup = encode_cmds(&[
        Command::CreateTexture(Texture {
            id: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
            dimension: TextureDimension::D2,
            size: [16, 16, 1],
            mips: 1,
            samples: 1,
        }),
        Command::CreateTexture(Texture {
            id: 2,
            format: TextureFormat::Rgba8Unorm,
            usage: texture_usage::STORAGE_BINDING | texture_usage::TEXTURE_BINDING,
            dimension: TextureDimension::D2,
            size: [16, 16, 1],
            mips: 1,
            samples: 1,
        }),
    ]);

    let revoke_ir = format!(
        r#"
memory 18
data 32768 "webgpu"
data 36864 {setup_data}
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vpg = i64.const 32768
  vlg = i64.const 6
  vgpu = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vpg, vlg)
  vps = i64.const 36864
  vls = i64.const {setup_len}
  vs = call.cap {host_tid} {op_submit} (i64, i64) -> (i64) vgpu (vps, vls)

  ; Exporting storage texture (id 2) must fail closed with -EINVAL (-22)
  v2 = i64.const 2
  vr_stor = call.cap {host_tid} {op_export} (i64) -> (i64) vgpu (v2)

  ; Export valid texture (id 1) -> live cap handle; stage a ticket BEFORE revoke.
  v1 = i64.const 1
  vhtex64 = call.cap {host_tid} {op_export} (i64) -> (i64) vgpu (v1)
  vhtex = i32.wrap_i64 vhtex64
  vticket_pre = call.cap {host_tid} {tex_stage} () -> (i64) vhtex ()

  ; Revoke texture 1!
  vr_rev = call.cap {host_tid} {op_revoke} (i64) -> (i64) vgpu (v1)

  ; INFO must now report flags == 1 (revoked).
  vinfo = i64.const 32800
  vr_info = call.cap {host_tid} {tex_info} (i64) -> (i64) vhtex (vinfo)
  vflg = i32.load vinfo offset=12

  ; Staging after revoke must fail closed with -ENOENT (-2).
  vr_stage_post = call.cap {host_tid} {tex_stage} () -> (i64) vhtex ()

  ; Importing the pre-staged ticket after revoke must ALSO fail closed with -ENOENT (-2).
  v10 = i64.const 10
  v11 = i64.const 11
  vr_imp_post = call.cap {host_tid} {op_import} (i64, i64, i64) -> (i64) vgpu (vticket_pre, v10, v11)

  ; Closing the cap handle succeeds cleanly.
  vr_close = call.cap {host_tid} {tex_close} () -> (i64) vhtex ()

  v0 = i64.const 0
  vm22 = i64.const -22
  vm2 = i64.const -2
  v1_32 = i32.const 1
  c0 = i64.eq vs v0
  c1 = i64.eq vr_stor vm22
  c2 = i64.gt_s vticket_pre v0
  c3 = i64.eq vr_rev v0
  c4 = i64.eq vr_info v0
  c5 = i32.eq vflg v1_32
  c6 = i64.eq vr_stage_post vm2
  c7 = i64.eq vr_imp_post vm2
  c8 = i64.eq vr_close v0
  a0 = i32.and c0 c1
  a1 = i32.and a0 c2
  a2 = i32.and a1 c3
  a3 = i32.and a2 c4
  a4 = i32.and a3 c5
  a5 = i32.and a4 c6
  a6 = i32.and a5 c7
  a7 = i32.and a6 c8
  vout = i64.extend_i32_u a7
  return vout
}}
}}
"#,
        setup_data = ir_bytes(&setup),
        setup_len = setup.len(),
        op_submit = op::SUBMIT,
        op_export = op::EXPORT_TEXTURE,
        op_revoke = op::REVOKE_TEXTURE,
        op_import = op::IMPORT_TEXTURE,
        tex_stage = tex_op::STAGE,
        tex_info = tex_op::INFO,
        tex_close = tex_op::CLOSE,
    );

    // Forging a GpuTexture capability handle (never minted) must trap CapFault (Invariant 5).
    let forge_ir = format!(
        r#"
memory 18
func () -> (i64) {{
block 0 () {{
  vforged = i32.const 65791
  vr = call.cap {host_tid} {tex_stage} () -> (i64) vforged ()
  return vr
}}
}}
"#,
        tex_stage = tex_op::STAGE,
    );

    let revoke_mod = parse_verified(&revoke_ir);
    let forge_mod = parse_verified(&forge_ir);

    for (label, jit) in [("bytecode", false), ("cranelift", true)] {
        let hub = WebGpuHub::new();
        let mut router = CapRouter::new();
        router.route_handle(cap_id::GUEST_IMPL_BASE, 10, hub.cap_handler(Surface::None));
        let cfg = RunConfig {
            caps: Arc::new(router),
            initial_grants: vec![InitialGrant {
                name: "webgpu".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::GUEST_IMPL_BASE,
                    inner_handle: 10,
                },
            }],
            ..RunConfig::default()
        };
        let out = runtime_run(compile_engine(&revoke_mod, jit), 0, &[], cfg);
        assert_eq!(
            out.exit,
            ContextExit::Returned(vec![1]),
            "{label}: revocation checks failed: {:?}",
            out.exit
        );

        let out_forged = runtime_run(
            compile_engine(&forge_mod, jit),
            0,
            &[],
            RunConfig::default(),
        );
        assert_eq!(
            out_forged.exit,
            ContextExit::Trapped(Trap::CapFault),
            "{label}: forged GpuTexture handle must trap CapFault"
        );
    }
}
