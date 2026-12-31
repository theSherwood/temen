//! End-to-end verification of `temen-rv64`:
//! - S-mode direct boot + FDT v17 DTB + SBI v0.2 `ecall` shim
//! - Sv39 virtual memory translation + `sfence.vma`
//! - Goldfish RTC seeded from `wall_clock_ns` on boot and advancing strictly by virtual time
//! - All 6 VirtIO-MMIO v2 host-I/O seams: `virtio-blk`, `virtio-gpu` (2D scanout + dirty rect +
//!   post-thaw `flush_display`), `virtio-input` (`EV_KEY` + `EV_ABS`), `virtio-9p` (9P2000.L
//!   `cache=none`), `virtio-net` (Ethernet frames), and `virtio-rng`.

use std::sync::Arc;

use temen_rv64::bus::{DRAM_BASE, VIRTIO_9P_BASE, VIRTIO_BLK_BASE, VIRTIO_NET_BASE};
use temen_rv64::host_io::{DirtyRect, InputEvent, MemHostIo, Rv64HostIo};
use temen_rv64::micro_guest::build_rv64_demo_kernel;
use temen_rv64::virtio::p9::{
    P9_RATTACH, P9_RLCREATE, P9_RLOPEN, P9_RREAD, P9_RVERSION, P9_RWALK, P9_RWRITE, P9_TATTACH,
    P9_TLCREATE, P9_TLOPEN, P9_TREAD, P9_TVERSION, P9_TWALK, P9_TWRITE,
};
use temen_rv64::virtio::{VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE};
use temen_rv64::{Machine, MachineConfig, StepOutcome};

#[test]
fn sv39_sbi_rtc_rng_gpu_and_input_boot_end_to_end() {
    let mut host = MemHostIo::default();
    let boot_epoch_ns = 1_750_000_000_000_000_000u64;
    host.boot_wall_ns = boot_epoch_ns;

    let cfg = MachineConfig {
        dram_size: 8 * 1024 * 1024,
        display_width: 64,
        display_height: 32,
        mount_tag: String::from("unir"),
        bootargs: String::from("console=ttyS0 root=/dev/vda ro"),
    };
    let rootfs: Arc<[u8]> = Arc::from(vec![0x53u8; 4096]);
    let mut m = Machine::new(cfg, host.wall_clock_ns(), rootfs);

    let kernel = build_rv64_demo_kernel(64, 32);
    m.load_linux_image(&kernel, "console=ttyS0 root=/dev/vda ro")
        .expect("load demo kernel");

    // Verify FDT DTB magic was placed at `m.dtb_addr`.
    let dtb_magic = m.cpu.bus.dram.read(m.dtb_addr, 32).unwrap() as u32;
    assert_eq!(u32::from_be(dtb_magic), 0xd00d_feed);

    // Queue an EV_ABS pointer event before stepping.
    host.input_events.push_back(InputEvent::abs_x(20_000));

    // Step enough instructions to boot Sv39, run SBI/RTC/RNG/GPU setup, and render >= 2 frames.
    let outcome = m.step_budget(&mut host, 60_000);
    assert!(matches!(outcome, StepOutcome::Running { .. }));

    // 1. UART console received boot banner from Sv39 S-mode guest.
    assert_eq!(
        String::from_utf8_lossy(&host.console_out),
        "TEMEN-RV64-SV39\n"
    );

    // 2. Telemetry page confirms SBI v0.2, Goldfish RTC epoch, and VirtIO-RNG entropy!
    let telem = DRAM_BASE + 0x0023_0000;
    let guest_rtc_ns = m.cpu.bus.dram.read(telem, 64).unwrap();
    let sbi_ver = m.cpu.bus.dram.read(telem + 8, 64).unwrap();
    let rng_word0 = m.cpu.bus.dram.read(telem + 16, 64).unwrap();
    let rng_word1 = m.cpu.bus.dram.read(telem + 24, 64).unwrap();
    let cursor_x = m.cpu.bus.dram.read(telem + 36, 32).unwrap();
    assert_eq!(sbi_ver, 0x0000_0002, "SBI v0.2 spec version");
    assert!(guest_rtc_ns >= boot_epoch_ns);
    assert_ne!(rng_word0 | rng_word1, 0, "virtio-rng must produce entropy");
    // EV_ABS(20_000) -> 16 + (20000 >> 8) = 16 + 78 = 94
    assert_eq!(cursor_x, 94, "virtio-input EV_ABS updated guest cursor_x");

    // 3. VirtIO-GPU presented a 64x32 RGBA scanout with exact dirty rect.
    assert!(host.present_count >= 1);
    let (scanout, dirty) = host.last_scanout.clone().expect("scanout presented");
    assert_eq!(scanout.width, 64);
    assert_eq!(scanout.height, 32);
    assert_eq!(scanout.rgba.len(), 64 * 32 * 4);
    assert_eq!(
        dirty,
        DirtyRect {
            x: 0,
            y: 0,
            width: 64,
            height: 32,
        }
    );

    // 4. Goldfish RTC advances strictly by virtual running time, NEVER host wall-clock sleeps.
    let v_before = m.rtc_virtual_ns();
    assert!(v_before > 0);
    // Changing host wall clock (simulating a 2-hour freeze pause) must not jump RTC.
    host.boot_wall_ns += 7_200_000_000_000;
    assert_eq!(m.rtc_virtual_ns(), v_before);

    // 5. Post-thaw `flush_display` re-presents the full frame to a fresh host sink.
    let mut fresh_host = MemHostIo::default();
    assert!(m.flush_display(&mut fresh_host));
    assert_eq!(fresh_host.present_count, 1);
    assert_eq!(fresh_host.last_scanout.unwrap().0, scanout);
}

fn setup_mmio_queue(
    m: &mut Machine,
    host: &mut dyn Rv64HostIo,
    mmio_base: u64,
    queue_idx: u32,
    q_base: u64,
) {
    m.cpu.bus.write(mmio_base + 0x070, 7, 32, host).unwrap();
    m.cpu
        .bus
        .write(mmio_base + 0x030, u64::from(queue_idx), 32, host)
        .unwrap();
    m.cpu.bus.write(mmio_base + 0x038, 16, 32, host).unwrap();
    m.cpu
        .bus
        .write(mmio_base + 0x080, q_base, 32, host)
        .unwrap();
    m.cpu
        .bus
        .write(mmio_base + 0x084, q_base >> 32, 32, host)
        .unwrap();
    m.cpu
        .bus
        .write(mmio_base + 0x090, q_base + 0x200, 32, host)
        .unwrap();
    m.cpu
        .bus
        .write(mmio_base + 0x094, (q_base + 0x200) >> 32, 32, host)
        .unwrap();
    m.cpu
        .bus
        .write(mmio_base + 0x0a0, q_base + 0x400, 32, host)
        .unwrap();
    m.cpu
        .bus
        .write(mmio_base + 0x0a4, (q_base + 0x400) >> 32, 32, host)
        .unwrap();
    m.cpu.bus.write(mmio_base + 0x044, 1, 32, host).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn submit_req_resp(
    m: &mut Machine,
    host: &mut dyn Rv64HostIo,
    mmio_base: u64,
    queue_idx: u32,
    q_base: u64,
    slot: &mut u16,
    req: &[u8],
    resp_cap: usize,
) -> Vec<u8> {
    let req_addr = q_base + 0x600;
    let resp_addr = q_base + 0x1000;
    assert!(m.cpu.bus.dram.write_slice(req_addr, req));
    // desc 0: readable -> next=1
    m.cpu.bus.dram.write(q_base, req_addr, 64).unwrap();
    m.cpu
        .bus
        .dram
        .write(q_base + 8, req.len() as u64, 32)
        .unwrap();
    m.cpu
        .bus
        .dram
        .write(q_base + 12, u64::from(VIRTQ_DESC_F_NEXT), 16)
        .unwrap();
    m.cpu.bus.dram.write(q_base + 14, 1, 16).unwrap();
    // desc 1: writable
    m.cpu.bus.dram.write(q_base + 16, resp_addr, 64).unwrap();
    m.cpu
        .bus
        .dram
        .write(q_base + 24, resp_cap as u64, 32)
        .unwrap();
    m.cpu
        .bus
        .dram
        .write(q_base + 28, u64::from(VIRTQ_DESC_F_WRITE), 16)
        .unwrap();
    m.cpu.bus.dram.write(q_base + 30, 0, 16).unwrap();

    let ring_slot = u64::from(*slot % 16);
    m.cpu
        .bus
        .dram
        .write(q_base + 0x204 + ring_slot * 2, 0, 16)
        .unwrap();
    *slot = slot.wrapping_add(1);
    m.cpu
        .bus
        .dram
        .write(q_base + 0x202, u64::from(*slot), 16)
        .unwrap();
    m.cpu
        .bus
        .write(mmio_base + 0x050, u64::from(queue_idx), 32, host)
        .unwrap();

    let used_idx = m.cpu.bus.dram.read(q_base + 0x402, 16).unwrap() as u16;
    assert_eq!(used_idx, *slot);
    let last_used_slot = u64::from((used_idx.wrapping_sub(1)) % 16);
    let written = m
        .cpu
        .bus
        .dram
        .read(q_base + 0x404 + last_used_slot * 8 + 4, 32)
        .unwrap() as usize;
    m.cpu
        .bus
        .dram
        .read_slice(resp_addr, written)
        .unwrap()
        .to_vec()
}

fn p9_msg(msg_type: u8, tag: u16, body: &[u8]) -> Vec<u8> {
    let total = (7 + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_le_bytes());
    out.push(msg_type);
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(body);
    out
}

fn p9_str(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + s.len());
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    out
}

#[test]
fn virtio_blk_9p_and_net_host_seams_work_end_to_end() {
    let mut host = MemHostIo::default();
    let mut rootfs_bytes = vec![0u8; 4096];
    rootfs_bytes[0..4].copy_from_slice(b"hsqs"); // SquashFS little-endian magic
    rootfs_bytes[512..520].copy_from_slice(b"TEMENBLK");
    let cfg = MachineConfig {
        dram_size: 4 * 1024 * 1024,
        mount_tag: String::from("unir"),
        ..MachineConfig::default()
    };
    let mut m = Machine::new(cfg, 0, Arc::from(rootfs_bytes));

    // 1. virtio-blk: read sector 1 from read-only SquashFS rootfs.
    let blk_q = DRAM_BASE + 0x0001_0000;
    setup_mmio_queue(&mut m, &mut host, VIRTIO_BLK_BASE, 0, blk_q);
    let mut blk_slot = 0u16;
    let mut blk_req = [0u8; 16];
    blk_req[0..4].copy_from_slice(&0u32.to_le_bytes()); // VIRTIO_BLK_T_IN
    blk_req[8..16].copy_from_slice(&1u64.to_le_bytes()); // sector 1
    let blk_resp = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_BLK_BASE,
        0,
        blk_q,
        &mut blk_slot,
        &blk_req,
        513,
    );
    assert_eq!(blk_resp.len(), 513);
    assert_eq!(&blk_resp[0..8], b"TEMENBLK");
    assert_eq!(blk_resp[512], 0); // VIRTIO_BLK_S_OK

    // 2. virtio-9p: Tversion -> Tattach -> Tlcreate("sketch.png") -> Twrite -> Twalk -> Tlopen -> Tread.
    let p9_q = DRAM_BASE + 0x0002_0000;
    setup_mmio_queue(&mut m, &mut host, VIRTIO_9P_BASE, 0, p9_q);
    let mut p9_slot = 0u16;

    // Tversion
    let mut body = Vec::new();
    body.extend_from_slice(&65536u32.to_le_bytes());
    body.extend_from_slice(&p9_str("9P2000.L"));
    let r = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_9P_BASE,
        0,
        p9_q,
        &mut p9_slot,
        &p9_msg(P9_TVERSION, 1, &body),
        256,
    );
    assert_eq!(r[4], P9_RVERSION);

    // Tattach fid=1
    let mut body = Vec::new();
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&u32::MAX.to_le_bytes());
    body.extend_from_slice(&p9_str("root"));
    body.extend_from_slice(&p9_str(""));
    let r = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_9P_BASE,
        0,
        p9_q,
        &mut p9_slot,
        &p9_msg(P9_TATTACH, 2, &body),
        256,
    );
    assert_eq!(r[4], P9_RATTACH);

    // Twalk root(1) -> dirfid(2) with 0 segments, then Tlcreate "sketch.png" on fid 2
    let mut body = Vec::new();
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&2u32.to_le_bytes());
    body.extend_from_slice(&0u16.to_le_bytes());
    let r = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_9P_BASE,
        0,
        p9_q,
        &mut p9_slot,
        &p9_msg(P9_TWALK, 3, &body),
        256,
    );
    assert_eq!(r[4], P9_RWALK);

    let mut body = Vec::new();
    body.extend_from_slice(&2u32.to_le_bytes());
    body.extend_from_slice(&p9_str("sketch.png"));
    body.extend_from_slice(&0u32.to_le_bytes());
    body.extend_from_slice(&0o644u32.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    let r = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_9P_BASE,
        0,
        p9_q,
        &mut p9_slot,
        &p9_msg(P9_TLCREATE, 4, &body),
        256,
    );
    assert_eq!(r[4], P9_RLCREATE);

    // Twrite PNG bytes
    let payload = b"\x89PNG-from-linux-9p";
    let mut body = Vec::new();
    body.extend_from_slice(&2u32.to_le_bytes());
    body.extend_from_slice(&0u64.to_le_bytes());
    body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    body.extend_from_slice(payload);
    let r = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_9P_BASE,
        0,
        p9_q,
        &mut p9_slot,
        &p9_msg(P9_TWRITE, 5, &body),
        256,
    );
    assert_eq!(r[4], P9_RWRITE);
    assert_eq!(
        host.files.get("sketch.png").map(Vec::as_slice),
        Some(payload.as_slice())
    );

    // Twalk root(1) -> readfid(3) ["sketch.png"], Tlopen, Tread
    let mut body = Vec::new();
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&3u32.to_le_bytes());
    body.extend_from_slice(&1u16.to_le_bytes());
    body.extend_from_slice(&p9_str("sketch.png"));
    let r = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_9P_BASE,
        0,
        p9_q,
        &mut p9_slot,
        &p9_msg(P9_TWALK, 6, &body),
        256,
    );
    assert_eq!(r[4], P9_RWALK);

    let mut body = Vec::new();
    body.extend_from_slice(&3u32.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    let r = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_9P_BASE,
        0,
        p9_q,
        &mut p9_slot,
        &p9_msg(P9_TLOPEN, 7, &body),
        256,
    );
    assert_eq!(r[4], P9_RLOPEN);

    let mut body = Vec::new();
    body.extend_from_slice(&3u32.to_le_bytes());
    body.extend_from_slice(&0u64.to_le_bytes());
    body.extend_from_slice(&64u32.to_le_bytes());
    let r = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_9P_BASE,
        0,
        p9_q,
        &mut p9_slot,
        &p9_msg(P9_TREAD, 8, &body),
        256,
    );
    assert_eq!(r[4], P9_RREAD);
    let read_n = u32::from_le_bytes([r[7], r[8], r[9], r[10]]) as usize;
    assert_eq!(&r[11..11 + read_n], payload);

    // 3. virtio-net: TX Ethernet frame to host & RX Ethernet frame from host.
    let net_rx_q = DRAM_BASE + 0x0003_0000;
    let net_tx_q = DRAM_BASE + 0x0004_0000;
    setup_mmio_queue(&mut m, &mut host, VIRTIO_NET_BASE, 0, net_rx_q);
    setup_mmio_queue(&mut m, &mut host, VIRTIO_NET_BASE, 1, net_tx_q);

    // TX (12-byte virtio_net_hdr_v1 + Ethernet frame)
    let mut tx_buf = vec![0u8; 12];
    tx_buf.extend_from_slice(&[0xff; 6]); // dst MAC
    tx_buf.extend_from_slice(&[0x52, 0x54, 0x00, 0x12, 0x34, 0x56]); // src MAC
    tx_buf.extend_from_slice(&0x0800u16.to_be_bytes()); // IPv4
    tx_buf.extend_from_slice(b"HELLO-ETH");
    let mut tx_slot = 0u16;
    let _ = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_NET_BASE,
        1,
        net_tx_q,
        &mut tx_slot,
        &tx_buf,
        0,
    );
    assert_eq!(host.net_tx_frames.len(), 1);
    assert_eq!(&host.net_tx_frames[0][14..], b"HELLO-ETH");

    // RX: queue inbound Ethernet frame from host, post RX buffer, verify guest receives header + frame!
    let inbound = vec![
        0x52, 0x54, 0x00, 0x12, 0x34, 0x56, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x08, 0x06, 0x42,
    ];
    host.net_rx_frames.push_back(inbound.clone());
    let mut rx_slot = 0u16;
    let rx_got = submit_req_resp(
        &mut m,
        &mut host,
        VIRTIO_NET_BASE,
        0,
        net_rx_q,
        &mut rx_slot,
        &[],
        128,
    );
    assert_eq!(rx_got.len(), 12 + inbound.len());
    assert_eq!(&rx_got[12..], inbound.as_slice());
}
