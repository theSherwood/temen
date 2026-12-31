//! **Session checkpoints & frame timeline** — capture a frame boundary, restore it, and prove the
//! guest replays the same future (#1457, unified onto `DomainSession::capture_checkpoint` /
//! `restore_checkpoint` in #3391).
//!
//! A session's `tick` returns to the host every frame, so between frames there is no guest stack to
//! capture: a checkpoint is the window image (`PageImage`) plus the host-side capability state
//! (undrained input queues, `fs` cursors) and any passive `LiveOffer` domain pages.
//!
//! The gate these tests are: **warm ≡ cold**, in frame-session form. Run a guest forward over a
//! scripted input sequence, recording each presented frame; take a checkpoint part-way; rewind to
//! it and replay the *same* input; the frames after the checkpoint must be identical, frame for
//! frame. That is the same oracle `crates/temen/tests/debug_checkpoints.rs` uses for the
//! time-travel checkpoint ladder, and `crates/temen-run/demos/doom/doom_diff.c` uses for the Doom
//! renderer — a frame hash stream.
//!
//! The cases run on `OnrampSession`; `coop_tierup_driver.rs` runs its frames on the emitted tier
//! too. Fixtures are the session suite's own, so no built asset is needed: `bounce` (state in
//! globals), `life` (state in a **malloc heap above the mapped window** — the grown-page case
//! Doom's zone heap is), and `fsread` (state behind the `fs` capability).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use temen_browser::{Frame, FrameTimeline, OnrampSession, STATUS_OK};

/// Keyframe stride / ring / byte budget for the timeline cases. The budget is off (0) except where a
/// case is about it — these fixtures' windows are small enough that a count bound is the only one that
/// would ever bite.
const STRIDE: usize = 8;
const RING: usize = 4;

// JS keyCodes the `bounce` guest steers on.
const LEFT: i32 = 37;
const RIGHT: i32 = 39;

fn open_fixture(bytes: &[u8]) -> OnrampSession {
    let m = temen_encode::decode_module(bytes).expect("decode fixture");
    OnrampSession::open(&m).expect("open the session")
}

/// Run one tick and take the frame it presented, asserting the session kept going.
fn stepped(r: &mut OnrampSession) -> Frame {
    assert_eq!(r.frame().0, STATUS_OK, "tick should keep going");
    r.take_frame().expect("tick presented a frame")
}

const BOUNCE: &[u8] = include_bytes!("fixtures/bounce.temen");
const LIFE: &[u8] = include_bytes!("fixtures/life.temen");
const FSREAD: &[u8] = include_bytes!("fixtures/fsread.temen");

/// A stable hash of a presented frame (dims + pixels) — the per-frame equality unit, as in the Doom
/// differential.
fn frame_hash(f: &Frame) -> u64 {
    let mut h = DefaultHasher::new();
    f.width.hash(&mut h);
    f.height.hash(&mut h);
    f.rgba.hash(&mut h);
    h.finish()
}

/// The scripted input for frame `i` of a run: a key press/release schedule that actually steers the
/// guest, so the recorded frames differ from an idle run (a rewind that replayed *nothing* would pass
/// a test whose input never mattered).
fn drive(r: &OnrampSession, i: usize) {
    match i % 6 {
        0 => r.push_key(RIGHT, 1),
        2 => r.push_key(RIGHT, 0),
        3 => r.push_key(LEFT, 1),
        5 => r.push_key(LEFT, 0),
        _ => {}
    }
}

/// Run `frames` frames from the current state, feeding the scripted input for each (offset by
/// `from` so a replay presents the *same* schedule the recorded run saw), returning the frame hashes.
fn run_scripted(r: &mut OnrampSession, from: usize, frames: usize) -> Vec<u64> {
    (from..from + frames)
        .map(|i| {
            drive(r, i);
            frame_hash(&stepped(r))
        })
        .collect()
}

/// The core gate, run against one fixture: a rewound session replays the recorded future frame for
/// frame.
fn rewind_replays_the_recorded_future(fixture: &[u8]) {
    const WARMUP: usize = 7; // frames before the checkpoint (so it is mid-animation, not at init)
    const TAIL: usize = 11; // frames recorded after it

    let mut r = open_fixture(fixture);
    let warm = run_scripted(&mut r, 0, WARMUP);
    let checkpoint = r.checkpoint().expect("a session window is capturable");
    let recorded = run_scripted(&mut r, WARMUP, TAIL);

    assert!(
        r.restore_checkpoint(&checkpoint),
        "restore into a live session"
    );
    let replayed = run_scripted(&mut r, WARMUP, TAIL);
    assert_eq!(
        recorded, replayed,
        "a rewound session must replay the recorded frames exactly"
    );

    // And the checkpoint is *reusable* — restoring twice replays the same future twice, so a ladder
    // can seek back to the same keyframe repeatedly rather than consuming it.
    assert!(r.restore_checkpoint(&checkpoint));
    assert_eq!(recorded, run_scripted(&mut r, WARMUP, TAIL));

    // The recorded tail must actually depend on the run — a fixture whose frames never change would
    // make every assertion above vacuous.
    assert!(
        recorded
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            > 1,
        "the fixture animates, so the gate is not vacuous"
    );
    assert_ne!(
        warm.last(),
        recorded.last(),
        "the tail differs from the warm-up, so the checkpoint is mid-run"
    );
}

#[test]
fn rewind_replays_the_recorded_future_bounce() {
    rewind_replays_the_recorded_future(BOUNCE);
}

/// The Doom-shaped case: `life` keeps its grids in a **malloc heap above the mapped window**, so its
/// state lives in `vm_map`-grown pages. Those ride the checkpoint only because the capture carries
/// the page-protection map alongside the bytes (`MemLayout`) — a bytes-only image would restore a
/// window whose grown pages are no longer addressable.
#[test]
fn rewind_carries_a_heap_grown_above_the_window() {
    rewind_replays_the_recorded_future(LIFE);
}

/// A checkpoint is a **branch point**: two different input sequences from the same checkpoint
/// produce two different futures, and each is reproducible by restoring again. This is the property
/// a scrub UI needs when the user rewinds and then plays differently — and the one `fork` would
/// build on.
#[test]
fn a_moment_branches_into_reproducible_timelines() {
    let mut r = open_fixture(BOUNCE);
    let _ = run_scripted(&mut r, 0, 5);
    let checkpoint = r.checkpoint().expect("capturable");

    // Timeline A: hold RIGHT. Timeline B: hold LEFT. The box steers opposite ways, so the frames differ.
    let timeline = |r: &mut OnrampSession, key: i32| -> Vec<u64> {
        r.push_key(key, 1);
        (0..6).map(|_| frame_hash(&stepped(r))).collect()
    };

    let a = timeline(&mut r, RIGHT);
    assert!(r.restore_checkpoint(&checkpoint));
    let b = timeline(&mut r, LEFT);
    assert_ne!(
        a, b,
        "different input from one checkpoint ⇒ different timelines"
    );

    assert!(r.restore_checkpoint(&checkpoint));
    assert_eq!(a, timeline(&mut r, RIGHT), "timeline A reproduces");
    assert!(r.restore_checkpoint(&checkpoint));
    assert_eq!(b, timeline(&mut r, LEFT), "timeline B reproduces");
}

/// **Inertness pin** (INVARIANTS #9b — observation never perturbs semantics): a run that captures a
/// checkpoint at every frame boundary presents exactly the frames a run that captures none does.
/// Capture is a read of the window; nothing about it is visible to the guest.
#[test]
fn capturing_moments_does_not_perturb_the_run() {
    let mut plain = open_fixture(LIFE);
    let mut captured = open_fixture(LIFE);

    let mut held = Vec::new();
    for i in 0..12 {
        drive(&plain, i);
        drive(&captured, i);
        let a = frame_hash(&stepped(&mut plain));
        held.push(captured.checkpoint().expect("capturable"));
        let b = frame_hash(&stepped(&mut captured));
        assert_eq!(a, b, "frame {i} is unchanged by capturing checkpoints");
    }
    assert!(
        held[0].held_bytes() > 0,
        "a checkpoint carries the window image"
    );
}

/// The `fs` capability's cursors are **host-side guest state**: they live in the capability, not the
/// window, so a checkpoint that carried only the window would rewind the guest's memory while
/// leaving its open file mid-stream. Capture them and a restored guest re-reads exactly what it
/// read before.
#[test]
fn restore_rewinds_the_fs_cursors() {
    let blob: Vec<u8> = (0..=255u8).collect();
    let m = temen_encode::decode_module(FSREAD).expect("decode fsread.temen");
    let mut r = OnrampSession::open_with_fs(&m, "data.bin".to_string(), blob)
        .expect("open the fsread session");

    // `_start` has opened and read the file, so the cursors are live state by the first frame.
    let first = frame_hash(&stepped(&mut r));
    let checkpoint = r.checkpoint().expect("capturable");
    let after = frame_hash(&stepped(&mut r));
    assert!(r.restore_checkpoint(&checkpoint));
    assert_eq!(after, frame_hash(&stepped(&mut r)), "the file view replays");
    assert_eq!(
        first, after,
        "fsread renders the same bytes each frame (the fixture's own property)"
    );

    // The cursors really are in the checkpoint: a restore reinstates the captured vector wholesale,
    // so a session whose guest had re-opened the file (growing the cursor list) is rewound to the
    // captured list — asserted through the frame, which is what the guest can see.
    assert!(r.restore_checkpoint(&checkpoint));
    assert_eq!(after, frame_hash(&stepped(&mut r)));
}

/// Input the host has accepted but the guest has not yet polled is part of the checkpoint. Without
/// it a rewind would replay a *different* input stream than the one it recorded — the queue would
/// be empty where the recording had a keypress pending.
#[test]
fn undrained_input_rides_the_moment() {
    let mut r = open_fixture(BOUNCE);
    let _ = run_scripted(&mut r, 0, 3);

    // Enqueue a steer the guest has NOT drained yet, then capture. LEFT, because the scripted warm-up
    // leaves the box heading +x — a RIGHT here would be a no-op and the test would prove nothing.
    r.push_key(LEFT, 1);
    let checkpoint = r.checkpoint().expect("capturable");
    let with_pending: Vec<u64> = (0..5).map(|_| frame_hash(&stepped(&mut r))).collect();

    // Rewind: the pending keypress must be back in the queue, so the same frames follow without the
    // driver re-sending it.
    assert!(r.restore_checkpoint(&checkpoint));
    let replayed: Vec<u64> = (0..5).map(|_| frame_hash(&stepped(&mut r))).collect();
    assert_eq!(
        with_pending, replayed,
        "the undrained keypress rides the checkpoint"
    );

    // And the converse: a checkpoint taken *without* a pending key does not resurrect one.
    // Rewinding to it and stepping must differ from the sequence that had the steer queued.
    let mut fresh = open_fixture(BOUNCE);
    let _ = run_scripted(&mut fresh, 0, 3);
    let idle = fresh.checkpoint().expect("capturable");
    assert!(fresh.restore_checkpoint(&idle));
    let without: Vec<u64> = (0..5).map(|_| frame_hash(&stepped(&mut fresh))).collect();
    assert_ne!(
        with_pending, without,
        "the queued steer changed the future, so the queue capture is load-bearing"
    );
}

// ---- #1458: a reactor freezes to a §12 artifact and thaws ------------------------------------
//
// A moment lives in this process; an **artifact** does not. It is the same state — window image, page
// map, capability state — written into the durability codec's container, so it can be persisted,
// reloaded into a fresh instance, and played on: a save-state.
//
// Two properties are load-bearing and neither is machinery, they are both consequences of freezing at
// a frame boundary. There is no continuation to capture, so the module needs none of the
// `temen-durable` instrumentation an arbitrary-safepoint freeze does. And the image is post-`_start`,
// so a thaw does not re-run init — for Doom that is seconds of WAD parsing skipped, which is most of
// what a save-state is for.

/// The gate: freeze mid-run, thaw into a **fresh** reactor, and the frames that follow are the frames
/// that would have followed. Same warm ≡ cold shape as the in-process rewind, across a serialization.
#[test]
fn a_reactor_freezes_to_an_artifact_and_thaws_playing() {
    let m = temen_encode::decode_module(BOUNCE).expect("decode bounce.temen");
    let mut live = OnrampSession::open(&m).expect("open");
    let _ = run_scripted(&mut live, 0, 9);

    let artifact = live
        .freeze(&m)
        .expect("a reactor at a frame boundary is freezable");
    let expected = run_scripted(&mut live, 9, 7);

    let mut thawed = OnrampSession::thaw(&artifact, &m, None).expect("thaw");
    assert_eq!(
        expected,
        run_scripted(&mut thawed, 9, 7),
        "a thawed reactor plays on exactly where the frozen one did"
    );

    // And the artifact is reusable — a save-state is loaded more than once.
    let mut again = OnrampSession::thaw(&artifact, &m, None).expect("thaw again");
    assert_eq!(expected, run_scripted(&mut again, 9, 7));
}

/// The Doom-shaped case, as a save-state: `life` keeps its grids in a **malloc heap above the mapped
/// window**, so its state is in `vm_map`-grown reserved-tail pages. Those ride the artifact only if
/// the codec's page map marks them committed — a thaw that brought them back unmapped would fault on
/// the first tick.
#[test]
fn a_grown_heap_rides_the_artifact() {
    let m = temen_encode::decode_module(LIFE).expect("decode life.temen");
    let mut live = OnrampSession::open(&m).expect("open");
    let _ = run_scripted(&mut live, 0, 7);

    let artifact = live.freeze(&m).expect("freeze a grown window");
    let expected = run_scripted(&mut live, 7, 5);

    let mut thawed = OnrampSession::thaw(&artifact, &m, None).expect("thaw");
    assert_eq!(
        expected,
        run_scripted(&mut thawed, 7, 5),
        "the grown heap came back committed and the frames that follow are the same"
    );
}

/// The `fs` capability's cursors ride the artifact, through the capability's own declared state
/// (#1455). This is the case a window-only save-state gets wrong: the guest's memory comes back but
/// its open file is at whatever offset a freshly-granted server starts at.
#[test]
fn a_thawed_reactor_keeps_its_fs_cursors() {
    let blob: Vec<u8> = (0..=255u8).collect();
    let m = temen_encode::decode_module(FSREAD).expect("decode fsread.temen");
    let mut live = OnrampSession::open_with_fs(&m, "data.bin".to_string(), blob.clone())
        .expect("open the fsread reactor");
    let before = frame_hash(&stepped(&mut live));

    let artifact = live.freeze(&m).expect("freeze a cap-using reactor");
    // The capability table is what used to make this impossible: `display` + `keyboard` + `fs` are all
    // host capabilities, and before #1455 any one of them refused the freeze outright.
    let mut thawed = OnrampSession::thaw(&artifact, &m, Some(("data.bin".to_string(), blob)))
        .expect("thaw re-grants display/keyboard/fs by name");
    assert_eq!(
        before,
        frame_hash(&stepped(&mut thawed)),
        "the thawed guest renders the same file view"
    );
}

/// Input the guest has been handed but not yet drained rides the artifact too — the same property the
/// in-process moment has, across a serialization.
#[test]
fn a_thawed_reactor_keeps_undrained_input() {
    let m = temen_encode::decode_module(BOUNCE).expect("decode bounce.temen");
    let mut live = OnrampSession::open(&m).expect("open");
    let _ = run_scripted(&mut live, 0, 3);
    live.push_key(LEFT, 1); // queued, not yet polled

    let artifact = live.freeze(&m).expect("freeze");
    let steered: Vec<u64> = (0..5).map(|_| frame_hash(&stepped(&mut live))).collect();

    let mut thawed = OnrampSession::thaw(&artifact, &m, None).expect("thaw");
    assert_eq!(
        steered,
        (0..5)
            .map(|_| frame_hash(&stepped(&mut thawed)))
            .collect::<Vec<_>>(),
        "the undrained keypress rode the artifact"
    );
}

/// The digest binding: an artifact is bound to the module it was frozen over, so a save-state cannot
/// be loaded under a different guest's code.
#[test]
fn a_save_state_refuses_a_different_module() {
    let bounce = temen_encode::decode_module(BOUNCE).expect("decode");
    let life = temen_encode::decode_module(LIFE).expect("decode");
    let mut r = OnrampSession::open(&bounce).expect("open");
    let _ = run_scripted(&mut r, 0, 3);
    let artifact = r.freeze(&bounce).expect("freeze");

    assert!(
        OnrampSession::thaw(&artifact, &life, None).is_err(),
        "one guest's save-state must not restore under another's code"
    );
}

/// A thawed reactor is itself freezable — the state hooks are re-declared after the thaw re-grants the
/// handlers, so a save-state can be taken, loaded, and taken again rather than degrading after one
/// round trip. The second freeze is taken with input queued but undrained, so a thaw that had lost
/// the hooks (an empty state riding the second artifact) is observable: the queued press steers the
/// live reactor and not the twice-thawed one.
#[test]
fn a_thawed_reactor_can_be_frozen_again() {
    let m = temen_encode::decode_module(BOUNCE).expect("decode bounce.temen");
    let mut live = OnrampSession::open(&m).expect("open");
    let _ = run_scripted(&mut live, 0, 5);
    let first = live.freeze(&m).expect("freeze");

    let mut thawed = OnrampSession::thaw(&first, &m, None).expect("thaw");
    let expected = run_scripted(&mut thawed, 5, 4);
    thawed.push_key(LEFT, 1); // queued, not yet polled — rides the second artifact only via the hooks
    let second = thawed.freeze(&m).expect("a thawed reactor freezes again");

    let mut twice = OnrampSession::thaw(&second, &m, None).expect("thaw the second artifact");
    assert_eq!(
        run_scripted(&mut twice, 9, 4),
        run_scripted(&mut thawed, 9, 4),
        "the second round trip is as faithful as the first"
    );
    assert!(!expected.is_empty());
}

// ---- #1718: the powerbox re-grants into a §14 child — fresh, and after a thaw -----------------
//
// Every on-ramp capability is granted **forkable**, so a guest can hand one to a §14 child by name (the
// op-17 grant record, the attenuation cards' mechanism) and the child reaches the *same* cells the page
// does: its `present` is the frame the page reads, it drains the queue the page pushes to, it reads the
// file the page served. A thaw must keep that. Its registrar hands the fork factory back with the
// handler, or a restored reactor could not re-grant what it could before its freeze.

/// How a case's reactor is brought up before the `tick` that spawns the child: opened, or opened then
/// frozen and thawed into a fresh reactor (the registrar path).
#[derive(Clone, Copy, Debug)]
enum Start {
    Fresh,
    Thawed,
}

/// `s` (at most 8 bytes) packed little-endian, as a guest stores it with one `i64.store`.
fn packed(s: &str) -> i64 {
    let mut b = [0u8; 8];
    b[..s.len()].copy_from_slice(s.as_bytes());
    i64::from_le_bytes(b)
}

/// A reactor whose `tick` spawns its child image (#2219: the program exports func 2 as `_child`,
/// and the host grants the image as `"child"`) detached, in a window of its own, paid from the
/// by-name `"budget"`, with exactly one capability, `cap`, re-granted by name. It joins the child
/// and writes the low byte of its result to stdout (`?` if the child could not resolve `cap`). A
/// grant the parent may not re-grant fails the spawn closed — op 17 traps `CapFault` on every
/// engine. `child_body` runs in the child with the resolved handle in `vh2: i32` and returns an
/// `i64`.
fn regrant_reactor(cap: &str, child_body: &str) -> temen_ir::Module {
    let len = cap.len();
    let fs_decls = if cap == "fs" {
        "type 0 func (i64, i64, i64) -> (i64)\n\
         type 1 interface { open: 0, read: 0 }\n\
         import 0 interface \"fs\" 1\n\
         data 16528 \"fs.msg\"\n"
    } else {
        ""
    };
    let src = format!(
        r#"memory 20
{fs_decls}data 16384 "instantiator"
data 16400 "{cap}"
data 16416 "stdout"
data 16496 "budget"
data 16512 "child"
export 0 func "_start" 0
export 1 func "tick" 1
export 2 func "_child" 2

func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  return vz
  }}
}}

func (i64) -> (i64) {{
block 0 (vsp: i64) {{
  vnp = i64.const 16384
  vnl = i64.const 12
  vinst = self.resolve vnp vnl
  vcp = i64.const 16400
  vcl = i64.const {len}
  vcap = self.resolve vcp vcl
  vbp0 = i64.const 16496
  vbl = i64.const 6
  vbud = self.resolve vbp0 vbl
  vchp = i64.const 16512
  vchl = i64.const 5
  vchild = self.resolve vchp vchl
  ; the grant record at 17536: {{name_off, name_len, handle, flags}}
  vg0 = i64.const 17536
  vgn = i32.const 16400
  i32.store vg0 vgn
  vgl = i32.const {len}
  i32.store vg0 vgl offset=4
  i32.store vg0 vcap offset=8
  vgz = i32.const 0
  i32.store vg0 vgz offset=12
  ; the spawn record at 17408 (temen_ir::SpawnRec): the child image, at its bootstrap (function 0,
  ; which calls func 2), its declared window, no pager or pre-mapped region, paid from `budget`,
  ; one grant
  vr0 = i64.const 17408
  vf0 = i64.const -4294967296
  i64.store vr0 vf0
  i32.store vr0 vchild offset=8
  i32.store vr0 vbud offset=12
  i64.store vr0 vg0 offset=16
  vn = i64.const 1
  i64.store vr0 vn offset=24
  vf6 = i64.const 4294967295
  i64.store vr0 vf6 offset=48
  vh = call.cap 6 0 (i64) -> (i32) vinst (vr0)
  vgot_st, vgot = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  vbp = i64.const 16432
  i64.store vbp vgot
  vop = i64.const 16416
  vol = i64.const 6
  vout = self.resolve vop vol
  vone = i64.const 1
  vw = call.cap 0 1 (i64, i64) -> (i64) vout (vbp, vone)
  vret = i64.const 0
  return vret
  }}
}}

; the child: its window holds the module's data, so the capability's name is at 16400 there too
func (i64) -> (i64) {{
block 0 (va: i64) {{
  vcp = i64.const 16400
  vcl = i64.const {len}
  vh = self.resolve vcp vcl
  vz = i32.const 0
  vmiss = i32.lt_s vh vz
  br_if vmiss 1() 2(vh)
}}
block 1 () {{
  vq = i64.const 63
  return vq
}}
block 2 (vh2: i32) {{
{child_body}
  }}
}}
"#
    );
    temen_text::parse_module(&src)
        .unwrap_or_else(|e| panic!("parse the {cap} re-grant reactor: {e:?}"))
}

/// The `display` child: presents a 1×1 frame (RGBA 11 22 33 44), answering `D` if `present` took it.
const PRESENT_CHILD: &str = "  vpx = i64.const 16448
  vrgba = i32.const 1144201745
  i32.store vpx vrgba
  vwh = i64.const 1
  vr = call.cap 268435456 0 (i64, i64, i64) -> (i64) vh2 (vpx, vwh, vwh)
  vd = i64.const 68
  vres = i64.add vr vd
  return vres";

/// The `keyboard` / `mouse` child: polls one event and answers its low 16 bits (`-1`, empty, reads as
/// `0xffff`), so the byte it answers is the one the page pushed.
const POLL_CHILD: &str = "  vm = i64.const 65535
  ve = call.cap 268435456 0 (i64) -> (i64) vh2 (vm)
  vk = i64.and ve vm
  return vk";

/// The `fs` child: maps `fs.msg`, opens `data.bin` through grouped `fs`, reads its first byte, and
/// answers it.
fn read_child() -> String {
    format!(
        "  vz0 = i64.const 0
  vmp = i64.const 16528
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vrlen = i64.const 65536
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz0, vrlen, vprot, vrep)
  vname2 = i64.const {}
  i64.store vbase vname2
  vnl = i64.const 8
  vfl = i64.const 1
  vfd = call.import 0.open (vz0, vnl, vfl)
  vroff = i64.const 32
  vone = i64.const 1
  vn = call.import 0.read (vfd, vroff, vone)
  vbuf = i64.add vbase vroff
  vb = i64.load8_u vbuf
  return vb",
        packed("data.bin")
    )
}

/// Bring up `m` (serving `file` through `fs` if given) the `start` way, feed `input`, run one `tick`,
/// and return what it wrote to stdout and the frame it presented.
fn regrant_tick(
    m: &temen_ir::Module,
    file: Option<(String, Vec<u8>)>,
    input: fn(&OnrampSession),
    start: Start,
) -> (Vec<u8>, Option<Frame>) {
    let mut r = match &file {
        Some((name, bytes)) => OnrampSession::open_with_fs(m, name.clone(), bytes.clone()),
        None => OnrampSession::open(m),
    }
    .expect("open");
    if let Start::Thawed = start {
        let artifact = r.freeze(m).expect("freeze");
        r = OnrampSession::thaw(&artifact, m, file).expect("thaw");
    }
    input(&r);
    let (status, stdout) = r.frame();
    assert_eq!(
        status,
        STATUS_OK,
        "{start:?}: tick trapped: {}",
        r.last_trap()
    );
    (stdout, r.take_frame())
}

/// The gate: each capability the page serves natively crosses into a §14 child and reaches the page's
/// own cells, on a fresh reactor and on a thawed one. (`webgpu` is granted only in the wasm build.)
/// Before #1718 every spawn here trapped `CapFault`: the handlers carried no fork factory, and a thaw
/// dropped any factory they had.
#[test]
fn every_powerbox_capability_re_grants_into_a_child_fresh_and_thawed() {
    let file = || Some(("data.bin".to_string(), b"F".to_vec()));
    type Case = (
        &'static str,
        String,
        Option<(String, Vec<u8>)>,
        fn(&OnrampSession),
        &'static [u8],
    );
    let cases: [Case; 4] = [
        ("display", PRESENT_CHILD.to_string(), None, |_| {}, b"D"),
        (
            "keyboard",
            POLL_CHILD.to_string(),
            None,
            |r| r.push_key(75, 1),
            b"K",
        ),
        (
            "mouse",
            POLL_CHILD.to_string(),
            None,
            |r| r.push_mouse(0, 77),
            b"M",
        ),
        ("fs", read_child(), file(), |_| {}, b"F"),
    ];
    for start in [Start::Fresh, Start::Thawed] {
        for (cap, body, served, input, answer) in &cases {
            let m = regrant_reactor(cap, body);
            let (stdout, frame) = regrant_tick(&m, served.clone(), *input, start);
            assert_eq!(
                String::from_utf8_lossy(&stdout),
                String::from_utf8_lossy(answer),
                "{cap} ({start:?}): `?` = the child could not resolve it"
            );
            if *cap == "display" {
                let f = frame.expect("the child's present is the frame the page reads");
                assert_eq!((f.width, f.height), (1, 1));
                assert_eq!(f.rgba, [0x11, 0x22, 0x33, 0x44], "{start:?}");
            }
        }
    }
}

// ---- #1457 items 3–4: the input tape and the keyframe ladder ---------------------------------
//
// A checkpoint alone only goes *back* to a point you thought to save. A `FrameTimeline` adds the
// two things that make that a scrub: it records what the driver fed the guest each tick, and it
// keeps a ring of keyframes (`CheckpointLadder<OnrampCheckpoint>`), so **any** recorded tick can
// be reconstructed — restore the nearest rung at or before it, re-feed the tape forward.
//
// The tape records the *driver*, not the guest. A session replays against its live powerbox, and
// everything those capabilities read from is already inside the checkpoint (the input queues, the
// `fs` cursors, the window) — the on-ramp powerbox grants no wall clock and no entropy — so the
// guest's crossings recompute rather than needing to be served from a recording. What is left
// outside the checkpoint is exactly what the host injects from the outside world, and that is what
// rides the tape.
//
// The timeline does not own the session: an embedder keeps its session in its own storage, and the
// wasm-JIT tier's tick is run by the embedder rather than by Rust. So every helper here takes both.

/// [`drive`], addressed to a timeline so the input lands on its tape. Keyed on the timeline's own
/// position, so a recording carries the same schedule the session-level cases use.
fn drive_timeline(t: &mut FrameTimeline, i: usize) {
    match i % 6 {
        0 => t.push_key(RIGHT, 1),
        2 => t.push_key(RIGHT, 0),
        3 => t.push_key(LEFT, 1),
        5 => t.push_key(LEFT, 0),
        _ => {}
    }
}

/// Run one tick through the timeline and take the frame it presented.
fn tl_frame(t: &mut FrameTimeline, r: &mut OnrampSession) -> Frame {
    assert_eq!(t.frame(r), STATUS_OK, "tick should keep going");
    r.take_frame().expect("tick presented a frame")
}

/// Extend the recording by `frames` frames, feeding the scripted input for each.
fn record(t: &mut FrameTimeline, r: &mut OnrampSession, frames: usize) -> Vec<u64> {
    (0..frames)
        .map(|_| {
            let i = t.tick();
            drive_timeline(t, i);
            frame_hash(&tl_frame(t, r))
        })
        .collect()
}

/// Play `frames` frames from wherever the timeline stands, replaying the tape — no new input, so the
/// recording is followed rather than branched.
fn play(t: &mut FrameTimeline, r: &mut OnrampSession, frames: usize) -> Vec<u64> {
    (0..frames).map(|_| frame_hash(&tl_frame(t, r))).collect()
}

/// Seek `t` to `target` via the split form and return how many ticks had to be replayed. Landing on
/// the right frame does not by itself prove the ladder did anything — a seek that silently re-ran
/// from tick 0 lands there too.
fn seek_counting(t: &mut FrameTimeline, r: &mut OnrampSession, target: usize) -> Option<usize> {
    if !t.seek_begin(r, target) {
        return None;
    }
    let mut steps = 0;
    while t.tick() < target {
        t.begin_tick(r);
        assert_eq!(r.frame().0, STATUS_OK);
        t.end_tick();
        steps += 1;
    }
    Some(steps)
}

/// The gate for the pair: **every** recorded tick is reachable, in any order, repeatedly, and each
/// one replays the frame it originally produced. This is warm ≡ cold again, now over a whole
/// recording rather than a single saved point.
fn a_timeline_seeks_to_any_recorded_tick(fixture: &[u8]) {
    const N: usize = 40;
    let mut r = open_fixture(fixture);
    let mut t = FrameTimeline::new(STRIDE, RING, 0);
    let recorded = record(&mut t, &mut r, N);
    assert_eq!((t.tick(), t.len()), (N, N));

    for target in [37usize, 3, 22, 0, 39, 22, 8] {
        assert!(t.seek(&mut r, target), "tick {target} is on the recording");
        assert_eq!(t.tick(), target);
        assert_eq!(
            play(&mut t, &mut r, 1),
            vec![recorded[target]],
            "frame {target} replays identically from a seek"
        );
    }

    assert!(
        !t.seek(&mut r, N + 1),
        "a position past the recording is not a position (#9c: refuse, never guess)"
    );
    assert!(
        recorded
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            > 1,
        "the fixture animates, so the gate is not vacuous"
    );
}

#[test]
fn a_timeline_seeks_to_any_recorded_tick_bounce() {
    a_timeline_seeks_to_any_recorded_tick(BOUNCE);
}

/// The grown-heap case again, now through the ladder: `life`'s grids live in `vm_map`-grown pages
/// above the mapped window, so every rung is imaging that tail and every replay depends on it.
#[test]
fn a_timeline_seeks_over_a_heap_grown_above_the_window() {
    a_timeline_seeks_to_any_recorded_tick(LIFE);
}

/// What the ladder is *for*: a backward seek costs the tail after the nearest rung, not the whole run.
/// Without this the tape alone would be correct and O(t) — exactly the replay-from-0 the debug
/// checkpoint ladder exists to avoid.
#[test]
fn the_ladder_bounds_a_backward_seek() {
    const N: usize = 40;
    let mut r = open_fixture(BOUNCE);
    let mut t = FrameTimeline::new(STRIDE, 8, 0);
    let recorded = record(&mut t, &mut r, N);
    assert_eq!(
        t.keyframe_ticks(),
        vec![0, 8, 16, 24, 32],
        "a rung every stride"
    );

    let steps = seek_counting(&mut t, &mut r, 39).expect("seek to 39");
    assert!(
        steps <= STRIDE,
        "a seek to 39 replays from the rung at 32, not from 0 (ran {steps} ticks)",
    );
    assert_eq!(play(&mut t, &mut r, 1), vec![recorded[39]]);

    // And a seek *forward* inside the recording needs no rewind at all — it just keeps replaying from
    // where the session already stands, so dragging a scrub bar forward costs the frames it crosses.
    assert!(t.seek(&mut r, 4));
    let forward_steps = seek_counting(&mut t, &mut r, 20).expect("seek forward to 20");
    assert_eq!(
        forward_steps, 16,
        "a forward seek replays only the frames between here and there"
    );
    assert_eq!(play(&mut t, &mut r, 1), vec![recorded[20]]);
}

/// Steering differently from a rewound position is a **branch**: the recorded future is gone, and so
/// are the rungs that described it. This is the property a scrub bar needs the moment the user
/// rewinds and then plays — without it the timeline would claim a future that cannot happen.
#[test]
fn new_input_in_the_past_branches_the_timeline() {
    let mut r = open_fixture(BOUNCE);
    let mut t = FrameTimeline::new(4, 8, 0);
    let recorded = record(&mut t, &mut r, 24);
    assert_eq!(t.len(), 24);

    assert!(t.seek(&mut r, 10));
    // `bounce` steers on key-*downs* and ignores releases, so branch with the opposite direction: the
    // recorded run is heading left here (LEFT↓ at tick 9), and this turns it right on tick 10 itself
    // rather than only diverging later when the truncated RIGHT↓ at tick 12 fails to arrive.
    t.push_key(RIGHT, 1);
    assert_eq!(t.len(), 10, "the abandoned future leaves the tape");
    assert!(
        t.keyframe_ticks().iter().all(|&k| k <= 10),
        "and its keyframes go with it: {:?}",
        t.keyframe_ticks()
    );

    let branch = play(&mut t, &mut r, 6);
    assert_eq!(t.len(), 16, "the branch is the recording now");
    assert_ne!(
        branch,
        recorded[10..16].to_vec(),
        "steering differently really does diverge"
    );

    // The branch is a recording like any other — seekable, replayable. A scrub bar keeps working
    // after the user plays their own way.
    assert!(t.seek(&mut r, 10));
    assert_eq!(
        play(&mut t, &mut r, 6),
        branch,
        "the new timeline replays like any other"
    );
}

/// The ring is a memory budget, and tick 0 is pinned inside it. A ring that could evict the start
/// would leave a region of the scrub track the user can see and cannot drag to; pinning it means the
/// worst case is a long replay rather than a refusal.
#[test]
fn the_ring_is_bounded_and_pins_the_start() {
    const SMALL: usize = 3;
    let mut r = open_fixture(LIFE);
    let mut t = FrameTimeline::new(4, SMALL, 0);
    let recorded = record(&mut t, &mut r, 40);

    let rungs = t.keyframe_ticks();
    assert!(
        rungs.len() <= SMALL,
        "the ring is a budget, not a suggestion: {rungs:?}"
    );
    assert_eq!(
        rungs[0], 0,
        "tick 0 is pinned, so the start of the run stays reachable"
    );
    let one = r.checkpoint().expect("capturable").held_bytes();
    assert!(t.held_bytes() > 0 && t.held_bytes() <= SMALL * one);

    // The pin earning its keep: a tick the ring passed long ago is still reachable, by replaying from
    // 0 rather than refusing.
    assert!(t.seek(&mut r, 17));
    assert_eq!(play(&mut t, &mut r, 1), vec![recorded[17]]);
    assert!(t.seek(&mut r, 0));
    assert_eq!(play(&mut t, &mut r, 1), vec![recorded[0]]);
}

/// The **byte** bound, which is the one that matters for a real guest: a count alone means "8 rungs"
/// is a few KiB for `bounce` and 128 MiB for Doom. The ladder holds each rung as the pages it changed
/// since the rung below (#1459), so the ceiling counts those, and it still bites before the count
/// does — never dropping below the pin.
#[test]
fn the_ring_honours_a_byte_budget_under_the_count() {
    let mut r = open_fixture(LIFE);
    let one = r.checkpoint().expect("capturable").held_bytes();
    // Room for the first rung's whole window and a page more, against a count of sixteen.
    let budget = one + 4096;
    let mut t = FrameTimeline::new(4, 16, budget);
    let recorded = record(&mut t, &mut r, 40);

    let rungs = t.keyframe_ticks();
    assert!(
        rungs.len() < 10 && t.held_bytes() <= budget,
        "the byte ceiling bit before the count did: {rungs:?} holding {} of {budget}",
        t.held_bytes(),
    );
    assert_eq!(rungs[0], 0, "the pin survives a budget that tight");
    assert!(
        t.seek(&mut r, 21),
        "and the run is still fully seekable through it"
    );
    assert_eq!(play(&mut t, &mut r, 1), vec![recorded[21]]);
}

/// What #1459 buys: a rung holds only the pages the guest changed since the rung below, so a budget
/// of two and a half windows, which held two flat rungs, holds every rung of a short `life` run, and
/// each still replays its frame.
#[test]
fn rungs_hold_only_the_pages_the_guest_changed() {
    let mut r = open_fixture(LIFE);
    let one = r.checkpoint().expect("capturable").mapped_bytes() as usize;
    let budget = one * 2 + one / 2;
    let mut t = FrameTimeline::new(4, 16, budget);
    let recorded = record(&mut t, &mut r, 40);

    let rungs = t.keyframe_ticks();
    assert_eq!(rungs.len(), 10, "every rung fits: {rungs:?}");
    assert!(
        t.held_bytes() < 2 * one,
        "ten rungs in less than two windows: {} of {one} each",
        t.held_bytes()
    );
    for tick in [0, 9, 21, 39] {
        assert!(t.seek(&mut r, tick));
        assert_eq!(play(&mut t, &mut r, 1), vec![recorded[tick]], "tick {tick}");
    }
}

/// **Inertness pin** (INVARIANTS #9b): a run recorded and keyframed presents exactly the frames a
/// plain run does. Taping is a read of the driver's own input and keyframing a read of the window;
/// neither is visible to the guest.
#[test]
fn recording_a_timeline_does_not_perturb_the_run() {
    let mut plain = open_fixture(LIFE);
    let mut taped = open_fixture(LIFE);
    let mut t = FrameTimeline::new(3, 4, 0);
    for i in 0..15 {
        drive(&plain, i);
        drive_timeline(&mut t, i);
        let a = frame_hash(&stepped(&mut plain));
        let b = frame_hash(&tl_frame(&mut t, &mut taped));
        assert_eq!(a, b, "frame {i} is unchanged by taping and keyframing it");
    }
}

/// The seam where the tape and the checkpoint meet, and the one place they could overlap: a
/// keyframe is taken **before** the tick's input reaches the queues. Taken after, that input would
/// sit in both the rung *and* the tape, and every replay from that rung would feed it twice.
///
/// The fixtures cannot witness that through their frames. `bounce` and `life` drain their whole queue
/// every tick and fold it into a direction, so a duplicated event is invisible to them — whereas the
/// `keyboard` ABI explicitly allows a guest to take one event per tick (`poll` "dequeues one packed
/// event, or -1", which is how Doom's `DG_GetKey` is pumped), and such a guest would drift a frame per
/// rung. So this asserts it where it *is* visible: a rung, restored and frozen, must be byte-identical
/// to a session driven the same way that was never handed that tick's input — and the first assertion
/// pins that the two states are distinguishable at all, so passing means something.
#[test]
fn a_keyframe_holds_the_state_before_its_tick_of_input() {
    const AT: usize = 6; // `drive` offers input at tick 6, so the rung there has something to hold
    let m = temen_encode::decode_module(BOUNCE).expect("decode bounce.temen");

    // The two states the rung at tick 6 could be in: driven to that boundary, frozen once before tick
    // 6's input is offered and once after.
    let mut plain = OnrampSession::open(&m).expect("open");
    let _ = run_scripted(&mut plain, 0, AT);
    let before = plain.freeze(&m).expect("freeze at the boundary");
    drive(&plain, AT); // tick 6's input: queued, not yet polled
    let after = plain.freeze(&m).expect("freeze with it queued");
    assert_ne!(
        before, after,
        "queued input is visible in a frozen session, so this gate can tell the two apart"
    );

    let mut r = OnrampSession::open(&m).expect("open");
    let mut t = FrameTimeline::new(AT, 8, 0);
    let _ = record(&mut t, &mut r, 18);
    assert!(t.keyframe_ticks().contains(&AT), "there is a rung at {AT}");
    assert!(
        t.seek(&mut r, AT),
        "seek to the rung itself, so it is restored and nothing is replayed"
    );
    assert_eq!(
        r.freeze(&m).expect("freeze the restored rung"),
        before,
        "a rung holds the state *before* its tick's input, so a replay feeds that input exactly once"
    );
}

/// The **split** form the wasm-JIT tier needs: `begin_tick` / run the tick yourself / `end_tick`,
/// with `seek_begin` for the reposition half. An embedder whose tick is emitted wasm run by a JS host
/// cannot hand Rust a `step`, so if this did not exist it would grow its own ladder — which is exactly
/// what the playground page had before this (INVARIANTS #15). Driving the split form by hand must
/// produce the same recording the self-driving `frame` does.
#[test]
fn the_split_form_records_and_seeks_like_the_self_driving_one() {
    let mut whole = open_fixture(BOUNCE);
    let mut tw = FrameTimeline::new(STRIDE, RING, 0);
    let expected = record(&mut tw, &mut whole, 24);

    let mut split = open_fixture(BOUNCE);
    let mut ts = FrameTimeline::new(STRIDE, RING, 0);
    let mut got = Vec::new();
    for _ in 0..24 {
        let i = ts.tick();
        drive_timeline(&mut ts, i);
        ts.begin_tick(&mut split);
        assert_eq!(split.frame().0, STATUS_OK); // the embedder's own tick
        ts.end_tick();
        got.push(frame_hash(&split.take_frame().expect("a frame")));
    }
    assert_eq!(got, expected, "hand-driven ticks record the same run");
    assert_eq!(
        ts.keyframe_ticks(),
        tw.keyframe_ticks(),
        "and the same ladder"
    );

    // And the split seek: reposition, then run the tail yourself.
    assert!(ts.seek_begin(&mut split, 9));
    while ts.tick() < 9 {
        ts.begin_tick(&mut split);
        assert_eq!(split.frame().0, STATUS_OK);
        ts.end_tick();
    }
    assert_eq!(ts.tick(), 9);
    assert_eq!(
        play(&mut ts, &mut split, 4),
        expected[9..13].to_vec(),
        "a hand-driven seek lands where the self-driving one does"
    );
}

/// A session over Universal B `fs` (#1697 / #3568): `_start` maps `fs.msg`, writes "hi" to a
/// scratch file and rewinds it; each `tick` reads one byte and writes it to stdout.
fn fs_reactor() -> temen_ir::Module {
    let stdout = temen_ir::handles::pack(0, 1);
    let src = format!(
        r#"memory 16
type 0 func (i64, i64, i64) -> (i64)
type 1 interface {{ open: 0, read: 0, write: 0, seek: 0 }}
import 0 interface "fs" 1
data 40960 "fs.msg"
func () -> (i64) {{
block 0 () {{
  z = i64.const 0
  mp = i64.const 40960
  ml = i64.const 6
  msg = self.resolve mp ml
  base = i64.const 131072
  rlen = i64.const 65536
  prot = i32.const 3
  mr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) msg (base, z, rlen, prot)
  f = i64.const 102
  i64.store base f
  woff = i64.const 32
  wbuf = i64.add base woff
  hi = i64.const 26984
  i64.store wbuf hi
  one = i64.const 1
  flags = i64.const 19
  fd = call.import 0.open (z, one, flags)
  slot = i64.const 40976
  i64.store slot fd
  two = i64.const 2
  w = call.import 0.write (fd, woff, two)
  s = call.import 0.seek (fd, z, z)
  return z
  }}
}}
func (i64) -> (i64) {{
block 0 (sp: i64) {{
  slot = i64.const 40976
  fd = i64.load slot
  roff = i64.const 64
  one = i64.const 1
  z = i64.const 0
  n = call.import 0.read (fd, roff, one)
  base = i64.const 131072
  rbuf = i64.add base roff
  out = i64.const 40984
  b = i32.load8_u rbuf
  i32.store8 out b
  h = i32.const {stdout}
  w = call.cap 0 1 (i64, i64) -> (i64) h (out, one)
  return z
  }}
}}
export 0 func "_start" 0
export 1 func "tick" 1
"#
    );
    temen_text::parse_module(&src).expect("parse the fs session")
}

/// The scratch file a guest wrote through `fs` rides the artifact, cursor and all, and the on-ramp
/// thaw re-grants `fs` from it: the thawed guest reads on from where it left off (#1697).
#[test]
fn a_thawed_reactor_reads_on_from_its_fs_file() {
    let m = fs_reactor();
    let mut live = OnrampSession::open(&m).expect("open the fs session");
    assert_eq!(live.frame(), (STATUS_OK, b"h".to_vec()));

    let artifact = live.freeze(&m).expect("freeze an fs session");
    assert_eq!(live.frame(), (STATUS_OK, b"i".to_vec()));

    let mut thawed = OnrampSession::thaw(&artifact, &m, None).expect("thaw re-grants fs");
    assert_eq!(
        thawed.frame(),
        (STATUS_OK, b"i".to_vec()),
        "the thawed guest reads the file it wrote, from its cursor"
    );
}

/// `#1719`: `OnrampCaps::fs` runs on `temen_fs::MemFsHandle::with_base_file`, so freezing a
/// session serving a large immutable asset (like DOOM's WAD) omits the base bytes from the
/// artifact, thaws cleanly when the same base file is re-supplied, and refuses thaw when absent.
#[test]
fn base_fs_overlay_omits_large_base_file_from_artifact_and_fails_closed_when_absent() {
    let mut blob = vec![0xA5u8; 256 * 1024];
    for (i, b) in blob.iter_mut().take(256).enumerate() {
        *b = i as u8;
    }
    let m = temen_encode::decode_module(FSREAD).expect("decode fsread.temen");
    let mut live = OnrampSession::open_with_fs(&m, "data.bin".to_string(), blob.clone())
        .expect("open fsread with 256 KiB base file");
    let first = frame_hash(&stepped(&mut live));

    let artifact = live
        .freeze(&m)
        .expect("freeze session with 256 KiB base file");
    assert!(
        artifact.len() < 128 * 1024,
        "artifact ({} B) must omit the 256 KiB immutable base file (#1719)",
        artifact.len()
    );

    // Omitting the base file (or supplying the wrong filename) on thaw must fail closed.
    assert!(
        OnrampSession::thaw(&artifact, &m, None).is_err(),
        "thaw without re-supplying the base file must fail closed"
    );
    assert!(
        OnrampSession::thaw(&artifact, &m, Some(("other.bin".to_string(), blob.clone()))).is_err(),
        "thaw with a mismatched base filename must fail closed"
    );

    // Re-supplying the base file thaws cleanly and continues identically.
    let mut thawed = OnrampSession::thaw(&artifact, &m, Some(("data.bin".to_string(), blob)))
        .expect("thaw with re-supplied base file");
    assert_eq!(
        frame_hash(&stepped(&mut thawed)),
        first,
        "thawed session renders identically with re-supplied base file"
    );
}
