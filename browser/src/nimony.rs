//! **nimony's own driver, in the browser** (#958). `nimony t` builds a program as it does on a host:
//! it parses the program's dependency graph, writes a build plan and runs nifmake over it, which
//! spawns every step through `/bin/sh` — nifler2 and nimsem per module, shoggoth (hexer), then
//! temen-link — and nimsem's compile-time evaluation builds and runs programs of its own. The process
//! tree runs on the browser's interpreter tier, over one POSIX personality and its memfs, as the
//! self-hosted lane runs it natively (`scripts/ci/nim-selfhost-lane.sh`); a **leaf** process — one
//! that cannot park, such as shoggoth and nifler2, or one that parks only on its pipes and its children
//! where the host can suspend its emitted frames, such as nimsem — runs whole on the emitted tier
//! (#1896).

use std::sync::{Arc, Mutex, OnceLock};

use temen_ir::Module;
use temen_kernel::{ContextExit, Trap};
use temen_runtime::{
    CoopPump, Engine, Footprint, LeafEmitter, LeafOffer, ProgramEmit, PumpStep, RunConfig,
    TierUpConfig,
};

use crate::{
    blob_entries, posix_runtime_build, stash, LAST_STATUS, STATUS_DECODE_ERR, STATUS_EXIT,
    STATUS_OK, STATUS_TRAP, STATUS_UNSUPPORTED,
};

/// A decoded, cap-call-outlined toolchain module paired with its lazily-compiled `temen-runtime`
/// [`Engine`], shared by `Arc` across builds and commands (`#2087`, `#2366`).
#[derive(Clone)]
pub struct PreparedTool {
    inner: Arc<PreparedToolInner>,
}

struct PreparedToolInner {
    module: Arc<Module>,
    engine: OnceLock<Option<Engine>>,
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    digest: OnceLock<[u8; 32]>,
}

impl PreparedTool {
    pub fn new(module: impl Into<Arc<Module>>) -> Self {
        Self {
            inner: Arc::new(PreparedToolInner {
                module: module.into(),
                engine: OnceLock::new(),
                #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
                digest: OnceLock::new(),
            }),
        }
    }

    pub fn module(&self) -> &Arc<Module> {
        &self.inner.module
    }

    pub fn engine(&self) -> Option<Engine> {
        self.inner
            .engine
            .get_or_init(|| temen_runtime::compile_bytecode(&self.inner.module).ok())
            .clone()
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    pub fn digest(&self) -> [u8; 32] {
        *self
            .inner
            .digest
            .get_or_init(|| temen_runtime::module_digest(&self.inner.module))
    }
}

/// What a build left: how the driver ended, what it printed, what the run held at its end, and the
/// personality whose memfs holds what it built.
pub struct NimBuild {
    pub status: i32,
    pub exit_code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub footprint: Footprint,
    pub posix: temen_posix::Posix,
    /// How many processes ran whole as leaves, tiered up at their entry (#1896).
    pub leaves: usize,
    /// How many calls parked in a leaf and were resumed.
    pub resumes: usize,
}

/// Build the shared `(Engine, RunConfig, Posix)` for a nimony session (`#2376`, Invariant #15):
/// used by both the cooperative pump ([`nim_open`]) and Executor 2 ([`temen_par_powerbox_nim`]).
pub(crate) fn nim_build_cfg(
    driver: &PreparedTool,
    commands: &[(PreparedTool, Vec<&str>)],
    dir: Option<&temen_posix::Posix>,
    files: &[(&str, &[u8])],
    argv: &[&[u8]],
    cwd: &str,
) -> Option<(Engine, RunConfig, temen_posix::Posix)> {
    let env = [("PATH", "/bin")];
    let driver_eng = driver.engine()?;
    let cmd_engs: Vec<(Engine, Vec<&str>)> = commands
        .iter()
        .map(|(tool, paths)| Some((tool.engine()?, paths.clone())))
        .collect::<Option<Vec<_>>>()?;
    let (mut cfg, posix) = posix_runtime_build(
        driver.module(),
        &driver_eng,
        argv,
        &env,
        &[],
        &cmd_engs,
        false,
        true,
    )?;
    if let Some(dir) = dir {
        posix.adopt_files(dir);
    }
    for path in [
        format!("{cwd}/bin/temen-link"),
        "/bin/temen-link".to_string(),
    ] {
        posix.register_host_command(&path, Arc::new(native_link));
    }
    posix.set_cwd(cwd);
    // In the order given: the memfs stamps write order into `st_mtim`, which the freshness checks
    // of nimony's `deps.nim` and of nifmake read, so a tree's sources go in before anything made
    // from them. Over `dir`, a file it already holds keeps its stamp.
    for (path, bytes) in files {
        posix.write_file_if_changed(path, bytes);
    }
    cfg.reserved_size_log2 = Some(temen_ir::DEFAULT_RESERVED_LOG2);
    Some((driver_eng, cfg, posix))
}

/// Open `driver` (nimony) with `argv`, in `cwd`, over a memfs holding `files`. `commands` are what
/// its processes can exec, each module at its paths: for nimony's toolchain, `<tree>/bin/<tool>`,
/// where the driver looks for a tool, and `/bin/<tool>`, where the shell's `PATH` walk does. They may
/// also run the programs they build. The run pauses to tier up each leaf process `leaf` emits
/// ([`PumpStep::TierUp`]); without `leaf` every process interprets. `None` when the driver is not a
/// program this tier runs.
///
/// With `dir`, the personality of an earlier build, this one continues in its directory (#2099):
/// its files move here, and of `files` only those that differ from what it holds are written. A
/// file left as it was keeps its write stamp, so nimony's freshness checks find what that build made
/// from it up to date, as they would in a directory on a host that it builds in again.
///
/// `temen-link` is served natively at both of its paths ([`native_link`]), so `commands` need not
/// carry it.
///
/// The driver runs the compiled [`Engine`] its preparation keeps ([`PreparedTool::engine`]), as
/// each command runs its grant's, so a caller that keeps them prepared across builds (the card's
/// toolchain, #2087) compiles each of them once (#2366).
pub fn nim_open(
    driver: &PreparedTool,
    commands: &[(PreparedTool, Vec<&str>)],
    dir: Option<&temen_posix::Posix>,
    files: &[(&str, &[u8])],
    argv: &[&[u8]],
    cwd: &str,
    leaf: Option<LeafEmitter>,
) -> Option<(CoopPump, temen_posix::Posix)> {
    let (driver_eng, mut cfg, posix) = nim_build_cfg(driver, commands, dir, files, argv, cwd)?;
    // No region of the driver tiers up: it spawns and waits, and a tiered-up region cannot park. With
    // `leaf` it runs whole as a leaf instead, where its host suspends a leaf's frames when it parks.
    // Emitted code addresses its window as one span, so the window is a run root's of the driver's
    // declared memory (`root_window`: a memory of its own on the threads build, #1414 5d), not the
    // engine's own reservation, which is one span only where it is an `mmap`, so on wasm the driver
    // ran interpreted (#2608). Without one it runs there still, interpreted.
    let back = leaf
        .as_ref()
        .and(driver.module().memory)
        .and_then(|mc| crate::root_window(1 << mc.size_log2));
    cfg.external_region = back;
    #[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
    if leaf.is_some() {
        cfg.child_window = Some(Arc::new(|sz| crate::root_window(1u64 << sz)));
    }
    let tierup = TierUpConfig {
        root_fallback: None,
        root: ProgramEmit::default(),
        leaf,
        modules: None,
        linked: None,
    };
    let run = CoopPump::new_with_tierup(driver_eng, 0, &[], cfg, tierup).ok()?;
    Some((run, posix))
}

/// Run nimony's driver to its end ([`nim_open`]). With `leaves`, each leaf process tiers up at its
/// entry, and this serves it by bouncing the entry: the nested interpretation an emitted image's own
/// ops bounce into, so the native stand-in for running it emitted. When that bounce parks, its frames
/// are what the stand-in holds, suspended, until the resume hands it the entry's results.
pub fn nim_build(
    driver: &Module,
    commands: &[(&Module, Vec<&str>)],
    dir: Option<&temen_posix::Posix>,
    files: &[(&str, &[u8])],
    argv: &[&[u8]],
    cwd: &str,
    leaves: bool,
) -> Option<NimBuild> {
    let leaf: Option<LeafEmitter> = match leaves {
        true => Some(Arc::new(|_: &LeafOffer| true)),
        false => None,
    };
    let commands: Vec<(PreparedTool, Vec<&str>)> = commands
        .iter()
        .map(|(m, paths)| (prepare_tool((*m).clone()), paths.clone()))
        .collect();
    let driver = prepare_tool(driver.clone());
    let (mut run, posix) = nim_open(&driver, &commands, dir, files, argv, cwd, leaf)?;
    let (mut ran, mut resumes) = (0, 0);
    let end = loop {
        match run.run_clockless() {
            PumpStep::TierUp { func, argv, .. } => {
                ran += 1;
                let mut io = argv.to_vec();
                io.resize(io.len().max(1), 0);
                match run.bounce(func, &mut io, None) {
                    Ok(Some(n)) => run.deliver_tierup(&io[..n]),
                    Ok(None) => {}
                    Err(t) => run.deliver_tierup_trap(t),
                }
            }
            PumpStep::Resume { results } => {
                resumes += 1;
                run.deliver_tierup(&results);
            }
            end => break end,
        }
    };
    let (status, exit_code) = match end {
        PumpStep::Done(out) => match out.exit {
            ContextExit::Returned(_) => (STATUS_OK, 0),
            ContextExit::Exited(code) | ContextExit::Trapped(Trap::Exit(code)) => {
                (STATUS_EXIT, code)
            }
            ContextExit::Trapped(_) => (STATUS_TRAP, 0),
        },
        _ => (STATUS_UNSUPPORTED, 0),
    };
    Some(NimBuild {
        status,
        exit_code,
        stdout: posix.stdout(),
        stderr: posix.stderr(),
        footprint: run.footprint(),
        posix,
        leaves: ran,
        resumes,
    })
}

/// The toolchain's `temen-link`, run natively: [`temen_leng::link_command`], the function the in-guest
/// `temen-link` is built from, over the files of the process that exec'd it. Interpreted, the same
/// link of a 7-module program took 30–40 s on this tier; natively it takes a fraction of a second, and
/// the module it writes is the same (#958).
fn native_link(argv: &[String], files: &mut dyn temen_posix::CommandFiles) -> i32 {
    let (names, sigs) = temen_posix::cap_vtable();
    let args: Vec<&str> = argv.iter().skip(1).map(String::as_str).collect();
    let files = core::cell::RefCell::new(files);
    temen_leng::link_command(
        &args,
        (&names, &sigs),
        &mut |path| files.borrow_mut().read(path),
        &mut |path, bytes| files.borrow_mut().write(path, bytes),
    )
}

/// #1896 — a nimony build open as a cooperative tier-up session ([`temen_nim_open`]): the
/// personality whose memfs holds the tree. The leaf images the build emitted are the session's
/// ([`crate::Programs`]).
pub(crate) struct NimSession {
    posix: temen_posix::Posix,
    /// The toolchain it builds with ([`Toolchain::token`]).
    token: u32,
}

// ---- nimony's module-stem hash (gear2/modnames.nim + lib/tinyhashes.nim), reproduced exactly -------

fn uhash(s: &str) -> u32 {
    let mut h: u32 = 0;
    for c in s.bytes() {
        h = h.wrapping_add(c as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h = h.wrapping_add(h << 15);
    h
}

fn base36(mut id: u32) -> String {
    const B36: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    let mut r = String::new();
    while id > 0 {
        r.push(B36[(id % 36) as usize] as char);
        id /= 36;
    }
    r
}

fn relative_path(path: &str, base: &str) -> String {
    let p: Vec<&str> = path
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    let b: Vec<&str> = base
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();
    let mut i = 0;
    while i < p.len() && i < b.len() && p[i] == b[i] {
        i += 1;
    }
    let mut out: Vec<&str> = vec![".."; b.len() - i];
    out.extend_from_slice(&p[i..]);
    out.join("/")
}

/// `gear2/modnames.moduleSuffix` — `name[0..3]` + base36(`uhash`) of the shortest of the file's path
/// relative to the cwd (`/`) and to each search path (`/lib`).
pub fn module_suffix(file: &str) -> String {
    let mut rel = relative_path(file, "/");
    let c = relative_path(file, "/lib");
    if c.len() < rel.len() {
        rel = c;
    }
    let name = rel.rsplit('/').next().unwrap_or(&rel);
    let name = name.strip_suffix(".nim").unwrap_or(name);
    let mut stem: String = name.chars().take(3).collect();
    stem.push_str(&base36(uhash(&rel)));
    stem
}

/// nimony's module-stem hash for `[path)`, a path relative to the build's directory ([`module_suffix`]),
/// onto the stdout slot; returns its length. The card finds the module a build of `prog.nim` linked by
/// it: `nimcache/t/<stem>/prog.temen`.
///
/// # Safety
/// `(path_ptr, path_len)` must be a live `temen_alloc`ation the host just filled.
#[no_mangle]
pub unsafe extern "C" fn temen_nim_module_suffix(path_ptr: *const u8, path_len: usize) -> usize {
    let path = String::from_utf8_lossy(unsafe { core::slice::from_raw_parts(path_ptr, path_len) })
        .into_owned();
    let bytes = module_suffix(&path).into_bytes();
    let len = bytes.len();
    unsafe { stash(&mut *core::ptr::addr_of_mut!(crate::OUT), bytes) };
    len
}

/// #2087 — a build's toolchain, decoded and prepared: nimony, and its commands with their paths.
struct Toolchain {
    /// What [`temen_nim_toolchain`] named it by: no other toolchain has it.
    token: u32,
    driver_bytes: Vec<u8>,
    cmds_bytes: Vec<u8>,
    driver: PreparedTool,
    commands: Vec<(Vec<String>, PreparedTool)>,
    /// #2099 — the directory its builds share: the personality of the last one to end, whose memfs
    /// [`temen_nim_file`] reads and the next build continues in. A new toolchain starts from the
    /// files it is given.
    dir: Option<temen_posix::Posix>,
}

/// A toolchain module as both tiers run it: its host calls and scheduler ops outlined into one-op
/// wrappers ([`temen_wasm_jit::outline_cap_calls`]). A function whose only op outside the emitter's
/// subset is such a call (a `call.import` of the POSIX layer, nim's futex wait) then emits, and only
/// the wrapper runs on the interpreter when the leaf bounces (#2608). The interpreter runs the same
/// module, so the two tiers agree on every function index.
fn prepare_tool(mut m: Module) -> PreparedTool {
    temen_wasm_jit::outline_cap_calls(&mut m);
    PreparedTool::new(m)
}

/// The toolchain [`temen_nim_toolchain`] made current ([`toolchain_in`]). `Mutex` rather than
/// `static mut` so Executor 2 Workers and the page share the same prepared toolchain and persistent
/// build directory safely (#2376).
static TOOLCHAIN: Mutex<Option<Toolchain>> = Mutex::new(None);

/// The next new toolchain's [`Toolchain::token`].
static NEXT_TOKEN: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(1);

/// The toolchain of `driver` and `cmds`: `slot`'s when its bytes are these, else decoded and
/// prepared now, under a new token, and kept in `slot` for the next build. A host that installs the
/// same ones again keeps them, so only the first install decodes and prepares them (#2087).
fn toolchain_in<'s>(
    slot: &'s mut Option<Toolchain>,
    driver: &[u8],
    cmds: &[u8],
) -> Result<&'s mut Toolchain, i32> {
    if !slot
        .as_ref()
        .is_some_and(|t| t.driver_bytes == driver && t.cmds_bytes == cmds)
    {
        let decode = |b| temen_encode::decode_module(b).map_err(|_| STATUS_DECODE_ERR);
        let entries = blob_entries(cmds);
        let commands: Vec<(Vec<String>, PreparedTool)> = entries
            .iter()
            .map(|(paths, b)| {
                let m = prepare_tool(decode(b)?);
                Ok((paths.lines().map(String::from).collect(), m))
            })
            .collect::<Result<_, i32>>()?;
        // nimony is one of its own commands: a driver that is one runs that command's grant, so it
        // and its execs of itself share one program.
        let prepared = match entries.iter().position(|(_, b)| *b == driver) {
            Some(i) => commands[i].1.clone(),
            None => prepare_tool(decode(driver)?),
        };
        *slot = Some(Toolchain {
            token: NEXT_TOKEN.fetch_add(1, core::sync::atomic::Ordering::Relaxed),
            driver_bytes: driver.to_vec(),
            cmds_bytes: cmds.to_vec(),
            driver: prepared,
            commands,
            dir: None,
        });
    }
    slot.as_mut().ok_or(STATUS_DECODE_ERR)
}
/// The file the most recent [`temen_nim_file`] read ([`temen_nim_file_ptr`]).
static mut FILE: (*mut u8, usize) = (core::ptr::null_mut(), 0);

impl NimSession {
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    pub(crate) fn new(posix: temen_posix::Posix, token: u32) -> Self {
        Self { posix, token }
    }
}

/// A nim session's run ended: keep its memfs as its toolchain's directory, for [`temen_nim_file`]
/// and the next build, and hand back what it printed.
pub(crate) fn finish(nim: NimSession) -> (Vec<u8>, Vec<u8>) {
    let out = (nim.posix.stdout(), nim.posix.stderr());
    let mut guard = TOOLCHAIN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(tc) = guard.as_mut().filter(|tc| tc.token == nim.token) {
        tc.dir = Some(nim.posix);
    }
    out
}

/// Make nimony's toolchain the one [`temen_nim_open`] (and [`temen_par_powerbox_nim`]) builds with:
/// `[driver)`, nimony's module, and `[cmds)` the commands, a registry blob ([`blob_entries`]) whose
/// entry names list a module's paths, one per line. Bytes that are the current toolchain's keep it,
/// and the directory its builds left; other bytes are decoded and prepared, and their builds start
/// in an empty directory (#2087). Returns the toolchain's token, which is positive, or a negative
/// status. A host installs its toolchain once and opens each build by the token, so a build ships
/// only what it changes (#2366).
///
/// # Safety
/// Each `(ptr, len)` must be a live [`crate::temen_alloc`]ation the host filled, or `(null, 0)`.
#[no_mangle]
pub unsafe extern "C" fn temen_nim_toolchain(
    driver_ptr: *const u8,
    driver_len: usize,
    cmds_ptr: *const u8,
    cmds_len: usize,
) -> i64 {
    // SAFETY: the caller's contract.
    let (driver, cmds) = unsafe {
        (
            crate::host_slice(driver_ptr, driver_len),
            crate::host_slice(cmds_ptr, cmds_len),
        )
    };
    let mut guard = TOOLCHAIN.lock().unwrap_or_else(|e| e.into_inner());
    let token = toolchain_in(&mut guard, driver, cmds).map(|tc| tc.token);
    drop(guard);
    // SAFETY: single-threaded main-thread status slot.
    unsafe { LAST_STATUS = token.err().unwrap_or(STATUS_OK) };
    match token {
        Ok(t) => i64::from(t),
        Err(s) => -i64::from(s),
    }
}

/// Open nimony's driver ([`nim_open`]) as the cooperative tier-up session the `temen_coop_*`
/// exports drive (`driveCoopTierupRun`): the process tree runs on the interpreter, and each leaf
/// process pauses the run as a `COOP_RUN_TIERUP` of its own program ([`crate::temen_coop_module`])
/// to run whole on the emitted tier (#1896). `token` names the toolchain it builds with
/// ([`temen_nim_toolchain`]), which must still be the current one; `[files)` is a blob of
/// `path → bytes` written over the directory that toolchain's last build left ([`nim_open`]), so a
/// toolchain's first build passes its whole tree and a later one only what it changes; `[argv)` its
/// arguments, each NUL-terminated; `[cwd)` the directory it runs in. `suspend` is non-zero when the
/// driver can suspend a leaf's emitted frames where a call parks (JSPI): a leaf process that parks
/// only on its pipes and its children then runs emitted too, and a parked call surfaces as
/// [`crate::COOP_RUN_RESUME`] once it returns. Returns `0`, or a negative status. When the run is
/// done the exit code, stdout and stderr read back as after any run, and [`temen_nim_file`] reads
/// what the build wrote.
///
/// # Safety
/// Each `(ptr, len)` must be a live [`crate::temen_alloc`]ation the host filled, or `(null, 0)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn temen_nim_open(
    token: u32,
    files_ptr: *const u8,
    files_len: usize,
    argv_ptr: *const u8,
    argv_len: usize,
    cwd_ptr: *const u8,
    cwd_len: usize,
    suspend: i32,
) -> i32 {
    crate::temen_coop_close();
    // SAFETY: the caller's contract.
    let (files, argv, cwd) = unsafe {
        (
            crate::host_slice(files_ptr, files_len),
            crate::host_slice(argv_ptr, argv_len),
            crate::host_slice(cwd_ptr, cwd_len),
        )
    };
    let status = (|| {
        let mut guard = TOOLCHAIN.lock().unwrap_or_else(|e| e.into_inner());
        let tc = guard
            .as_mut()
            .filter(|tc| tc.token == token)
            .ok_or(STATUS_UNSUPPORTED)?;
        let dir = tc.dir.take();
        let driver = tc.driver.clone();
        let commands: Vec<(PreparedTool, Vec<String>)> = tc
            .commands
            .iter()
            .map(|(paths, m)| (m.clone(), paths.clone()))
            .collect();
        drop(guard);
        let cmd_refs: Vec<(PreparedTool, Vec<&str>)> = commands
            .iter()
            .map(|(m, paths)| (m.clone(), paths.iter().map(String::as_str).collect()))
            .collect();
        let files = blob_entries(files);
        // Each argument ends at its NUL; what follows the last one is not an argument.
        let mut argv: Vec<&[u8]> = argv.split(|&b| b == 0).collect();
        argv.pop();
        let cwd = core::str::from_utf8(cwd).map_err(|_| STATUS_DECODE_ERR)?;
        let leaves = crate::Programs::default();
        // A nim build runs on the threads cdylib, over shared memory.
        let emit = crate::leaf_emitter(Arc::clone(&leaves), suspend != 0, true);
        let Some((run, posix)) = nim_open(
            &driver,
            &cmd_refs,
            dir.as_ref(),
            &files,
            &argv,
            cwd,
            Some(emit),
        ) else {
            if let Some(d) = dir {
                let mut g = TOOLCHAIN.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(tc) = g.as_mut().filter(|tc| tc.token == token) {
                    tc.dir = Some(d);
                }
            }
            return Err(STATUS_UNSUPPORTED);
        };
        crate::install_coop_session(crate::CoopTierupRun::nim(
            run,
            NimSession { posix, token },
            leaves,
        ));
        Ok(STATUS_OK)
    })()
    .unwrap_or_else(|s| s);
    // SAFETY: single-threaded main-thread status slot.
    unsafe { LAST_STATUS = status };
    match status {
        STATUS_OK => 0,
        s => -s,
    }
}

/// #2376 — Publish a **nimony build/run** recipe for Executor 2 over the currently installed
/// toolchain (`token` from [`temen_nim_toolchain`]): shares [`nim_build_cfg`] with
/// [`temen_nim_open`] (Invariant #15) so incremental memfs persistence (`#2099`), native
/// `temen-link`, and pre-compiled tools carry over unchanged while the process tree and any
/// Nim threads run across real Web Workers. Returns `1`, or `0` on invalid token/args.
///
/// # Safety
/// Each `(ptr, len)` must be a live [`crate::temen_alloc`]/[`crate::temen_par_alloc`]ation the host
/// filled, or `(null, 0)`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn temen_par_powerbox_nim(
    token: u32,
    files_ptr: *const u8,
    files_len: usize,
    argv_ptr: *const u8,
    argv_len: usize,
    cwd_ptr: *const u8,
    cwd_len: usize,
) -> i32 {
    // SAFETY: the caller's contract.
    let (files, argv, cwd) = unsafe {
        (
            crate::host_slice(files_ptr, files_len),
            crate::host_slice(argv_ptr, argv_len),
            crate::host_slice(cwd_ptr, cwd_len),
        )
    };
    let (dir, driver, commands) = {
        let mut guard = TOOLCHAIN.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tc) = guard.as_mut().filter(|tc| tc.token == token) else {
            return 0;
        };
        (
            tc.dir.take(),
            tc.driver.clone(),
            tc.commands
                .iter()
                .map(|(paths, m)| (m.clone(), paths.clone()))
                .collect::<Vec<_>>(),
        )
    };
    let cmd_refs: Vec<(PreparedTool, Vec<&str>)> = commands
        .iter()
        .map(|(m, paths)| (m.clone(), paths.iter().map(String::as_str).collect()))
        .collect();
    let files = blob_entries(files);
    let mut argv: Vec<&[u8]> = argv.split(|&b| b == 0).collect();
    argv.pop();
    let Ok(cwd) = core::str::from_utf8(cwd) else {
        if let Some(d) = dir {
            let mut g = TOOLCHAIN.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(tc) = g.as_mut().filter(|tc| tc.token == token) {
                tc.dir = Some(d);
            }
        }
        return 0;
    };
    let Some((_, cfg, posix)) = nim_build_cfg(&driver, &cmd_refs, dir.as_ref(), &files, &argv, cwd)
    else {
        if let Some(d) = dir {
            let mut g = TOOLCHAIN.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(tc) = g.as_mut().filter(|tc| tc.token == token) {
                tc.dir = Some(d);
            }
        }
        return 0;
    };
    crate::publish_par_nim_recipe(cfg, posix, driver, token);
    1
}

/// Read `[path)` from the memfs of the most recent nimony build: its length, or `-1` when
/// there is no such file. The bytes are at [`temen_nim_file_ptr`] until the next read.
///
/// # Safety
/// `(path_ptr, path_len)` must be a live [`crate::temen_alloc`]ation the host filled.
#[no_mangle]
pub unsafe extern "C" fn temen_nim_file(path_ptr: *const u8, path_len: usize) -> i64 {
    // SAFETY: the caller's contract.
    let path = unsafe { crate::host_slice(path_ptr, path_len) };
    let guard = TOOLCHAIN.lock().unwrap_or_else(|e| e.into_inner());
    let build = guard.as_ref().and_then(|t| t.dir.as_ref());
    let bytes = core::str::from_utf8(path)
        .ok()
        .zip(build)
        .and_then(|(path, posix)| posix.read_file(path));
    drop(guard);
    let len = bytes.as_ref().map_or(-1, |b| b.len() as i64);
    // SAFETY: main-thread read-back slot.
    unsafe {
        stash(
            &mut *core::ptr::addr_of_mut!(FILE),
            bytes.unwrap_or_default(),
        )
    };
    len
}

/// Remove `[path)` from the directory the toolchain's next build continues in ([`Toolchain::dir`]):
/// `1` when it was there. A host that tells whether a build linked its program by the program's file
/// removes it first, since the build otherwise finds the last build's in its place (#2099).
///
/// # Safety
/// `(path_ptr, path_len)` must be a live [`crate::temen_alloc`]ation the host filled.
#[no_mangle]
pub unsafe extern "C" fn temen_nim_remove(path_ptr: *const u8, path_len: usize) -> i32 {
    // SAFETY: the caller's contract.
    let path = unsafe { crate::host_slice(path_ptr, path_len) };
    let guard = TOOLCHAIN.lock().unwrap_or_else(|e| e.into_inner());
    let dir = guard.as_ref().and_then(|t| t.dir.as_ref());
    core::str::from_utf8(path)
        .ok()
        .zip(dir)
        .is_some_and(|(path, posix)| posix.remove_file(path)) as i32
}

/// Pointer to the bytes the most recent [`temen_nim_file`] read.
#[no_mangle]
pub extern "C" fn temen_nim_file_ptr() -> *const u8 {
    // SAFETY: single-threaded wasm; a plain read of the slot.
    unsafe { (*core::ptr::addr_of!(FILE)).0 }
}

#[cfg(test)]
mod toolchain_tests {
    use super::*;

    fn encoded(value: i64) -> Vec<u8> {
        let text = format!(
            "func () -> (i64) {{\nblock 0 () {{\n  vr = i64.const {value}\n  return vr\n  }}\n}}\n"
        );
        temen_encode::encode_module(&temen_text::parse_module(&text).expect("parse"))
    }

    fn same_engine(a: &Engine, b: &Engine) -> bool {
        match (a, b) {
            (Engine::Bytecode(x), Engine::Bytecode(y)) => Arc::ptr_eq(x, y),
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// #2087 — a build whose toolchain bytes are the last build's keeps its decoded, prepared
    /// commands; other bytes are decoded and prepared afresh, and bytes that do not decode fail.
    #[test]
    fn a_build_with_the_last_builds_toolchain_keeps_it() {
        let (one, two) = (encoded(1), encoded(2));
        let cmds = crate::registry_blob(&[("bin/one\n/bin/one", one.as_slice())]);
        let other = crate::registry_blob(&[("bin/one\n/bin/one", two.as_slice())]);
        let mut slot = None;
        let first = toolchain_in(&mut slot, &one, &cmds).expect("decodes");
        assert_eq!(first.commands[0].0, ["bin/one", "/bin/one"]);
        let kept = Arc::clone(first.commands[0].1.module());
        let token = first.token;
        let again = toolchain_in(&mut slot, &one, &cmds).expect("decodes");
        assert_eq!(again.token, token, "and its token");
        assert!(
            Arc::ptr_eq(again.commands[0].1.module(), &kept),
            "the same bytes keep it"
        );
        assert!(
            Arc::ptr_eq(again.driver.module(), &kept),
            "a driver that is a command runs its module"
        );
        assert!(
            same_engine(
                &again.driver.engine().expect("compiles"),
                &again.commands[0].1.engine().expect("compiles"),
            ),
            "and its program"
        );
        let changed = toolchain_in(&mut slot, &one, &other).expect("decodes");
        assert!(
            !Arc::ptr_eq(changed.commands[0].1.module(), &kept),
            "other bytes decode afresh"
        );
        assert_ne!(changed.token, token, "under a token of their own");
        assert_eq!(
            **changed.driver.module(),
            *kept,
            "a driver that is no command decodes alone"
        );
        assert_eq!(
            toolchain_in(&mut slot, b"not a module", &cmds).err(),
            Some(STATUS_DECODE_ERR)
        );
    }

    /// #2608 — a tool function whose only op outside the emitter's subset is a `call.import` (a
    /// POSIX call) is kept off the emitted tier as built. The toolchain outlines the call into a
    /// one-op wrapper, so the function emits and only the wrapper runs interpreted.
    #[test]
    fn a_tool_function_that_calls_an_import_emits() {
        let text = "import 0 \"__px_getpid\" () -> (i64)\nfunc () -> (i64) {\nblock 0 () {\n  \
                    vr = call.import 0 ()\n  return vr\n  }\n}\n";
        let built = temen_text::parse_module(text).expect("parse");
        assert_eq!(temen_wasm_jit::analyze(&built).in_subset, [false]);
        let tool = temen_encode::encode_module(&built);
        let cmds = crate::registry_blob(&[("bin/tool\n/bin/tool", tool.as_slice())]);
        let mut slot = None;
        let tc = toolchain_in(&mut slot, &tool, &cmds).expect("decodes");
        assert_eq!(
            temen_wasm_jit::analyze(tc.commands[0].1.module()).in_subset,
            [true, false],
            "the function emits; its call's wrapper does not"
        );
    }
}
