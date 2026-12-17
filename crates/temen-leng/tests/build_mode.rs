//! #2186 — `temen-link` links a **release** build unless asked for a **debug** build with `-g`, as
//! `cc` does. A nim program's only debug info is the prebuilt guest libc's (nim code carries none),
//! and a module with any turns on the Cranelift JIT's trap capture in every function.
//!
//! Toolchain-free: a minimal Leng program and a committed `system` unit, linked against the committed
//! guest libc through `link_command`, the one function the in-guest `temen-link` and the browser's
//! native one both are.

use std::collections::HashMap;

/// `main` only: it needs nothing of `system` or the libc, which the link brings in all the same.
const PROG: &str = "\
(stmts
 (proc :main.0.
  (params
   (param :argc.0 . (i 32))
   (param :argv.0 . (ptr (ptr (c 8))))
   (param :envp.0 . (ptr (ptr (c 8)))))
  (i 32)
  (pragmas (exportc \"main\"))
  (stmts . (ret 0))))";

/// `temen-link <args>` over the program's two units and the libc at its default path; the module it
/// writes.
fn temen_link(args: &[&str], system: &[u8], libc: &[u8]) -> temen_ir::Module {
    let files: HashMap<&str, &[u8]> = [
        ("prog.c.nif", PROG.as_bytes()),
        ("sysvq0asl.c.nif", system),
        ("/lib/temen/libc.temeno", libc),
    ]
    .into();
    let (names, sigs) = temen_posix::cap_vtable();
    let mut out = None;
    let status = temen_leng::link_command(
        args,
        (&names, &sigs),
        &mut |path| files.get(path).map(|b| b.to_vec()),
        &mut |_, bytes| {
            out = Some(bytes.to_vec());
            true
        },
    );
    assert_eq!(status, 0, "temen-link {args:?}");
    temen_encode::decode_module(&out.expect("written")).expect("decodes")
}

#[test]
fn temen_link_links_a_release_build_unless_asked_for_debug() {
    let Ok(libc) = std::fs::read("../../browser/web/assets/pg_libc.temeno") else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    let system = std::fs::read("tests/fixtures/real_system_arc.leng.nif").expect("the system unit");
    let units = ["prog.c.nif", "sysvq0asl.c.nif"];
    let release = temen_link(&[&["-o:prog.temen"], &units[..]].concat(), &system, &libc);
    let debug = temen_link(
        &[&["-g", "-o:prog.temen"], &units[..]].concat(),
        &system,
        &libc,
    );
    assert!(
        release.debug_info.is_none(),
        "a release build carries no debug info"
    );
    assert!(debug.debug_info.is_some(), "a debug build keeps the libc's");
    // The mode is the debug info alone: the code is the same either way.
    assert_eq!(
        release.funcs, debug.funcs,
        "the code differs between the modes"
    );
    temen_verify::verify_module(&release).expect("the release build verifies");
}

/// `--opt:speed` asks for a **speed link** (#2816): callees past the default link's limit are
/// inlined, so the program makes fewer calls. A level `temen-link` does not know is a bad argument.
#[test]
fn temen_link_links_for_speed_when_asked() {
    let Ok(libc) = std::fs::read("../../browser/web/assets/pg_libc.temeno") else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    let system = std::fs::read("tests/fixtures/real_system_arc.leng.nif").expect("the system unit");
    let units = ["prog.c.nif", "sysvq0asl.c.nif"];
    let default = temen_link(&[&["-o:prog.temen"], &units[..]].concat(), &system, &libc);
    let speed = temen_link(
        &[&["--opt:speed", "-o:prog.temen"], &units[..]].concat(),
        &system,
        &libc,
    );
    temen_verify::verify_module(&speed).expect("the speed link verifies");
    let calls = |m: &temen_ir::Module| {
        m.funcs
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, temen_ir::Inst::Call { .. }))
            .count()
    };
    assert!(
        calls(&speed) < calls(&default),
        "a speed link makes fewer calls: {} against {}",
        calls(&speed),
        calls(&default)
    );
    let (names, sigs) = temen_posix::cap_vtable();
    let status = temen_leng::link_command(
        &["--opt:fast", "-o:x.temen", "prog.c.nif"],
        (&names, &sigs),
        &mut |_| None,
        &mut |_, _| true,
    );
    assert_eq!(status, 1, "an unknown level is a bad argument");
}

/// `--edge:caps` links the **capability edge**: the program asks the host for its streams and its
/// exit, and the core's memory ops its heap grows with, instead of the personality's ops. The POSIX
/// edge is the default, and an edge `temen-link` does not know is a bad argument.
#[test]
fn temen_link_links_the_edge_it_is_asked_for() {
    let Ok(libc) = std::fs::read("../../browser/web/assets/pg_libc.temeno") else {
        eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
        return;
    };
    let system = std::fs::read("tests/fixtures/real_system_arc.leng.nif").expect("the system unit");
    let units = ["prog.c.nif", "sysvq0asl.c.nif"];
    let link = |edge: &[&str]| {
        temen_link(
            &[edge, &["-o:prog.temen"], &units[..]].concat(),
            &system,
            &libc,
        )
    };
    // What the program asks its host for. The `system` fixture is one module of a program, so it also
    // leaves its siblings' nim symbols (`arcInc.0.` …) unbound on either edge; those are not
    // capabilities.
    let imports = |m: &temen_ir::Module| {
        let mut names: Vec<String> = m
            .imports
            .iter()
            .map(|i| i.name.clone())
            .filter(|n| !n.contains('.'))
            .collect();
        names.sort_unstable();
        names
    };
    let caps = link(&["--edge:caps"]);
    assert_eq!(
        imports(&caps),
        [
            "exit",
            "stderr",
            "stream_read",
            "stream_write",
            "vm_map_any",
            "vm_page_size"
        ]
    );
    temen_verify::verify_module(&caps).expect("the capability edge's build verifies");
    let posix = link(&[]);
    assert!(
        imports(&posix)
            .iter()
            .all(|n| n.starts_with("__px_") || n.starts_with("vm_")),
        "the POSIX edge imports the personality's ops: {:?}",
        imports(&posix)
    );
    assert!(
        link(&["--edge:posix"]) == posix,
        "the POSIX edge is the default"
    );
    let (names, sigs) = temen_posix::cap_vtable();
    let status = temen_leng::link_command(
        &["--edge:wasi", "-o:x.temen", "prog.c.nif"],
        (&names, &sigs),
        &mut |_| None,
        &mut |_, _| true,
    );
    assert_eq!(status, 1, "an unknown edge is a bad argument");
}
