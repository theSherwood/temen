//! seq/string tests (NIM.md Phase 2, W1 Leng totality). nimony's `seq[T]` is a `{len, data*}`
//! fat-pointer **object** (`string` is analogous), so its *value* layout and element access already
//! ride the object + pointer machinery. Its *operations*, though — `add`, `[]`, `len`,
//! `toOpenArray`, `newSeq` — are stdlib procs that lower to **imports**: they translate and verify
//! here, but running them needs those imports bound to a real seq runtime (the W3 runtime edge). So
//! this slice proves the frontend lowers real seq code to valid IR, and *runs* the parts that don't
//! need the runtime (a hand-written seq over a caller-provided buffer, `break`/`continue`).
//!
//! Getting real seq bytes to lower needed four fixes, all exercised below: import **names** escaped
//! for temen-text (the `[]` operator mangles to `\5B\5D…`), aggregate **args** to imports passed by
//! address, aggregate-**returning** imports (sret imports, e.g. `toOpenArray`), and structured
//! `break`/`continue` (a `for` lowers to `while (true) { … else break }`).

use temen_interp::Value;

fn run(module: &temen_ir::Module, idx: u32, args: &[i64]) -> i64 {
    temen_verify::verify_module(module).unwrap_or_else(|e| panic!("verify: {e:?}"));
    let ivals: Vec<Value> = args.iter().map(|&n| Value::I64(n)).collect();
    let mut fuel = u64::MAX;
    let interp = temen_interp::run(module, idx, &ivals, &mut fuel).expect("interp run");
    let interp_n = match interp.as_slice() {
        [Value::I64(n)] => *n,
        other => panic!("expected i64, got {other:?}"),
    };
    let jit = match temen_jit::compile_and_run(module, idx, args).expect("jit compile") {
        temen_jit::JitOutcome::Returned(v) => v,
        other => panic!("jit: {other:?}"),
    };
    assert_eq!(jit.as_slice(), &[interp_n], "§9 interp/JIT parity");
    interp_n
}

#[test]
fn seq_value_sum_over_buffer() {
    // A hand-written `seq[int]` as `{len, data*}`: sum its elements by loading `data` into a pointer
    // local and indexing it (`pat`). The caller builds the seq object + data in the window, so this
    // runs with no seq runtime. sumSeq(s) = Σ s.data[0..s.len].
    let leng = "\
(stmts
 (type :Seq.0. . (object . (fld :len.0 . (i +64)) (fld :data.0 . (ptr (i +64)))))
 (proc :sumSeq.0 (params (param :s.0 . Seq.0.)) (i +64) .
  (stmts .
   (var :acc.0 . (i +64) 0)
   (var :i.0 . (i +64) 0)
   (var :p.0 . (ptr (i +64)) (dot s.0 data.0 0))
   (while (lt i.0 (dot s.0 len.0 0))
    (stmts .
     (asgn acc.0 (add (i +64) acc.0 (pat p.0 i.0)))
     (asgn i.0 (add (i +64) i.0 1))))
   (ret acc.0))))";
    let m = temen_leng::translate(leng).unwrap_or_else(|e| panic!("translate: {e}"));
    // Build a seq {len:3, data:->[10,20,30]} in the window and call sumSeq with its address.
    // #1094: the NULL guard is unconditional, so the seq + data must clear `[0, POWERBOX_NULL_GUARD)`.
    let seq_addr = 16448usize;
    let data_addr = 16512usize;
    let mut seed = vec![0u8; 20480];
    seed[seq_addr..seq_addr + 8].copy_from_slice(&3i64.to_le_bytes());
    seed[seq_addr + 8..seq_addr + 16].copy_from_slice(&(data_addr as i64).to_le_bytes());
    for (i, v) in [10i64, 20, 30].iter().enumerate() {
        let off = data_addr + i * 8;
        seed[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    // Run on both engines with the seeded window (args: the seq's address).
    temen_verify::verify_module(&m).unwrap();
    let mut fuel = u64::MAX;
    let (ir, _) =
        temen_interp::run_capture(&m, 0, &[Value::I64(seq_addr as i64)], &mut fuel, &seed);
    assert_eq!(ir.expect("interp").as_slice(), &[Value::I64(60)]);
    let (jout, _) =
        temen_jit::compile_and_run_capture(&m, 0, &[seq_addr as i64], &seed).expect("jit");
    match jout {
        temen_jit::JitOutcome::Returned(v) => assert_eq!(v, vec![60], "§9 parity"),
        o => panic!("jit: {o:?}"),
    }
}

#[test]
fn break_and_continue() {
    // sumEvensUntil(n, stop): sum even i in [0,n), but stop (break) when i == stop; skip odds
    // (continue). Exercises structured break/continue in a `while` — nimony's `for`-loop shape.
    let leng = "\
(stmts
 (proc :f.0 (params (param :n.0 . (i +64)) (param :stop.0 . (i +64))) (i +64) .
  (stmts .
   (var :acc.0 . (i +64) 0)
   (var :i.0 . (i +64) -1)
   (while (true)
    (stmts .
     (asgn i.0 (add (i +64) i.0 1))
     (if (elif (eq i.0 n.0) (stmts . (break))))
     (if (elif (eq i.0 stop.0) (stmts . (break))))
     (if (elif (eq (mod (i +64) i.0 2) 1) (stmts . (continue))))
     (asgn acc.0 (add (i +64) acc.0 i.0))))
   (ret acc.0))))";
    let m = temen_leng::translate(leng).unwrap_or_else(|e| panic!("translate: {e}"));
    // n=6: evens 0,2,4 = 6; stop unreached (99).
    assert_eq!(run(&m, 0, &[6, 99]), 6);
    // stop at i==3: evens before 3 → 0,2 = 2.
    assert_eq!(run(&m, 0, &[10, 3]), 2);
}

#[test]
fn break_outside_loop_is_fail_closed() {
    let leng = "(stmts (proc :b.0 . (i +64) . (stmts . (break) (ret 0))))";
    match temen_leng::translate(leng) {
        Err(temen_leng::LengError::Malformed(_)) | Err(temen_leng::LengError::Unsupported(_)) => {}
        other => panic!("expected fail-closed, got {other:?}"),
    }
}

// The real-`hexer` seq read/write/index/len paths (`getAt`/`firstLen`/`sumSeq`/`makeSeq`) are now
// exercised as **Nim source** end-to-end in `nim_e2e.rs` (`nim_heap_seq_program_runs_end_to_end`,
// `nim_for_in_seq_iterator_runs_end_to_end`, `nim_seq_param_sum_runs_end_to_end`), against the real
// compiled `system` module through the toolchain — not committed `.nif` snapshots.

#[test]
fn const_seq_with_cast_addr_materializes_3147() {
    // #3147: nimony lowers `const numbers = @[1, 2, 3]` to a backing `const` array plus a `const`
    // seq whose `data` field is `(cast (ptr (i +64)) (addr anonArr.1.))`. Previously
    // `const_aggregate_bytes` did not peel `(cast ...)` before checking `(addr ...)`, so the whole
    // `const` seq fell back to an all-zero placeholder and read as empty.
    let leng = "\
(stmts
 (type :Arr3.0. . (array (i +64) 3))
 (type :SeqInt.0. . (object . (fld :len.0 . (i +64)) (fld :data.0 . (ptr (i +64)))))
 (const :anonArr.1. . Arr3.0. (aconstr Arr3.0. (suf 10 \"i64\") (suf 20 \"i64\") (suf 30 \"i64\")))
 (const :numbers.0. . SeqInt.0.
  (oconstr SeqInt.0.
   (kv len.0 (suf 3 \"i64\"))
   (kv data.0 (cast (ptr (i +64)) (addr anonArr.1.)))))
 (const :empty.0. . SeqInt.0.
  (oconstr SeqInt.0.
   (kv len.0 (suf 0 \"i64\"))
   (kv data.0 (nil))))
 (proc :sumNumbers.0. . (i +64) .
  (stmts .
   (var :acc.0 . (i +64) 0)
   (var :i.0 . (i +64) 0)
   (var :p.0 . (ptr (i +64)) (dot numbers.0. data.0 0))
   (while (lt i.0 (dot numbers.0. len.0 0))
    (stmts .
     (asgn acc.0 (add (i +64) acc.0 (pat p.0 i.0)))
     (asgn i.0 (add (i +64) i.0 1))))
   (ret (add (i +64) acc.0 (dot empty.0. len.0 0))))))";
    let m = temen_leng::translate(leng).unwrap_or_else(|e| panic!("translate: {e}"));
    assert_eq!(
        run(&m, 0, &[]),
        60,
        "const seq len=3 and elements 10+20+30=60"
    );
}

#[test]
fn const_seq_of_strings_linked_materializes_3147() {
    // #3147 linked-object counterpart: a `const` seq of aggregate elements (SSO string-like structs
    // pointing to a long-string backing blob) linked across a whole unit. Exercises nested `oconstr`
    // inside `aconstr` plus `(cast (ptr ...) (addr anonArr))` relocation under `link_whole_units`.
    let unit = temen_leng::WholeModule {
        stem: "m3147",
        src: "\
(stmts
 (type :Str.0. . (object . (fld :len.0 . (i +64)) (fld :p.0 . (ptr (i +8)))))
 (type :StrArr2.0. . (array Str.0. 2))
 (type :StrSeq.0. . (object . (fld :len.0 . (i +64)) (fld :data.0 . (ptr Str.0.))))
 (const :anonArr.1. . StrArr2.0.
  (aconstr StrArr2.0.
   (oconstr Str.0. (kv len.0 13) (kv p.0 \"delete-buffer\"))
   (oconstr Str.0. (kv len.0 5) (kv p.0 \"debug\"))))
 (const :names.0. . StrSeq.0.
  (oconstr StrSeq.0.
   (kv len.0 2)
   (kv data.0 (cast (ptr Str.0.) (addr anonArr.1.)))))
 (proc :totalLen.0. . (i +64) .
  (stmts .
   (var :acc.0 . (i +64) 0)
   (var :i.0 . (i +64) 0)
   (var :p.0 . (ptr Str.0.) (dot names.0. data.0 0))
   (while (lt i.0 (dot names.0. len.0 0))
    (stmts .
     (asgn acc.0 (add (i +64) acc.0 (dot (pat p.0 i.0) len.0 0)))
     (asgn i.0 (add (i +64) i.0 1))))
   (ret acc.0))))",
    };
    let m = temen_leng::link_whole_units(&[unit]).unwrap_or_else(|e| panic!("link: {e}"));
    let idx = m
        .exports
        .iter()
        .find(|e| e.name == "totalLen.0.m3147")
        .expect("export")
        .func;
    assert_eq!(run(&m, idx, &[]), 18, "13 + 5 = 18");
}
