//! Shared test helpers.

/// IR stores that write `rec`'s encoded bytes at window offset `at`, one `i64` word each (a record is
/// a whole number of words).
#[allow(dead_code)]
pub fn rec_stores(at: u64, rec: &temen_ir::SpawnRec) -> String {
    rec.encode()
        .chunks(8)
        .enumerate()
        .map(|(i, w)| {
            let v = i64::from_le_bytes(w.try_into().expect("a whole word"));
            let a = at + 8 * i as u64;
            format!(
                "  vra{i} = i64.const {a}\n  vrw{i} = i64.const {v}\n  i64.store vra{i} vrw{i}\n"
            )
        })
        .collect()
}

/// Linear-memory offset where `wasmi` test harnesses place the host-only SoftMMU `u32` PTE table:
/// above `ENV_PTR + ENV_CELL_BYTES` (< 4 KiB) and below `WIN_BASE` (>= 64 KiB).
#[allow(dead_code)]
pub const TEST_PT_BASE: u32 = 0x4000;

/// Seed an identity SoftMMU `u32` PTE table mapping `[0, mapped)` to `[win_base, win_base + mapped)`
/// with the unconditional NULL guard when `mapped >= module_null_guard()`, and set the module's
/// `"pagestate"` global to its base.
#[allow(dead_code)]
pub fn seed_identity_pte<T>(
    store: &mut wasmi::Store<T>,
    memory: &wasmi::Memory,
    instance: &wasmi::Instance,
    win_base: u32,
    mapped: u64,
) {
    let guard = temen_ir::module_null_guard();
    let null_guard = if mapped >= guard { guard } else { 0 };
    seed_identity_pte_with(
        store,
        memory,
        instance,
        win_base,
        mapped,
        temen_wasm_jit::default_softmmu_page_log2(),
        null_guard,
        &[],
    );
}

/// Like [`seed_identity_pte`] with explicit `page_log2`, `null_guard`, and `ro_ranges`.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn seed_identity_pte_with<T>(
    store: &mut wasmi::Store<T>,
    memory: &wasmi::Memory,
    instance: &wasmi::Instance,
    win_base: u32,
    mapped: u64,
    page_log2: u8,
    null_guard: u64,
    ro_ranges: &[(u64, u64)],
) {
    let pt = temen_wasm_jit::build_identity_pte_table(
        win_base, mapped, page_log2, null_guard, ro_ranges,
    );
    let pt_base = if (TEST_PT_BASE as usize) + pt.len() <= (win_base as usize) {
        TEST_PT_BASE
    } else {
        let cur = memory.data_size(&*store);
        let need_pages = pt.len().div_ceil(1 << 16) as u64;
        memory.grow(&mut *store, need_pages).expect("grow for PTE");
        cur as u32
    };
    if !pt.is_empty() {
        memory
            .write(&mut *store, pt_base as usize, &pt)
            .expect("write PTE table");
    }
    if let Some(g) = instance.get_global(&*store, "pagestate") {
        g.set(&mut *store, wasmi::Val::I32(pt_base as i32))
            .expect("set pagestate global");
    }
}
