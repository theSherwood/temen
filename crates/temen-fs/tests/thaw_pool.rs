//! `#2318` / `#2428` / `#3187` §7 — capability buffer charges on `temen-kernel`'s `BudgetTree.mem`:
//! `bind_within` refuses a store exceeding the payer's remaining `Budget.mem` and leaves nothing
//! charged; once room is freed, binding succeeds, accounts for the store's bytes, and refunds
//! completely on drop. `rebuild` charges restored state to `BudgetTree.mem` and refunds on drop.

use std::sync::Arc;
use temen_fs::MemFsHandle;
use temen_kernel::{BudgetId, BudgetTree, CapPool, HostCharge, Limits};

#[test]
fn a_store_exceeding_budget_room_is_refused_and_holds_nothing() {
    const CHUNK: u64 = 128 << 10;
    let big = vec![7u8; CHUNK as usize];
    let state = MemFsHandle::seeded(&[("big".to_string(), big)], &[]).capture_state();

    let tree = Arc::new(BudgetTree::new(Limits {
        mem: 2 * CHUNK,
        ..Limits::default()
    }));
    let payer = CapPool::new(Arc::clone(&tree), BudgetId::ROOT);

    // Fill the budget so less than `CHUNK` remains.
    let mut held = HostCharge::new(Some(payer.clone()));
    assert!(held.resize(CHUNK + 4096));
    let before = tree.used_mem(BudgetId::ROOT);

    let candidate = MemFsHandle::from_state(&state).expect("decode state");
    assert!(
        !candidate.bind_within(&payer),
        "a full budget refuses the copy"
    );
    drop(candidate);
    assert_eq!(
        tree.used_mem(BudgetId::ROOT),
        before,
        "and nothing of it stays charged"
    );

    // Free room, then bind within ceiling and verify full refund on drop.
    drop(held);
    let before = tree.used_mem(BudgetId::ROOT);
    let fs = MemFsHandle::from_state(&state).expect("decode state");
    assert!(fs.bind_within(&payer), "fits once room is freed");
    assert!(tree.used_mem(BudgetId::ROOT) > before, "charged on bind");
    drop(fs);
    assert_eq!(tree.used_mem(BudgetId::ROOT), before, "refunded on drop");

    // `rebuild` charges restored state unconditionally and refunds cleanly on drop.
    let rebuilt = MemFsHandle::rebuild(&state, &payer).expect("rebuild state");
    assert!(tree.used_mem(BudgetId::ROOT) >= CHUNK);
    drop(rebuilt);
    assert_eq!(tree.used_mem(BudgetId::ROOT), 0);
}
