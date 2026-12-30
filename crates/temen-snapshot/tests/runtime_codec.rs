//! Native integration tests for the canonical v56 `temen_snapshot::runtime` codec (zero
//! `temen-interp` dependency).

use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, BudgetNodeSnap, ContextFramesKind,
    ContextFramesSnap, DetachedChildSnap, DurableHandleKind, DurableHandleSnap, FiberSnap,
    FrameSnap, FrameVal, JitTableSnap, JitUnitSnap, PageSnap, PageSnapState, PipeSnap, RegionSnap,
    RuntimeArtifact, RuntimeSnapshotError, ServeHandlerSnap, SetJmpSnap, ThreadSnap, TwinSnap,
    MAX_DETACHED_DEPTH,
};
use temen_snapshot::{FORMAT_VERSION, PAGE};

fn minimal_artifact() -> RuntimeArtifact {
    RuntimeArtifact {
        module_digest: [0x11; 32],
        reserved_log2: 18,
        mapped_bytes: 1 << 16,
        root_tls: 0,
        attestation: 0,
        pages: vec![],
        threads: vec![],
        fibers: vec![],
        serve_handlers: vec![],
        budgets: vec![BudgetNodeSnap {
            id: 0,
            parent: None,
            mem_cap: 1 << 24,
            mem_used: 1 << 16,
            channel_cap: 1 << 20,
            channel_used: 0,
            spawn_cap: 16,
            spawn_used: 1,
            fuel_cap: 1_000_000,
            fuel_used: 42,
            lane_cap: 4,
        }],
        regions: vec![],
        pipes: vec![],
        detached_children: vec![],
        twins: vec![],
        handles: vec![],
        jit_table_log2: 0,
        jit_tables: vec![],
        host_caps: vec![],
        context_frames: vec![],
        delta_base: None,
        passive_domains: vec![],
        svc_notify: None,
        pending_svc_reqs: vec![],
        pending_calls: vec![],
        pending_passive: vec![],
        va_reservations: vec![],
        fiber_notify: None,
        demand_pager: None,
    }
}

fn minimal_child_artifact() -> RuntimeArtifact {
    let mut a = minimal_artifact();
    a.budgets.clear();
    a
}

#[test]
fn full_runtime_artifact_roundtrips_canonically() {
    let mut art = minimal_artifact();
    art.root_tls = 0x2000;
    art.pages = vec![
        PageSnap {
            page_idx: 0,
            state: PageSnapState::Unmapped,
        },
        PageSnap {
            page_idx: 4,
            state: PageSnapState::ReadWrite(Some(vec![0xAB; PAGE])),
        },
        PageSnap {
            page_idx: 5,
            state: PageSnapState::ReadWrite(None),
        },
        PageSnap {
            page_idx: 6,
            state: PageSnapState::ReadOnly(Some(vec![0xCD; PAGE])),
        },
        PageSnap {
            page_idx: 7,
            state: PageSnapState::ReadOnly(None),
        },
        PageSnap {
            page_idx: 8,
            state: PageSnapState::Backed {
                region_idx: 0,
                offset: 0,
                writable: true,
            },
        },
    ];
    art.threads.push(ThreadSnap {
        ctx_id: 2,
        entry_func: 1,
        arg: 77,
        arg1: 11,
        tls: 0x3000,
        completed: None,
    });
    art.threads.push(ThreadSnap {
        ctx_id: 3,
        entry_func: 0,
        arg: 0,
        arg1: 0,
        tls: 0,
        completed: Some(temen_snapshot::runtime::CompletedExitSnap::Returned(105)),
    });
    art.fibers.push(FiberSnap {
        slot: 3,
        gen: 5,
        entry_func: 2,
        arg0: -9,
        tls: 0,
        consumed: true,
    });
    art.serve_handlers.push(ServeHandlerSnap {
        ticket: 99,
        func_idx: 3,
        tls: 0x4000,
        export_idx: 0,
        op: 0,
        caller_domain_idx: None,
        replied: true,
    });
    art.budgets.push(BudgetNodeSnap {
        id: 1,
        parent: Some(0),
        mem_cap: 1 << 20,
        mem_used: 1 << 16,
        channel_cap: 1 << 16,
        channel_used: 4096,
        spawn_cap: 4,
        spawn_used: 1,
        fuel_cap: 500_000,
        fuel_used: 10,
        lane_cap: 2,
    });
    art.regions.push(RegionSnap {
        id: 10,
        bytes: vec![0x55; PAGE],
        sealed_write: false,
    });
    art.regions.push(RegionSnap {
        id: 11,
        bytes: vec![0x77; PAGE],
        sealed_write: true,
    });
    art.pipes.push(PipeSnap {
        id: 20,
        cap: 65536,
        buffered: b"in-flight".to_vec(),
        read_closed: false,
        write_closed: true,
    });
    art.detached_children.push(DetachedChildSnap {
        child_handle: 12,
        budget_id: 1,
        entry_func: 0,
        completed: None,
        artifact: Some(Box::new(minimal_child_artifact())),
        module_ir: Some(b"child-ir".to_vec()),
    });
    art.detached_children.push(DetachedChildSnap {
        child_handle: 13,
        budget_id: 0,
        entry_func: 0,
        completed: Some(temen_snapshot::runtime::CompletedExitSnap::Returned(42)),
        artifact: None,
        module_ir: None,
    });
    art.twins.push(TwinSnap {
        pid: 7,
        entry_func: 0,
        artifact: Box::new(minimal_child_artifact()),
        module_ir: None,
    });
    art.handles = vec![
        DurableHandleSnap {
            handle: 0,
            name: Some("as".into()),
            kind: DurableHandleKind::AddressSpace {
                base: 0,
                size: 1 << 18,
            },
        },
        DurableHandleSnap {
            handle: 1,
            name: Some("reg".into()),
            kind: DurableHandleKind::SharedRegion {
                region_idx: 0,
                writable: true,
            },
        },
        DurableHandleSnap {
            handle: 10,
            name: Some("reg_ro".into()),
            kind: DurableHandleKind::SharedRegion {
                region_idx: 1,
                writable: false,
            },
        },
        DurableHandleSnap {
            handle: 2,
            name: None,
            kind: DurableHandleKind::RegionPost {
                region_idx: 0,
                off: 64,
                badge: 0xDEAD_BEEF,
            },
        },
        DurableHandleSnap {
            handle: 3,
            name: Some("freeze".into()),
            kind: DurableHandleKind::FreezeAuthority,
        },
        DurableHandleSnap {
            handle: 4,
            name: Some("budget".into()),
            kind: DurableHandleKind::Budget { budget_id: 1 },
        },
        DurableHandleSnap {
            handle: 5,
            name: None,
            kind: DurableHandleKind::PipeEnd {
                pipe_idx: 0,
                is_write: false,
            },
        },
        DurableHandleSnap {
            handle: 6,
            name: Some("jit".into()),
            kind: DurableHandleKind::Jit { table_idx: 0 },
        },
        DurableHandleSnap {
            handle: 7,
            name: None,
            kind: DurableHandleKind::JitCode {
                table_idx: 0,
                unit_idx: 0,
            },
        },
    ];
    art.jit_table_log2 = 5;
    art.jit_tables.push(JitTableSnap {
        mem_log2: Some(16),
        units_left: 100,
        bytes_left: 1 << 20,
        durable_mode: 2,
        units: vec![JitUnitSnap {
            unit_ir: b"canonical-ir".to_vec(),
            ref_slots: Some(vec![3, 4]),
        }],
        installed: vec![(1, 0), (5, 0)],
        live_ref_slots: vec![(3, 0), (4, 0)],
    });
    art.host_caps = vec![("posix".into(), vec![1, 2, 3]), ("fs".into(), vec![])];
    let frame = FrameSnap {
        unit_id: 0,
        func: 0,
        block: 0,
        inst: 0,
        invoke_flags: 0,
        values: vec![],
    };
    art.context_frames = vec![
        ContextFramesSnap {
            kind: ContextFramesKind::Root,
            frames: vec![frame.clone()],
            setjmps: vec![],
            next_setjmp_token: 0,
            upcall_depths: vec![],
            pending_resume: false,
            entry_pending_safepoint: false,
            is_fiber: false,
        },
        ContextFramesSnap {
            kind: ContextFramesKind::Thread(2),
            frames: vec![frame.clone()],
            setjmps: vec![],
            next_setjmp_token: 0,
            upcall_depths: vec![],
            pending_resume: false,
            entry_pending_safepoint: false,
            is_fiber: false,
        },
        ContextFramesSnap {
            kind: ContextFramesKind::Fiber(3),
            frames: vec![frame.clone()],
            setjmps: vec![],
            next_setjmp_token: 0,
            upcall_depths: vec![],
            pending_resume: true,
            entry_pending_safepoint: false,
            is_fiber: true,
        },
        ContextFramesSnap {
            kind: ContextFramesKind::ServeHandler(99),
            frames: vec![frame],
            setjmps: vec![],
            next_setjmp_token: 0,
            upcall_depths: vec![],
            pending_resume: false,
            entry_pending_safepoint: false,
            is_fiber: false,
        },
    ];

    let bytes = encode_runtime_artifact(&art);
    let decoded = decode_runtime_artifact(&bytes).expect("decode canonical runtime artifact");
    assert_eq!(decoded, art);
    assert_eq!(
        encode_runtime_artifact(&decoded),
        bytes,
        "re-encoding must be byte-identical"
    );
}

#[test]
fn decode_rejects_bad_magic_version_and_mid_section_truncations() {
    // A header-only artifact (empty budgets/pages) has no optional trailing TLV boundaries,
    // so every proper prefix must fail closed.
    let bytes = encode_runtime_artifact(&minimal_child_artifact());

    let mut bad_magic = bytes.clone();
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        decode_runtime_artifact(&bad_magic),
        Err(RuntimeSnapshotError::BadMagic)
    );

    let mut bad_ver = bytes.clone();
    let wrong = FORMAT_VERSION + 1;
    bad_ver[10..12].copy_from_slice(&wrong.to_le_bytes());
    assert_eq!(
        decode_runtime_artifact(&bad_ver),
        Err(RuntimeSnapshotError::UnsupportedVersion(wrong))
    );

    // Every prefix either fails closed with Truncated/BadMagic/Malformed, or lands on an exact
    // TLV section boundary (between TAG_HEADER and the optional trailing empty TAG_PAGES).
    let mut section_boundaries = 0usize;
    for cut in 0..bytes.len() {
        match decode_runtime_artifact(&bytes[..cut]) {
            Err(_) => {}
            Ok(decoded) => {
                assert_eq!(decoded, minimal_child_artifact());
                section_boundaries += 1;
            }
        }
    }
    assert_eq!(
        section_boundaries, 1,
        "only the single boundary after TAG_HEADER may decode cleanly"
    );
}

#[test]
fn decode_rejects_invalid_jit_handles_slots_and_table_log2() {
    // Jit handle pointing to absent JitTable.
    let mut bad_jit = minimal_artifact();
    bad_jit.handles.push(DurableHandleSnap {
        handle: 1,
        name: None,
        kind: DurableHandleKind::Jit { table_idx: 0 },
    });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_jit)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // JitCode handle pointing to absent unit in a live JitTable.
    let mut bad_unit = minimal_artifact();
    bad_unit.jit_tables.push(JitTableSnap {
        mem_log2: Some(16),
        units_left: 10,
        bytes_left: 4096,
        durable_mode: 1,
        units: vec![],
        installed: vec![],
        live_ref_slots: vec![],
    });
    bad_unit.handles.push(DurableHandleSnap {
        handle: 2,
        name: None,
        kind: DurableHandleKind::JitCode {
            table_idx: 0,
            unit_idx: 0,
        },
    });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_unit)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Non-ascending installed JIT slots must fail closed.
    let mut bad_order = minimal_artifact();
    bad_order.jit_tables.push(JitTableSnap {
        mem_log2: Some(16),
        units_left: 10,
        bytes_left: 4096,
        durable_mode: 1,
        units: vec![JitUnitSnap {
            unit_ir: b"u".to_vec(),
            ref_slots: None,
        }],
        installed: vec![(5, 0), (5, 0)],
        live_ref_slots: vec![],
    });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_order)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // jit_table_log2 > MAX_TABLE_LOG2 must fail closed.
    let mut bad_log2 = minimal_artifact();
    bad_log2.jit_table_log2 = temen_ir::MAX_TABLE_LOG2 + 1;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_log2)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
}

#[test]
fn decode_enforces_max_detached_nesting_depth() {
    let mut nested = minimal_child_artifact();
    for i in 0..=MAX_DETACHED_DEPTH {
        let mut parent = minimal_child_artifact();
        parent.detached_children.push(DetachedChildSnap {
            child_handle: i as i32,
            budget_id: 0,
            entry_func: 0,
            completed: None,
            artifact: Some(Box::new(nested)),
            module_ir: None,
        });
        nested = parent;
    }
    let bytes = encode_runtime_artifact(&nested);
    assert_eq!(
        decode_runtime_artifact(&bytes),
        Err(RuntimeSnapshotError::DepthExceeded)
    );
}

#[test]
fn decode_rejects_writable_page_or_post_on_sealed_region() {
    let mut bad_page = minimal_artifact();
    bad_page.regions.push(RegionSnap {
        id: 1,
        bytes: vec![0xAA; PAGE],
        sealed_write: true,
    });
    bad_page.pages.push(PageSnap {
        page_idx: 4,
        state: PageSnapState::Backed {
            region_idx: 0,
            offset: 0,
            writable: true,
        },
    });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_page)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Read-only backed page on a sealed region is valid.
    bad_page.pages[0].state = PageSnapState::Backed {
        region_idx: 0,
        offset: 0,
        writable: false,
    };
    assert!(decode_runtime_artifact(&encode_runtime_artifact(&bad_page)).is_ok());

    // RegionPost targeting a sealed region must fail closed.
    let mut bad_post = minimal_artifact();
    bad_post.regions.push(RegionSnap {
        id: 1,
        bytes: vec![0xAA; PAGE],
        sealed_write: true,
    });
    bad_post.handles.push(DurableHandleSnap {
        handle: 1,
        name: None,
        kind: DurableHandleKind::RegionPost {
            region_idx: 0,
            off: 0,
            badge: 1,
        },
    });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_post)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
}

#[test]
fn context_frames_roundtrip_and_fail_closed() {
    let mut art = minimal_artifact();
    art.threads.push(ThreadSnap {
        ctx_id: 1,
        entry_func: 2,
        arg: 10,
        arg1: 20,
        tls: 99,
        completed: None,
    });
    art.fibers.push(FiberSnap {
        slot: 0,
        gen: 1,
        entry_func: 3,
        arg0: 42,
        tls: 0,
        consumed: true,
    });
    art.context_frames = vec![
        ContextFramesSnap {
            kind: ContextFramesKind::Root,
            frames: vec![
                FrameSnap {
                    unit_id: 0,
                    func: 0,
                    block: 1,
                    inst: 3,
                    invoke_flags: 0,
                    values: vec![
                        (0, FrameVal::I32(-7)),
                        (1, FrameVal::I64(0x1234_5678_9ABC_DEF0)),
                        (2, FrameVal::F32(1.5f32.to_bits())),
                        (3, FrameVal::F64((-2.25f64).to_bits())),
                        (4, FrameVal::V128([0x5A; 16])),
                    ],
                },
                FrameSnap {
                    unit_id: 1,
                    func: 0,
                    block: 0,
                    inst: 2,
                    invoke_flags: 1,
                    values: vec![(0, FrameVal::I64(55))],
                },
            ],
            setjmps: vec![SetJmpSnap {
                token: 0x5E71_0001,
                frame_depth: 1,
                block: 0,
                inst: 1,
                saved_values: vec![(0, FrameVal::I32(11))],
            }],
            next_setjmp_token: 0x5E71_0002,
            upcall_depths: vec![2],
            pending_resume: false,
            entry_pending_safepoint: false,
            is_fiber: false,
        },
        ContextFramesSnap {
            kind: ContextFramesKind::Thread(1),
            frames: vec![FrameSnap {
                unit_id: 0,
                func: 2,
                block: 0,
                inst: 0,
                invoke_flags: 0,
                values: vec![],
            }],
            setjmps: vec![],
            next_setjmp_token: 0x5E71_0001,
            upcall_depths: vec![],
            pending_resume: false,
            entry_pending_safepoint: true,
            is_fiber: false,
        },
        ContextFramesSnap {
            kind: ContextFramesKind::Fiber(0),
            frames: vec![FrameSnap {
                unit_id: 0,
                func: 3,
                block: 0,
                inst: 4,
                invoke_flags: 0,
                values: vec![(1, FrameVal::I64(42))],
            }],
            setjmps: vec![],
            next_setjmp_token: 0x5E71_0001,
            upcall_depths: vec![],
            pending_resume: true,
            entry_pending_safepoint: false,
            is_fiber: true,
        },
    ];
    let bytes = encode_runtime_artifact(&art);
    let dec = decode_runtime_artifact(&bytes).expect("decode v60 frames artifact");
    assert_eq!(dec, art);
    assert!(dec.has_frames());
    assert_eq!(encode_runtime_artifact(&dec), bytes);

    // Dangling thread frame must fail closed.
    let mut bad_thread = art.clone();
    bad_thread.context_frames.push(ContextFramesSnap {
        kind: ContextFramesKind::Thread(999),
        frames: vec![FrameSnap {
            unit_id: 0,
            func: 0,
            block: 0,
            inst: 0,
            invoke_flags: 0,
            values: vec![],
        }],
        setjmps: vec![],
        next_setjmp_token: 1,
        upcall_depths: vec![],
        pending_resume: false,
        entry_pending_safepoint: false,
        is_fiber: false,
    });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_thread)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Missing frame for a live durable_slot == 0 thread must fail closed.
    let mut missing_frame = art.clone();
    missing_frame
        .context_frames
        .retain(|c| c.kind != ContextFramesKind::Thread(1));
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&missing_frame)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Invalid invoke_flags (> 1) must fail closed.
    let mut bad_flags = art.clone();
    bad_flags.context_frames[0].frames[0].invoke_flags = 2;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_flags)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Out-of-range setjmp frame_depth must fail closed.
    let mut bad_sj = art;
    bad_sj.context_frames[0].setjmps[0].frame_depth = 9;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_sj)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
}

#[test]
fn durable_offers_v65_roundtrip_and_fail_closed() {
    use temen_ir::{FuncType, ValType};
    use temen_snapshot::runtime::{PassiveDomainSnap, OFFER_POLICY_SINGLE};

    let mut child = minimal_child_artifact();
    child.handles.push(DurableHandleSnap {
        handle: 100,
        name: Some("parent_svc".into()),
        kind: DurableHandleKind::LiveOffer {
            target_domain_idx: 0,
            export_idx: 2,
            inline_self: false,
        },
    });
    child.handles.push(DurableHandleSnap {
        handle: 101,
        name: Some("self_exp".into()),
        kind: DurableHandleKind::LiveOffer {
            target_domain_idx: 1,
            export_idx: 0,
            inline_self: true,
        },
    });

    let mut art = minimal_artifact();
    art.detached_children.push(DetachedChildSnap {
        child_handle: 12,
        budget_id: 0,
        entry_func: 0,
        completed: None,
        artifact: Some(Box::new(child)),
        module_ir: None,
    });
    // Cut domains: 0 = root, 1 = detached child, 2 = passive_domains[0].
    art.passive_domains.push(PassiveDomainSnap {
        policy: OFFER_POLICY_SINGLE,
        artifact: Box::new(minimal_child_artifact()),
        module_ir: Some(b"passive-ir".to_vec()),
    });
    art.handles = vec![
        DurableHandleSnap {
            handle: 10,
            name: Some("ext_kv".into()),
            kind: DurableHandleKind::ExternalOffer {
                ops: vec![
                    (
                        "get".into(),
                        FuncType {
                            params: vec![ValType::I64, ValType::I32],
                            results: vec![ValType::I64],
                        },
                    ),
                    (
                        "put_vec".into(),
                        FuncType {
                            params: vec![ValType::I64, ValType::F32, ValType::F64, ValType::V128],
                            results: vec![ValType::I32, ValType::Cap],
                        },
                    ),
                ],
            },
        },
        DurableHandleSnap {
            handle: 11,
            name: Some("child_svc".into()),
            kind: DurableHandleKind::LiveOffer {
                target_domain_idx: 1,
                export_idx: 0,
                inline_self: false,
            },
        },
        DurableHandleSnap {
            handle: 12,
            name: None,
            kind: DurableHandleKind::LiveOffer {
                target_domain_idx: 0,
                export_idx: 0,
                inline_self: true,
            },
        },
        DurableHandleSnap {
            handle: 13,
            name: Some("passive_svc".into()),
            kind: DurableHandleKind::LiveOffer {
                target_domain_idx: 2,
                export_idx: 1,
                inline_self: false,
            },
        },
    ];

    let bytes = encode_runtime_artifact(&art);
    let dec = decode_runtime_artifact(&bytes).expect("decode v65 durable offers");
    assert_eq!(dec, art);
    assert_eq!(encode_runtime_artifact(&dec), bytes);

    // 1. Unnamed ExternalOffer must fail closed.
    let mut unnamed = art.clone();
    unnamed.handles[0].name = None;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&unnamed)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
    let mut empty_name = art.clone();
    empty_name.handles[0].name = Some(String::new());
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&empty_name)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 2. LiveOffer target_domain_idx OOB must fail closed (cut has 3 domains: 0, 1, 2).
    let mut oob_dom = art.clone();
    oob_dom.handles[1].kind = DurableHandleKind::LiveOffer {
        target_domain_idx: 3,
        export_idx: 0,
        inline_self: false,
    };
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&oob_dom)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 3. Cross-domain inline_self LiveOffer must fail closed (both active and passive targets).
    let mut bad_inline = art.clone();
    bad_inline.handles[2].kind = DurableHandleKind::LiveOffer {
        target_domain_idx: 1,
        export_idx: 0,
        inline_self: true,
    };
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_inline)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
    let mut bad_inline_passive = art.clone();
    bad_inline_passive.handles[3].kind = DurableHandleKind::LiveOffer {
        target_domain_idx: 2,
        export_idx: 1,
        inline_self: true,
    };
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_inline_passive)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 4. Nested passive->passive LiveOffer inside a passive domain must fail closed.
    let mut nested_passive = art.clone();
    nested_passive.passive_domains[0]
        .artifact
        .handles
        .push(DurableHandleSnap {
            handle: 1,
            name: Some("nested".into()),
            kind: DurableHandleKind::LiveOffer {
                target_domain_idx: 2,
                export_idx: 0,
                inline_self: false,
            },
        });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&nested_passive)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 5. Invalid policy byte (> OFFER_POLICY_THREADED) must fail closed.
    let mut bad_pol_byte = art.clone();
    bad_pol_byte.passive_domains[0].policy = 9;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_pol_byte)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 6. Non-idle PassiveDomainSnap (with live thread) must fail closed.
    let mut non_idle = art;
    non_idle.passive_domains[0]
        .artifact
        .threads
        .push(ThreadSnap {
            ctx_id: 1,
            entry_func: 0,
            arg: 0,
            arg1: 0,
            tls: 0,
            completed: None,
        });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&non_idle)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
}

#[test]
fn v65_inflight_rpcs_svc_notify_and_pending_passive_roundtrip_and_fail_closed() {
    use temen_snapshot::runtime::{
        PassiveDomainSnap, PendingLiveCallSnap, PendingPassiveCallSnap, PendingSvcReqSnap,
        SvcNotifySnap, OFFER_POLICY_SINGLE,
    };

    let dummy_frame = FrameSnap {
        unit_id: 0,
        func: 0,
        block: 0,
        inst: 0,
        invoke_flags: 0,
        values: vec![],
    };
    let make_ctx_frames = |kind: ContextFramesKind| ContextFramesSnap {
        kind,
        frames: vec![dummy_frame.clone()],
        setjmps: vec![],
        next_setjmp_token: 0,
        upcall_depths: vec![],
        pending_resume: false,
        entry_pending_safepoint: false,
        is_fiber: false,
    };

    let mut art = minimal_artifact();
    art.regions.push(RegionSnap {
        id: 1,
        bytes: vec![0u8; PAGE],
        sealed_write: false,
    });
    art.regions.push(RegionSnap {
        id: 2,
        bytes: vec![0u8; PAGE],
        sealed_write: true,
    });
    art.passive_domains.push(PassiveDomainSnap {
        policy: OFFER_POLICY_SINGLE,
        artifact: Box::new(minimal_child_artifact()),
        module_ir: None,
    });

    // Root (domain 0) has Root + Thread(1) + Thread(2):
    // - Root awaits child (domain 1) active ServeHandler(10).
    // - Thread(1) awaits child (domain 1) queued PendingSvcReq(11).
    // - Thread(2) is parked inside PassiveDomain(domain 2).
    art.threads.push(ThreadSnap {
        ctx_id: 1,
        entry_func: 1,
        arg: 0,
        arg1: 0,
        tls: 0,
        completed: None,
    });
    art.threads.push(ThreadSnap {
        ctx_id: 2,
        entry_func: 1,
        arg: 0,
        arg1: 0,
        tls: 0,
        completed: None,
    });
    art.context_frames = vec![
        make_ctx_frames(ContextFramesKind::Root),
        make_ctx_frames(ContextFramesKind::Thread(1)),
        make_ctx_frames(ContextFramesKind::Thread(2)),
    ];
    art.pending_calls = vec![
        PendingLiveCallSnap {
            ctx_kind: ContextFramesKind::Root,
            target_domain_idx: 1,
            call_id: 10,
            settled_reply: None,
        },
        PendingLiveCallSnap {
            ctx_kind: ContextFramesKind::Thread(1),
            target_domain_idx: 1,
            call_id: 11,
            settled_reply: None,
        },
    ];
    art.pending_passive = vec![PendingPassiveCallSnap {
        caller_ctx_kind: ContextFramesKind::Thread(2),
        target_domain_idx: 2,
        frames: make_ctx_frames(ContextFramesKind::Root),
    }];

    // Child (domain 1) has svc_notify on region 0, active ServeHandler(10), and queued req(11).
    let mut child = minimal_child_artifact();
    child.svc_notify = Some(SvcNotifySnap {
        region_idx: 0,
        off: 16,
        badge: 0x08,
    });
    child.serve_handlers.push(ServeHandlerSnap {
        ticket: 10,
        func_idx: 2,
        tls: 0,
        export_idx: 0,
        op: 1,
        caller_domain_idx: Some(0),
        replied: false,
    });
    child.context_frames = vec![
        make_ctx_frames(ContextFramesKind::Root),
        make_ctx_frames(ContextFramesKind::ServeHandler(10)),
    ];
    child.pending_svc_reqs.push(PendingSvcReqSnap {
        call_id: 11,
        export_idx: 0,
        op: 2,
        args: vec![100, -200, 300],
        caller_domain_idx: Some(0),
    });
    art.detached_children.push(DetachedChildSnap {
        child_handle: 5,
        budget_id: 0,
        entry_func: 0,
        completed: None,
        artifact: Some(Box::new(child)),
        module_ir: None,
    });

    let bytes = encode_runtime_artifact(&art);
    let dec = decode_runtime_artifact(&bytes).expect("decode v65 in-flight offers");
    assert_eq!(dec, art);
    assert_eq!(encode_runtime_artifact(&dec), bytes);

    // 1. Dangling pending_call (no matching server req/handler) must fail closed.
    let mut dangling = art.clone();
    dangling.pending_calls[0].call_id = 999;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&dangling)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 2. Orphaned server handler (replied = false, caller_domain_idx = Some(0), missing pending_call).
    let mut orphaned = art.clone();
    orphaned.pending_calls.remove(0);
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&orphaned)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 3. Duplicate call_id across pending_svc_reqs and serve_handlers on the same server domain.
    let mut dup_id = art.clone();
    dup_id.detached_children[0]
        .artifact
        .as_mut()
        .unwrap()
        .pending_svc_reqs[0]
        .call_id = 10;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&dup_id)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 4. OOB target_domain_idx / caller_domain_idx.
    let mut oob_target = art.clone();
    oob_target.pending_calls[0].target_domain_idx = 5;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&oob_target)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 5. Context simultaneously parked in pending_calls and pending_passive.
    let mut double_park = art.clone();
    double_park.pending_passive[0].caller_ctx_kind = ContextFramesKind::Root;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&double_park)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 6. svc_notify on sealed region or unaligned offset or badge == 0.
    let mut sealed_notify = art.clone();
    sealed_notify.detached_children[0]
        .artifact
        .as_mut()
        .unwrap()
        .svc_notify = Some(SvcNotifySnap {
        region_idx: 1,
        off: 0,
        badge: 1,
    });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&sealed_notify)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    let mut unaligned_notify = art.clone();
    unaligned_notify.detached_children[0]
        .artifact
        .as_mut()
        .unwrap()
        .svc_notify = Some(SvcNotifySnap {
        region_idx: 0,
        off: 4,
        badge: 1,
    });
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&unaligned_notify)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 7. pending_passive targeting an active domain (< active_domain_count) must fail closed.
    let mut active_target_pa = art.clone();
    active_target_pa.pending_passive[0].target_domain_idx = 1;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&active_target_pa)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // 8. pending_passive target_domain_idx OOB (>= total_domain_count) must fail closed.
    let mut oob_pa = art;
    oob_pa.pending_passive[0].target_domain_idx = 3;
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&oob_pa)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
}

#[test]
fn v64_revoked_offer_roundtrip_and_fail_closed() {
    use temen_ir::{FuncType, ValType};

    let mut art = minimal_child_artifact();
    art.handles.push(DurableHandleSnap {
        handle: 1024,
        name: None,
        kind: DurableHandleKind::RevokedOffer {
            ops: vec![(
                "ping".into(),
                FuncType {
                    params: vec![ValType::I64],
                    results: vec![ValType::I64],
                },
            )],
        },
    });
    art.handles.push(DurableHandleSnap {
        handle: 1025,
        name: Some("dead_svc".into()),
        kind: DurableHandleKind::RevokedOffer {
            ops: vec![(
                "add".into(),
                FuncType {
                    params: vec![ValType::I64, ValType::I64],
                    results: vec![ValType::I64],
                },
            )],
        },
    });

    let bytes = encode_runtime_artifact(&art);
    let dec = decode_runtime_artifact(&bytes).expect("decode v64 revoked offers");
    assert_eq!(dec, art);
    assert_eq!(encode_runtime_artifact(&dec), bytes);

    // Empty op name inside RevokedOffer must fail closed on decode.
    let mut bad_name = art.clone();
    bad_name.handles[0].kind = DurableHandleKind::RevokedOffer {
        ops: vec![(
            String::new(),
            FuncType {
                params: vec![],
                results: vec![ValType::I64],
            },
        )],
    };
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_name)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
}

#[test]
fn v66_va_reservations_roundtrip_and_fail_closed() {
    use temen_snapshot::runtime::{VaReservationSnap, MAX_VA_RESERVATIONS};

    let mut art = minimal_artifact();
    art.va_reservations = vec![
        VaReservationSnap {
            start: 1 << 16,
            len: 4 * PAGE as u64,
        },
        VaReservationSnap {
            start: 1 << 17,
            len: 8 * PAGE as u64,
        },
    ];
    let bytes = encode_runtime_artifact(&art);
    let dec = decode_runtime_artifact(&bytes).expect("decode v66 va_reservations");
    assert_eq!(dec, art);
    assert_eq!(encode_runtime_artifact(&dec), bytes);

    // Null-guard overlap (start == 0) must fail closed.
    let mut bad_null = art.clone();
    bad_null.va_reservations = vec![VaReservationSnap {
        start: 0,
        len: PAGE as u64,
    }];
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_null)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Unaligned start or len must fail closed.
    let mut bad_align = art.clone();
    bad_align.va_reservations = vec![VaReservationSnap {
        start: PAGE as u64 + 16,
        len: PAGE as u64,
    }];
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_align)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Zero length must fail closed.
    let mut bad_zero = art.clone();
    bad_zero.va_reservations = vec![VaReservationSnap {
        start: 1 << 16,
        len: 0,
    }];
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_zero)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Exceeds reserved window (1 << 18) must fail closed.
    let mut bad_oob = art.clone();
    bad_oob.va_reservations = vec![VaReservationSnap {
        start: (1 << 18) - PAGE as u64,
        len: 2 * PAGE as u64,
    }];
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_oob)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Overlapping reservations must fail closed.
    let mut bad_overlap = art.clone();
    bad_overlap.va_reservations = vec![
        VaReservationSnap {
            start: 1 << 16,
            len: 4 * PAGE as u64,
        },
        VaReservationSnap {
            start: (1 << 16) + 2 * PAGE as u64,
            len: 4 * PAGE as u64,
        },
    ];
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_overlap)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));

    // Count exceeding MAX_VA_RESERVATIONS must fail closed.
    let mut bad_count = minimal_artifact();
    bad_count.reserved_log2 = 30;
    bad_count.va_reservations = (0..=MAX_VA_RESERVATIONS)
        .map(|i| VaReservationSnap {
            start: ((i as u64) * 2 + 16) * PAGE as u64,
            len: PAGE as u64,
        })
        .collect();
    assert!(matches!(
        decode_runtime_artifact(&encode_runtime_artifact(&bad_count)),
        Err(RuntimeSnapshotError::Malformed(_))
    ));
}
