//! `temen-snapshot` — the durable-domain **snapshot artifact codec** (DURABILITY.md §12).
//!
//! A **tooling-tier, +0-TCB, `#![forbid(unsafe_code)]`** crate that (de)serializes a quiesced
//! durable domain into the canonical `KIND_SNAPSHOT` TLV container ([`FORMAT_VERSION`]).
//!
//! - [`runtime`]: engine-neutral codec used by `temen-runtime` (zero `temen-interp` dependency,
//!   wasm32-clean, covers sparse `PageMap` `#2628`, uniform `ServeHandler` durable slots `#2804`,
//!   multi-context threads/fibers/§14 detached children/twins/pipes/regions/3-dim `BudgetTree`
//!   `#2533`).

#![forbid(unsafe_code)]

/// Canonical snapshot container format version (`WIRE.md` `KIND_SNAPSHOT`).
///
/// v57 (`#3263`): compacted built-in `cap_id` & `CAP_SELF` ABI (`CAP_ATTEST`, `CODE`, `POST`,
/// `ATTESTER`, uniform `Budget`, `svc.wait` unifying `svc.poll`); thaw recomputes attestation and
/// trust labels from the restoring host rather than trusting snapshot bytes (Invariant #3).
/// v58 (`#3272`): carry `RegionSnap::sealed_write` (`F_SEAL_WRITE`) and
/// `DurableHandleKind::SharedRegion::writable` (read-only attenuation) in `TAG_REGIONS`/`TAG_HANDLES`.
/// v59 (`#2327`): carry `JitTableSnap::live_ref_slots` so partially uninstalled unit-own `ref.func`
/// slots survive freeze/thaw without colliding with reused slots, and remap unit indices across
/// compacted holes.
/// v60 (`#3318`): add canonical host-captured IR execution frames (`TAG_FRAMES = 11`) for
/// un-instrumented freeze/thaw validated against verified SSA register types (`#3034`), and carry
/// optional `module_ir` on `DetachedChildSnap` / `TwinSnap` so live child domains running distinct
/// modules thaw faithfully (`#3098`).
/// v61 (`#3319`): retire in-window `ShadowArena`, `root_sp`, and per-context `durable_slot` / `sp`;
/// all live execution contexts carry canonical host-captured IR frames in `TAG_FRAMES`.
/// v62 (`#3373`): add durable offer handles (`ExternalOffer` with structural op signatures,
/// cut-internal `LiveOffer`, cut-internal `AnimatedOffer`) and `TAG_ANIMATED_PROVIDERS = 13`.
/// v63 (`#3374`): add durable cut-internal in-flight `LiveOffer` RPC re-linking
/// (`TAG_PENDING_SVC_REQS = 15`, `TAG_PENDING_CALLS = 16`, extended `ServeHandlerSnap`),
/// cut-internal `self.svc_notify` doorbell (`TAG_SVC_NOTIFY = 14`), and mid-call `AnimatedOffer`
/// frames (`TAG_PENDING_ANIMATED = 17`).
/// v64 (`#1681`): add `DurableHandleKind::RevokedOffer` (`HANDLE_REVOKED_OFFER = 13`) so
/// dead/poisoned `LiveOffer` and `AnimatedOffer` handles preserve permanent revocation (`-EBADF`,
/// Invariant #5) across freeze/thaw without requiring live targets or names.
/// v65 (`#3375`): fold `AnimatedOffer` into caller-driven passive `LiveOffer` — retire
/// `DurableHandleKind::AnimatedOffer` (`HANDLE_ANIMATED_OFFER`), replace `TAG_ANIMATED_PROVIDERS`
/// with unified cut-indexed `TAG_PASSIVE_DOMAINS = 13` (`PassiveDomainSnap`), and point
/// `TAG_PENDING_PASSIVE = 17` (`PendingPassiveCallSnap`) at unified `target_domain_idx`.
/// v66 (`#3444`): add `TAG_VA_RESERVATIONS = 18` (`VaReservationSnap`) to persist uncommitted
/// `PROT_NONE` virtual-address reservations across freeze/thaw so post-thaw `AddressSpace::map_any`
/// never collides with a guest allocator's reserved VA span.
pub const FORMAT_VERSION: u16 = 66;

/// Canonical snapshot page granularity (4 KiB).
pub const PAGE: usize = 4096;

pub mod runtime;
