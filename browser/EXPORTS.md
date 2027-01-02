# Browser export ABI

**Generated — do not edit by hand.** Regenerate with `cargo run --bin genexports` (in `browser/`). Every `#[no_mangle] extern "C"` export of the `temen-browser` cdylib, by driver family, against what the page's JS actually calls by name. `tests/exports_abi.rs` pins that every name the JS touches is exported, and that this file is fresh (#1414).

**373 exports** in 40 families — 341 referenced from JS, 32 referenced by nothing, 86 behind a `cfg`.

| family | exports | referenced from JS | `cfg`-gated |
|---|---:|---:|---:|
| `(corpus runners)` | 15 | 0 | 0 |
| `abi` | 1 | 1 | 0 |
| `alloc` | 1 | 1 | 0 |
| `bash` | 7 | 7 | 0 |
| `callprof` | 4 | 4 | 4 |
| `compat` | 1 | 1 | 0 |
| `coop` | 94 | 88 | 0 |
| `dap` | 8 | 8 | 0 |
| `dealloc` | 1 | 1 | 0 |
| `durable` | 4 | 4 | 0 |
| `exit` | 1 | 1 | 0 |
| `fault` | 1 | 1 | 0 |
| `foreign` | 8 | 8 | 8 |
| `framebuffer` | 4 | 4 | 0 |
| `jspb` | 2 | 2 | 0 |
| `link` | 9 | 8 | 0 |
| `mem` | 3 | 0 | 0 |
| `module` | 3 | 0 | 0 |
| `nim` | 6 | 6 | 0 |
| `notes` | 2 | 2 | 0 |
| `onramp` | 32 | 30 | 0 |
| `par` | 22 | 22 | 18 |
| `parse` | 4 | 4 | 0 |
| `pg` | 9 | 9 | 0 |
| `plan` | 5 | 5 | 0 |
| `prep` | 1 | 1 | 0 |
| `run` | 19 | 19 | 0 |
| `run0` | 1 | 1 | 0 |
| `selfhost` | 1 | 0 | 0 |
| `set` | 4 | 4 | 0 |
| `snapshot` | 2 | 2 | 0 |
| `status` | 1 | 1 | 0 |
| `stderr` | 2 | 2 | 0 |
| `stdout` | 2 | 2 | 0 |
| `trap` | 2 | 2 | 0 |
| `warm` | 5 | 5 | 0 |
| `wasm` | 15 | 14 | 0 |
| `wasmjit` | 15 | 15 | 0 |
| `webgpu` | 1 | 1 | 1 |
| `x2` | 55 | 55 | 55 |

## Exports by family

An export marked *unreferenced* is called by no JS or HTML in `browser/`; one marked with a `cfg` exists only in builds where that cfg holds, so a JS caller on another build gets a missing function at runtime (the source-level scan cannot see which build a page runs).

### `(corpus runners)`

- `run_capture` — *unreferenced*
- `run_durable` — *unreferenced*
- `run_dynlink` — *unreferenced*
- `run_fiber` — *unreferenced*
- `run_float` — *unreferenced*
- `run_fork` — *unreferenced*
- `run_guest` — *unreferenced*
- `run_jit` — *unreferenced*
- `run_powerbox` — *unreferenced*
- `run_reflect` — *unreferenced*
- `run_region` — *unreferenced*
- `run_roundtrip` — *unreferenced*
- `run_simd` — *unreferenced*
- `run_tailcall` — *unreferenced*
- `run_threads` — *unreferenced*

### `abi`

- `temen_abi_is64`

### `alloc`

- `temen_alloc`

### `bash`

- `temen_bash_coop_drain`
- `temen_bash_coop_exit`
- `temen_bash_coop_feed`
- `temen_bash_coop_idle_timer`
- `temen_bash_coop_open`
- `temen_bash_coop_pass_time`
- `temen_bash_coop_pump`

### `callprof`

- `temen_callprof_dump` — `cfg(feature = "callprof")`
- `temen_callprof_len` — `cfg(feature = "callprof")`
- `temen_callprof_ptr` — `cfg(feature = "callprof")`
- `temen_callprof_reset` — `cfg(feature = "callprof")`

### `compat`

- `temen_compat_run_all`

### `coop`

- `temen_coop_argv_len`
- `temen_coop_argv_ptr`
- `temen_coop_bounce_slots`
- `temen_coop_call_interp`
- `temen_coop_cap_len`
- `temen_coop_cap_ptr`
- `temen_coop_capture_artifact` — *unreferenced*
- `temen_coop_close`
- `temen_coop_deliver`
- `temen_coop_deliver_cap`
- `temen_coop_deliver_fault_addr`
- `temen_coop_deliver_freeze`
- `temen_coop_deliver_jit`
- `temen_coop_deliver_jit_trap`
- `temen_coop_deliver_trap`
- `temen_coop_freeze_requested`
- `temen_coop_fs_image`
- `temen_coop_fs_ptr`
- `temen_coop_fuel_draw`
- `temen_coop_fuel_refill`
- `temen_coop_fuel_refund`
- `temen_coop_func`
- `temen_coop_idle_timer`
- `temen_coop_jit_code`
- `temen_coop_jit_param_types_ptr`
- `temen_coop_jit_result_types_len`
- `temen_coop_jit_result_types_ptr`
- `temen_coop_jit_wasm_by_handle_ptr`
- `temen_coop_jit_wasm_by_slot_len`
- `temen_coop_jit_wasm_len`
- `temen_coop_jit_wasm_ptr`
- `temen_coop_leaf_emits`
- `temen_coop_leaf_yield`
- `temen_coop_mapped`
- `temen_coop_mapped_now`
- `temen_coop_module`
- `temen_coop_nfuncs`
- `temen_coop_open`
- `temen_coop_open_fs`
- `temen_coop_open_selfhost_fs`
- `temen_coop_paged`
- `temen_coop_pagestate_len`
- `temen_coop_pagestate_ptr`
- `temen_coop_pagestate_stamp`
- `temen_coop_pass_time`
- `temen_coop_program_key`
- `temen_coop_program_key_ptr`
- `temen_coop_program_leaf`
- `temen_coop_program_pic_count`
- `temen_coop_program_pic_lib_fbase`
- `temen_coop_program_pic_lib_got_ptr`
- `temen_coop_program_pic_lib_key`
- `temen_coop_program_pic_lib_nfuncs`
- `temen_coop_program_pic_lib_wasm_len`
- `temen_coop_program_pic_lib_wasm_ptr`
- `temen_coop_program_pic_shims_len`
- `temen_coop_program_pic_shims_ptr`
- `temen_coop_program_pic_table_size`
- `temen_coop_program_wasm_len`
- `temen_coop_program_wasm_ptr`
- `temen_coop_read` — *unreferenced*
- `temen_coop_read_ptr` — *unreferenced*
- `temen_coop_region_emits`
- `temen_coop_reset_hotness`
- `temen_coop_run`
- `temen_coop_run_for`
- `temen_coop_set_emit_cap` — *unreferenced*
- `temen_coop_set_emitted_work`
- `temen_coop_set_hotness`
- `temen_coop_set_tls`
- `temen_coop_shim_ptr`
- `temen_coop_shim_wasm`
- `temen_coop_shims_bundle`
- `temen_coop_shims_bundle_ptr`
- `temen_coop_slot_func`
- `temen_coop_slot_unit`
- `temen_coop_spill_bytes`
- `temen_coop_spill_ptr`
- `temen_coop_table_gen`
- `temen_coop_table_log2`
- `temen_coop_task`
- `temen_coop_tierup_mem`
- `temen_coop_tierup_param_types_ptr`
- `temen_coop_tierup_result_types_len`
- `temen_coop_tierup_result_types_ptr`
- `temen_coop_tierup_root`
- `temen_coop_tierup_win_len` — *unreferenced*
- `temen_coop_tierup_win_ptr`
- `temen_coop_tls`
- `temen_coop_value`
- `temen_coop_wasm_len`
- `temen_coop_wasm_ptr`
- `temen_coop_win_len`
- `temen_coop_win_ptr` — *unreferenced*

### `dap`

- `temen_dap_freeze_artifact`
- `temen_dap_request`
- `temen_dap_reset`
- `temen_dap_response_len`
- `temen_dap_response_ptr`
- `temen_dap_stage_artifact`
- `temen_dap_stage_fs_base`
- `temen_dap_stage_module`

### `dealloc`

- `temen_dealloc`

### `durable`

- `temen_durable_art_len`
- `temen_durable_art_ptr`
- `temen_durable_freeze`
- `temen_durable_thaw_resume`

### `exit`

- `temen_exit_code`

### `fault`

- `temen_fault_addr`

### `foreign`

- `temen_foreign_bench` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_foreign_next_id` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_foreign_poke` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_foreign_read_words` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_foreign_recycle_id` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_foreign_selftest` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_foreign_slots` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_foreign_write_words` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`

### `framebuffer`

- `temen_framebuffer_height`
- `temen_framebuffer_len`
- `temen_framebuffer_ptr`
- `temen_framebuffer_width`

### `jspb`

- `temen_jspb_read`
- `temen_jspb_write`

### `link`

- `temen_link_child_libs`
- `temen_link_encode_libs`
- `temen_link_lib_close`
- `temen_link_lib_open`
- `temen_link_run`
- `temen_link_run_lib`
- `temen_link_run_libs`
- `temen_link_text_lib` — *unreferenced*
- `temen_link_text_libs`

### `mem`

- `temen_mem_profile` — *unreferenced*
- `temen_mem_profile_stats_len` — *unreferenced*
- `temen_mem_profile_stats_ptr` — *unreferenced*

### `module`

- `temen_module_imports` — *unreferenced*
- `temen_module_imports_len` — *unreferenced*
- `temen_module_imports_ptr` — *unreferenced*

### `nim`

- `temen_nim_file`
- `temen_nim_file_ptr`
- `temen_nim_module_suffix`
- `temen_nim_open`
- `temen_nim_remove`
- `temen_nim_toolchain`

### `notes`

- `temen_notes_len`
- `temen_notes_ptr`

### `onramp`

- `temen_onramp_artifact_ptr`
- `temen_onramp_close`
- `temen_onramp_frame_begin`
- `temen_onramp_freeze`
- `temen_onramp_key`
- `temen_onramp_mouse`
- `temen_onramp_open`
- `temen_onramp_open_fs`
- `temen_onramp_set_grant_instantiator` — *unreferenced*
- `temen_onramp_stage_budget`
- `temen_onramp_stage_clear`
- `temen_onramp_stage_js_cap`
- `temen_onramp_stage_js_cap_msg` — *unreferenced*
- `temen_onramp_stage_memory_log2`
- `temen_onramp_stage_module`
- `temen_onramp_stage_pic_lib`
- `temen_onramp_thaw`
- `temen_onramp_timeline_begin_tick`
- `temen_onramp_timeline_close`
- `temen_onramp_timeline_end_tick`
- `temen_onramp_timeline_key`
- `temen_onramp_timeline_keyframe_at`
- `temen_onramp_timeline_keyframe_count`
- `temen_onramp_timeline_len`
- `temen_onramp_timeline_mouse`
- `temen_onramp_timeline_open`
- `temen_onramp_timeline_seek_begin`
- `temen_onramp_timeline_taped_at`
- `temen_onramp_timeline_taped_count`
- `temen_onramp_timeline_tick`
- `temen_onramp_timeline_truncate`
- `temen_onramp_trap_len`

### `par`

- `temen_par_alloc`
- `temen_par_dealloc`
- `temen_par_jit_codegen_service` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_jit_set_codegen` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_last_panic_len`
- `temen_par_last_panic_ptr`
- `temen_par_powerbox` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_inst` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_io` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_jit_codegen` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_jit_runtime` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_nim` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_none` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_onramp` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_posix` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_shell` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_powerbox_warm` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_set_workers` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_stderr_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_stderr_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_stdout_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_par_stdout_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`

### `parse`

- `temen_parse`
- `temen_parse_len`
- `temen_parse_ptr`
- `temen_parse_unit`

### `pg`

- `temen_pg_close`
- `temen_pg_idle_timer`
- `temen_pg_open`
- `temen_pg_pass_time`
- `temen_pg_query`
- `temen_pg_resume`
- `temen_pg_snapshot`
- `temen_pg_snapshot_len`
- `temen_pg_snapshot_ptr`

### `plan`

- `temen_plan_add_module`
- `temen_plan_reset`
- `temen_plan_run`
- `temen_plan_set_workspace`
- `temen_plan_validate`

### `prep`

- `temen_prep_bench`

### `run`

- `temen_run`
- `temen_run_bash`
- `temen_run_bench`
- `temen_run_capture`
- `temen_run_durable`
- `temen_run_dynlink`
- `temen_run_jit`
- `temen_run_nested`
- `temen_run_onramp`
- `temen_run_onramp_fs`
- `temen_run_pb`
- `temen_run_pg`
- `temen_run_reflect`
- `temen_run_region`
- `temen_run_report_len`
- `temen_run_report_ptr`
- `temen_run_shared`
- `temen_run_shell`
- `temen_run_value`

### `run0`

- `temen_run0`

### `selfhost`

- `temen_selfhost_emit_object_fs` — *unreferenced*

### `set`

- `temen_set_mem_grant`
- `temen_set_observe_domains`
- `temen_set_run_env`
- `temen_set_worker_wall_clock`

### `snapshot`

- `temen_snapshot_len`
- `temen_snapshot_ptr`

### `status`

- `temen_status`

### `stderr`

- `temen_stderr_len`
- `temen_stderr_ptr`

### `stdout`

- `temen_stdout_len`
- `temen_stdout_ptr`

### `trap`

- `temen_trap_len`
- `temen_trap_ptr`

### `warm`

- `temen_warm_close`
- `temen_warm_coop_open`
- `temen_warm_coop_prepare`
- `temen_warm_eval`
- `temen_warm_open`

### `wasm`

- `temen_wasm_cache_clear_entry`
- `temen_wasm_cache_enable`
- `temen_wasm_cache_entry_emit_key_ptr` — *unreferenced*
- `temen_wasm_cache_entry_key_len`
- `temen_wasm_cache_entry_key_ptr`
- `temen_wasm_cache_entry_meta_len`
- `temen_wasm_cache_entry_meta_ptr`
- `temen_wasm_cache_entry_wasm_len`
- `temen_wasm_cache_entry_wasm_ptr`
- `temen_wasm_cache_seed_module`
- `temen_wasm_cache_seed_pic`
- `temen_wasm_cache_staged_keys_len`
- `temen_wasm_cache_staged_keys_ptr`
- `temen_wasm_cache_take_next`
- `temen_wasm_cache_version`

### `wasmjit`

- `temen_wasmjit_call_interp`
- `temen_wasmjit_call_scratch_bytes`
- `temen_wasmjit_compile`
- `temen_wasmjit_compile_b2`
- `temen_wasmjit_compile_full`
- `temen_wasmjit_env_bytes`
- `temen_wasmjit_fault_off`
- `temen_wasmjit_freeze_cur_off`
- `temen_wasmjit_freeze_end_off`
- `temen_wasmjit_freeze_state_off`
- `temen_wasmjit_init_window`
- `temen_wasmjit_len`
- `temen_wasmjit_ptr`
- `temen_wasmjit_spill_sp_off`
- `temen_wasmjit_tls_off`

### `webgpu`

- `temen_webgpu_notify_readback` — `cfg(target_arch = "wasm32")`

### `x2`

- `temen_x2_answer` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_bounce_slots` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_bytes_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_call_interp` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_context_slot` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_deliver_fault_addr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_feed` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_feed_cap` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_feed_end` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_feed_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_fuel_draw` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_fuel_refill` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_fuel_refund` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_leaf_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_mapped_now` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_nfuncs` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_open` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_paged` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_pagestate_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_pagestate_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_pagestate_version` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_preemit_count` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_preemit_next` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_preemit_wasm_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_key` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_key_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_count` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_lib_fbase` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_lib_got_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_lib_key` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_lib_nfuncs` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_lib_wasm_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_lib_wasm_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_shims_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_shims_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_program_pic_table_size` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_run` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_set_tls` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_shim_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_signal_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_slot_func` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_slot_unit` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_slot_wasm_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_spill_bytes` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_spill_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_stop` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_table_gen` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_table_log2` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_thread` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_tls` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_wait` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_wake` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_wasm_len` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`
- `temen_x2_wasm_ptr` — `cfg(all(target_arch = "wasm32", target_feature = "atomics"))`

