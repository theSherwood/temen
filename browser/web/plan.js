// Declarative **Plan document** client (#1717 Option C, #1807, #1721, #3364).
// Stages binary `.temen` or Temen IR text modules into the engine (`temen_plan_add_module`),
// validates canonical `version: 1` JSON plans (`temen_plan_validate`), and runs the generated
// verified root guest over §14 children + `Pipe`/`SharedRegion`/`Offer` edges (`temen_plan_run`).

import { readRunReport } from './telemetry.js';

const enc = new TextEncoder();
const dec = new TextDecoder();

function readBuf(eng, ptrFn, lenFn) {
  const len = lenFn();
  if (!len) return '';
  const ptr = ptrFn();
  return dec.decode(new Uint8Array(eng.memory.buffer).slice(ptr, ptr + len));
}

function withBytes(eng, bytes, fn) {
  const arr = bytes instanceof Uint8Array ? bytes : enc.encode(String(bytes));
  if (!arr.length) return fn(0, 0);
  const p = eng.ex.temen_alloc(arr.length);
  new Uint8Array(eng.memory.buffer).set(arr, p);
  try {
    return fn(p, arr.length);
  } finally {
    eng.ex.temen_dealloc(p, arr.length);
  }
}

export function validatePlan(eng, doc) {
  const text = typeof doc === 'string' ? doc : JSON.stringify(doc);
  const rc = withBytes(eng, text, (p, n) => eng.ex.temen_plan_validate(p, n));
  if (rc === 0) {
    return { ok: true, rootIr: readBuf(eng, eng.ex.temen_stdout_ptr, eng.ex.temen_stdout_len), error: '' };
  }
  return { ok: false, rootIr: '', error: readBuf(eng, eng.ex.temen_stderr_ptr, eng.ex.temen_stderr_len) };
}

export function runPlan(eng, modules, doc, stdinBytes = null, workspaceImage = null) {
  eng.ex.temen_plan_reset();
  try {
    if (workspaceImage && workspaceImage.length) {
      const wsRc = withBytes(eng, workspaceImage, (p, n) => eng.ex.temen_plan_set_workspace(p, n));
      if (wsRc !== 0) {
        const err = readBuf(eng, eng.ex.temen_stderr_ptr, eng.ex.temen_stderr_len);
        return { value: 0, status: eng.ex.temen_status(), exitCode: 0, stdout: '', stderr: `workspace: ${err}`, report: null };
      }
    }
    for (let i = 0; i < modules.length; i++) {
      const idx = withBytes(eng, modules[i], (p, n) => eng.ex.temen_plan_add_module(p, n));
      if (idx < 0) {
        const err = readBuf(eng, eng.ex.temen_stderr_ptr, eng.ex.temen_stderr_len);
        return { value: 0, status: eng.ex.temen_status(), exitCode: 0, stdout: '', stderr: `module ${i}: ${err}`, report: null };
      }
    }
    const text = typeof doc === 'string' ? doc : JSON.stringify(doc);
    const jsonBytes = enc.encode(text);
    const stdin = stdinBytes
      ? (stdinBytes instanceof Uint8Array ? stdinBytes : enc.encode(String(stdinBytes)))
      : new Uint8Array(0);
    // Allocate both buffers before writing so memory growth never detaches a view.
    const jp = eng.ex.temen_alloc(jsonBytes.length);
    const sp = stdin.length ? eng.ex.temen_alloc(stdin.length) : 0;
    const view = new Uint8Array(eng.memory.buffer);
    view.set(jsonBytes, jp);
    if (sp) view.set(stdin, sp);
    let value;
    try {
      value = eng.ex.temen_plan_run(jp, jsonBytes.length, sp, stdin.length);
    } finally {
      eng.ex.temen_dealloc(jp, jsonBytes.length);
      if (sp) eng.ex.temen_dealloc(sp, stdin.length);
    }
    const status = eng.ex.temen_status();
    const exitCode = eng.ex.temen_exit_code();
    const stdout = readBuf(eng, eng.ex.temen_stdout_ptr, eng.ex.temen_stdout_len);
    const stderr = readBuf(eng, eng.ex.temen_stderr_ptr, eng.ex.temen_stderr_len);
    const report = readRunReport(eng.ex, eng.memory);
    return { value: Number(value), status, exitCode, stdout, stderr, report };
  } finally {
    eng.ex.temen_plan_reset();
  }
}
