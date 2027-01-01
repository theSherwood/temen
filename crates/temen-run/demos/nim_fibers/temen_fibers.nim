## Ergonomic stackful fibers for Nim on Temen (`cont.new` / `cont.resume` / `suspend`).
##
## Layer 1 (zero plugin overhead):
## - Raw `{.importc: "__vm_fiber_*".}` bindings served by `temen-leng`'s compute shim.
## - Typed `Task[T]`, `Generator[T]`, `yieldRaw`, `yieldPoint`, `await`, ARC-safe environment
##   cleanup, and `ErrorCode` exception propagation across fiber boundaries.
##
## Layer 2 (optional Nimony template plugin):
## - `spawn fn(a, b, ...)` desugars any call expression into a typed `Task[T]` with automatic
##   argument/result marshalling, ARC destruction, exception forwarding, and compile-time
##   rejection of `var`/`out` caller-stack aliases.

import std/syncio

const
  FiberSuspended* = 0'i32  ## Fiber yielded via `suspend` (resumable).
  FiberDone* = 1'i32       ## Fiber returned normally (finished).
  FiberParked* = 3'i32     ## Fiber parked inside a blocking futex/cap op (re-poll or block-resume).
  FiberSpent* = -9'i32     ## `-EBADF`: handle already finished.
  DefaultFiberStack* = 65536

type
  FiberEntry* = proc (arg: int64): int64 {.nimcall.}
  EnvDropProc* = proc (p: pointer) {.nimcall.}

proc vmFiberNew*(fn: FiberEntry; stack: pointer): int64 {.importc: "__vm_fiber_new", sideEffect.}
proc vmFiberResume*(k, arg: int64; status: ptr cint): int64 {.importc: "__vm_fiber_resume", sideEffect.}
proc vmFiberResumeBlock*(k, arg: int64; status: ptr cint): int64 {.importc: "__vm_fiber_resume_block", sideEffect.}
proc vmFiberSuspend*(val: int64): int64 {.importc: "__vm_fiber_suspend", sideEffect.}
proc vmFiberNotify*(post: cint): cint {.importc: "__vm_fiber_notify", sideEffect.}
proc vmFiberReadyPop*(): int64 {.importc: "__vm_fiber_ready_pop", sideEffect.}

proc yieldRaw*(val: int64 = 0'i64): int64 {.inline.} =
  ## Suspend the current fiber back to its resumer, preserving `localErr` across the switch so
  ## another fiber running on the same vCPU cannot clobber this fiber's exception state.
  let savedErr = localErr
  localErr = Success
  result = vmFiberSuspend(val)
  localErr = savedErr

proc yieldPoint*() {.inline.} =
  ## Cooperative yield point with no payload.
  discard yieldRaw(0'i64)

type
  Task*[T] = object
    handle*: int64
    stack: nil pointer
    env: nil pointer
    resPtr: nil ptr T
    errPtr: nil ptr ErrorCode
    dropEnv: nil EnvDropProc
    started: bool
    done*: bool
    lastStatus*: cint

proc cleanupTask*[T](t: var Task[T]) =
  let e = t.env
  let d = t.dropEnv
  if e != nil and d != nil:
    d(e)
  t.env = nil
  t.resPtr = nil
  t.errPtr = nil
  t.dropEnv = nil
  let s = t.stack
  if s != nil:
    dealloc(s)
    t.stack = nil

proc `=wasMoved`*[T](t: var Task[T]) =
  t.stack = nil
  t.env = nil
  t.resPtr = nil
  t.errPtr = nil
  t.dropEnv = nil
  t.done = true

proc `=destroy`*[T](t: var Task[T]) =
  # Only free the stack/env once the fiber is no longer suspended on it.
  if t.done:
    cleanupTask(t)

proc `=copy`*[T](dest: var Task[T]; src: Task[T]) {.error.}

proc freeEnv*[E](raw: pointer) {.nimcall.} =
  `=destroy`(cast[ptr E](raw)[])
  dealloc(raw)

proc allocOrTrap(bytes: int): pointer =
  let p = alloc(bytes)
  if p == nil:
    quit "temen_fibers: out of memory"
  result = p

proc alloc0OrTrap*(bytes: int): pointer =
  let p = alloc0(bytes)
  if p == nil:
    quit "temen_fibers: out of memory"
  result = p

proc initTask*[T](entry: FiberEntry; env: pointer; resPtr: ptr T;
                  errPtr: ptr ErrorCode; dropEnv: EnvDropProc;
                  stackBytes: int = DefaultFiberStack): Task[T] =
  let stack = allocOrTrap(stackBytes)
  let h = vmFiberNew(entry, stack)
  result = Task[T](
    handle: h,
    stack: stack,
    env: env,
    resPtr: resPtr,
    errPtr: errPtr,
    dropEnv: dropEnv,
    started: false,
    done: false,
    lastStatus: FiberSuspended
  )

proc tryStep*[T](t: var Task[T]; blockIfParked = false): cint =
  ## Advance the task by one turn. Returns `FiberSuspended`, `FiberParked`, or `FiberDone`.
  if t.done:
    return FiberDone
  let arg = if not t.started: cast[int64](t.env) else: 0'i64
  t.started = true
  var st: cint = 0
  if blockIfParked:
    discard vmFiberResumeBlock(t.handle, arg, addr st)
  else:
    discard vmFiberResume(t.handle, arg, addr st)
  t.lastStatus = st
  if st == FiberDone or st == FiberSpent:
    t.done = true
  result = st

proc await*[T: HasDefault](t: var Task[T]): T {.raises.} =
  ## Drive a `Task[T]` to completion (blocking cleanly on `cont.resume.block` if parked on a
  ## futex/capability wait), re-raise any `ErrorCode` raised inside the fiber, and return `T`.
  while not t.done:
    let st = tryStep(t, blockIfParked = (t.lastStatus == FiberParked))
    if st == FiberDone or st == FiberSpent:
      break
  let ep = t.errPtr
  let err = if ep != nil: ep[] else: Success
  if err != Success:
    cleanupTask(t)
    raise err
  let rp = t.resPtr
  if rp != nil:
    result = move(rp[])
  else:
    result = default(T)
  cleanupTask(t)

# ── Typed stackful Generator[T] ──────────────────────────────────────────────────────────────

type
  GenBody* = proc () {.nimcall.}

  GenEnv*[T] = object
    fn: GenBody
    slot: T
    hasItem: bool
    err: ErrorCode

  Generator*[T] = object
    handle*: int64
    stack: nil pointer
    env: nil ptr GenEnv[T]
    started: bool
    done*: bool

proc `=wasMoved`*[T](g: var Generator[T]) =
  g.stack = nil
  g.env = nil
  g.done = true

proc `=destroy`*[T](g: var Generator[T]) =
  if g.done:
    let e = g.env
    if e != nil:
      `=destroy`(e[])
      dealloc(e)
      g.env = nil
    let s = g.stack
    if s != nil:
      dealloc(s)
      g.stack = nil

proc `=copy`*[T](dest: var Generator[T]; src: Generator[T]) {.error.}

var currentGenSlot {.threadvar.}: nil pointer

proc yieldItem*[T](val: sink T) =
  ## Yield a typed item from anywhere inside a `Generator[T]` call stack.
  let raw = currentGenSlot
  if raw == nil: return
  let env = cast[ptr GenEnv[T]](raw)
  env.slot = ensureMove(val)
  env.hasItem = true
  let savedSlot = currentGenSlot
  discard yieldRaw(1'i64)
  currentGenSlot = savedSlot

proc newGenerator*[T: HasDefault](fn: GenBody;
                                  stackBytes: int = DefaultFiberStack): Generator[T] =
  proc tramp(rawEnv: int64): int64 {.nimcall.} =
    let env = cast[ptr GenEnv[T]](rawEnv)
    let prevSlot = currentGenSlot
    currentGenSlot = cast[pointer](env)
    try:
      env.fn()
    except ErrorCode as e:
      env.err = e
    currentGenSlot = prevSlot
    env.hasItem = false
    result = 0'i64

  let env = cast[ptr GenEnv[T]](alloc0OrTrap(sizeof(GenEnv[T])))
  env.fn = fn
  let stack = allocOrTrap(stackBytes)
  let h = vmFiberNew(tramp, stack)
  result = Generator[T](
    handle: h,
    stack: stack,
    env: env,
    started: false,
    done: false
  )

proc next*[T: HasDefault](g: var Generator[T]; outVal: var T): bool {.raises.} =
  if g.done:
    return false
  let env = g.env
  if env == nil:
    g.done = true
    return false
  let arg = if not g.started: cast[int64](env) else: 0'i64
  g.started = true
  while true:
    var st: cint = 0
    discard vmFiberResumeBlock(g.handle, arg, addr st)
    if st == FiberParked:
      continue
    if st == FiberDone or st == FiberSpent:
      g.done = true
      let err = env.err
      if err != Success:
        raise err
      return false
    if env.hasItem:
      outVal = move(env.slot)
      env.hasItem = false
      return true

iterator items*[T: HasDefault](g: var Generator[T]): T {.raises, sideEffect.} =
  var item = default(T)
  while next(g, item):
    yield item

# ── Layer 2: Nimony template plugin for transparent `spawn call(a, b, ...)` ─────────────────

template spawn*(call: typed): untyped {.plugin: "deps/spawn_fiber".}
