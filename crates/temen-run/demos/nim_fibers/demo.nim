## Prototype demo of ergonomic Temen stackful fibers in Nim:
## 1. Transparent `spawn call(a, b)` via Nimony template plugin (`deps/spawn_fiber.nim`)
## 2. Deep, uncolored cooperative suspension across ordinary Nim procs
## 3. ARC `string` arguments and return values across fiber boundaries
## 4. `ErrorCode` exception propagation from inside a fiber back to `await`
## 5. Typed `Generator[int]` consumed with `for x in gen:`
## 6. Transparent kernel parking (`nanosleep` inside a fiber -> `FiberParked` -> wake)

import std/[syncio, posix/posix]
import temen_fibers

var trace {.threadvar.}: seq[string]

proc innerStep(tag: string; step: int): int =
  # Ordinary, uncolored proc suspending deep inside a fiber call stack!
  trace.add tag & ":" & $step
  yieldPoint()
  result = step * 10

proc compute(tag: string; base, count: int): int =
  result = base
  for i in 1 .. count:
    result += innerStep(tag, i)

proc greet(prefix, name: string): string =
  yieldPoint()
  result = prefix & ", " & name & "!"

proc mayFail(x: int): int {.raises.} =
  yieldPoint()
  if x < 0:
    raise ValueError
  result = x * 2

proc slowAdd(a, b: int): int =
  # `nanosleep` lowers to `i32.atomic.wait` on Temen, which transparently parks the fiber
  # (`FiberParked = 3`) and wakes it without coloring `slowAdd`!
  var ts = Timespec(tv_sec: Time(0), tv_nsec: 1_000_000) # 1 ms
  var rem = Timespec(tv_sec: Time(0), tv_nsec: 0)
  discard nanosleep(ts, rem)
  result = a + b

proc emitEven(n: int) =
  # Proves true stackful yielding from a nested uncolored helper proc!
  yieldItem(n * 2)

proc countEvens() {.nimcall.} =
  for i in 1 .. 4:
    emitEven(i)

proc main() =
  # 1. Cooperative interleaving via `spawn` plugin + deep uncolored suspension
  var a = spawn compute("A", 1, 3)
  var b = spawn compute("B", 2, 3)
  while not a.done or not b.done:
    if not a.done: discard tryStep(a)
    if not b.done: discard tryStep(b)
  let ra = try: await(a) except ErrorCode: -1
  let rb = try: await(b) except ErrorCode: -1

  # 2. ARC string args + string return
  var g = spawn greet("Hello", "Temen")
  let msg = try: await(g) except ErrorCode: "err"

  # 3. ErrorCode propagation from inside a fiber back to caller's `await`
  var bad = spawn mayFail(-5)
  var caught = "none"
  try:
    discard await(bad)
  except ErrorCode as e:
    if e == ValueError:
      caught = "ValueError"
    else:
      caught = "other"

  # 4. Typed stackful Generator[int] with `for x in gen:`
  var gen = newGenerator[int](countEvens)
  var gsum = 0
  try:
    for v in gen:
      gsum += v
  except ErrorCode:
    gsum = -1

  # 5. Blocking wait inside a fiber -> FiberParked (3) -> wake via `await` + ready queue check
  let notifyRc = vmFiberNotify(-1'i32)
  var p = spawn slowAdd(19, 23)
  let firstStatus = tryStep(p)
  let parkedSum = try: await(p) except ErrorCode: -1
  let emptyPop = vmFiberReadyPop()

  var traceStr = ""
  for i in 0 ..< trace.len:
    if i > 0: traceStr.add ","
    traceStr.add trace[i]

  echo "interleave=", traceStr
  echo "results=", ra, ",", rb
  echo "msg=", msg
  echo "caught=", caught
  echo "gen=", gsum
  echo "parked=", firstStatus, ",", parkedSum
  echo "notify=", notifyRc, ",", emptyPop

main()
