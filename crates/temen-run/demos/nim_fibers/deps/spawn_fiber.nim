## Template plugin backing `temen_fibers.spawn(call)`.
##
## Transforms any typed call expression `spawn fn(arg0, arg1, ...)` into:
##   block:
##     let spawnA0 = arg0
##     ...
##     type SpawnEnv = object
##       f0: typeof(spawnA0)
##       ...
##       res: typeof(fn(spawnA0, ...))
##       err: ErrorCode
##     proc spawnTramp(raw: int64): int64 {.nimcall.} =
##       let env = cast[ptr SpawnEnv](raw)
##       try:
##         env.res = fn(move(env.f0), ...)
##       except ErrorCode as e:
##         env.err = e
##       result = 0'i64
##     let env = cast[ptr SpawnEnv](alloc0(sizeof(SpawnEnv)))
##     env.f0 = spawnA0
##     ...
##     initTask[typeof(env.res)](spawnTramp, cast[pointer](env),
##       addr env.res, addr env.err, freeEnv[SpawnEnv])
##
## Passing `move(env.f_i)` into `fn` both moves ARC values (`string`/`seq`/objects) into the
## fiber without copying AND lets Nimony's typechecker reject `var`/`out` parameters at compile
## time (a spawned fiber must not hold a pointer into a caller's stack frame).

import plugins

proc unwrapCall(n: NifCursor): NifCursor =
  result = n
  while result.kind == TagLit and result.stmtKind == StmtsS:
    result = firstChild(result)

proc hasHiddenAddr(n: NifCursor): bool =
  if n.kind == TagLit and n.exprKind == HaddrX:
    return true
  if n.kind == TagLit:
    var c = firstChild(n)
    while c.hasMore:
      if hasHiddenAddr(c): return true
      skip c
  false

proc addDot(b: var NifBuilder; obj, field: string; info: LineInfo) =
  b.openTree("dot", info)
  b.addIdent(obj)
  b.addIdent(field)
  b.closeTree()

proc transform(input: NifCursor): NifBuilder =
  let rawArg = callArgs(input)
  let callNode = unwrapCall(rawArg)
  let info = callNode.info
  if callNode.kind != TagLit or callNode.exprKind != CallX:
    return errorTree("`spawn` expects a procedure call expression, e.g. `spawn foo(a, b)`", callNode)

  var c = firstChild(callNode)
  if not c.hasMore:
    return errorTree("`spawn` call is missing callee", callNode)
  let fnCursor = c
  skip c

  var argCursors: seq[NifCursor] = @[]
  while c.hasMore:
    if hasHiddenAddr(c):
      return errorTree(
        "`spawn` cannot pass a `var`/`out` reference into a fiber; pass by value or `sink` instead",
        c
      )
    argCursors.add c
    skip c

  result = createTree()
  result.openTree("block", info)
  result.addEmptyNode(info)
  result.openTree("stmts", info)

  # 1. Evaluate each argument once in caller order: `let spawnA<i> = <arg_i>`
  for i in 0 ..< argCursors.len:
    let aName = "spawnA" & $i
    result.openTree("let", info)
    result.addIdent(aName)
    result.addEmptyNode3(info)
    var ac = argCursors[i]
    result.takeTree ac
    result.closeTree()

  # 2. Local environment object type holding args, result slot, and raised ErrorCode.
  result.openTree("type", info)
  result.addIdent("SpawnEnv")
  result.addEmptyNode3(info)
  result.openTree("object", info)
  result.addEmptyNode(info)
  for i in 0 ..< argCursors.len:
    let fName = "f" & $i
    let aName = "spawnA" & $i
    result.openTree("fld", info)
    result.addIdent(fName)
    result.addEmptyNode2(info)
    result.openTree("call", info)
    result.addIdent("typeof")
    result.addIdent(aName)
    result.closeTree()
    result.addEmptyNode(info)
    result.closeTree()

  # res: typeof(fn(spawnA0, ...))
  result.openTree("fld", info)
  result.addIdent("res")
  result.addEmptyNode2(info)
  result.openTree("call", info)
  result.addIdent("typeof")
  result.openTree("call", info)
  var fnForType = fnCursor
  result.takeTree fnForType
  for i in 0 ..< argCursors.len:
    result.addIdent("spawnA" & $i)
  result.closeTree()
  result.closeTree()
  result.addEmptyNode(info)
  result.closeTree()

  # err: ErrorCode
  result.openTree("fld", info)
  result.addIdent("err")
  result.addEmptyNode2(info)
  result.addIdent("ErrorCode")
  result.addEmptyNode(info)
  result.closeTree()
  result.closeTree() # object
  result.closeTree() # type

  # 3. Trampoline matching `FiberEntry` (`proc (raw: int64): int64 {.nimcall.}`):
  result.openTree("proc", info)
  result.addIdent("spawnTramp")
  result.addEmptyNode3(info)
  result.openTree("params", info)
  result.openTree("param", info)
  result.addIdent("raw")
  result.addEmptyNode2(info)
  result.addIdent("int64")
  result.addEmptyNode(info)
  result.closeTree()
  result.closeTree() # params
  result.addIdent("int64") # return type
  result.openTree("pragmas", info)
  result.addIdent("nimcall")
  result.closeTree()
  result.addEmptyNode(info) # effects
  result.openTree("stmts", info)
  # let env = cast[ptr SpawnEnv](raw)
  result.openTree("let", info)
  result.addIdent("env")
  result.addEmptyNode3(info)
  result.openTree("cast", info)
  result.openTree("ptr", info)
  result.addIdent("SpawnEnv")
  result.closeTree()
  result.addIdent("raw")
  result.closeTree()
  result.closeTree()
  # try: env.res = fn(move(env.f0), ...) except ErrorCode as e: env.err = e
  result.openTree("try", info)
  result.openTree("stmts", info)
  result.openTree("asgn", info)
  result.addDot("env", "res", info)
  result.openTree("call", info)
  var fnForCall = fnCursor
  result.takeTree fnForCall
  for i in 0 ..< argCursors.len:
    result.openTree("call", info)
    result.addIdent("move")
    result.addDot("env", "f" & $i, info)
    result.closeTree()
  result.closeTree() # call fn
  result.closeTree() # asgn
  result.closeTree() # try stmts
  result.openTree("except", info)
  result.openTree("infix", info)
  result.addIdent("as")
  result.addIdent("ErrorCode")
  result.addIdent("e")
  result.closeTree()
  result.openTree("stmts", info)
  result.openTree("asgn", info)
  result.addDot("env", "err", info)
  result.addIdent("e")
  result.closeTree()
  result.closeTree() # except stmts
  result.closeTree() # except
  result.closeTree() # try
  # result = 0'i64
  result.openTree("asgn", info)
  result.addIdent("result")
  result.openTree("suf", info)
  result.addIntLit(0)
  result.addStrLit("i64")
  result.closeTree()
  result.closeTree()
  result.closeTree() # proc stmts
  result.closeTree() # proc

  # 4. Allocate and populate env:
  result.openTree("let", info)
  result.addIdent("env")
  result.addEmptyNode3(info)
  result.openTree("cast", info)
  result.openTree("ptr", info)
  result.addIdent("SpawnEnv")
  result.closeTree()
  result.openTree("call", info)
  result.addIdent("alloc0OrTrap")
  result.openTree("call", info)
  result.addIdent("sizeof")
  result.addIdent("SpawnEnv")
  result.closeTree()
  result.closeTree()
  result.closeTree()
  result.closeTree()

  for i in 0 ..< argCursors.len:
    result.openTree("asgn", info)
    result.addDot("env", "f" & $i, info)
    result.addIdent("spawnA" & $i)
    result.closeTree()

  # 5. initTask[typeof(env.res)](spawnTramp, cast[pointer](env), addr env.res, addr env.err, freeEnv[SpawnEnv])
  result.openTree("call", info)
  result.openTree("at", info)
  result.addIdent("initTask")
  result.openTree("call", info)
  result.addIdent("typeof")
  result.addDot("env", "res", info)
  result.closeTree()
  result.closeTree() # at
  result.addIdent("spawnTramp")
  result.openTree("cast", info)
  result.addIdent("pointer")
  result.addIdent("env")
  result.closeTree()
  result.openTree("cmd", info)
  result.addIdent("addr")
  result.addDot("env", "res", info)
  result.closeTree()
  result.openTree("cmd", info)
  result.addIdent("addr")
  result.addDot("env", "err", info)
  result.closeTree()
  result.openTree("at", info)
  result.addIdent("freeEnv")
  result.addIdent("SpawnEnv")
  result.closeTree()
  result.closeTree() # call initTask

  result.closeTree() # stmts
  result.closeTree() # block

var inp = loadPluginInput()
saveTree transform(inp)
