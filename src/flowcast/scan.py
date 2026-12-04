"""Static scan: Python source -> workflow spec.

Walks the AST of an entry function, inlines the functions it calls (by name,
across the scanned files), and emits the same spec the rest of flowcast reads:

  LLM SDK call            -> llm step (model, prompt tokens counted from the template)
  requests/httpx/...      -> tool step
  for / while / comprehension -> loop (exact count for range(3) or a literal list)
  if / else               -> branch
  asyncio.gather(...)     -> parallel
  retry loop / decorator  -> `retries` on the step

Code can't tell you output length, latency, failure rate, how often a branch is
taken or how many times a data-dependent loop runs. Those get placeholder
values and are listed in each step's `estimated` field until `flowcast
calibrate` replaces them with numbers measured from real traces.
"""
from __future__ import annotations

import ast
import os
import string
from dataclasses import dataclass, field
from typing import Optional

LLM_CHAINS = [
    ("chat", "completions", "create"), ("messages", "create"), ("messages", "stream"),
    ("responses", "create"), ("completions", "create"),
    ("generate_content",), ("generate_content_async",),
]
HTTP_ROOTS = {"requests", "httpx", "aiohttp", "urllib", "urllib3"}
HANDOFF = {"to_thread", "submit", "run_in_executor", "map", "create_task", "ensure_future"}
PROMPT_KWARGS = ("messages", "prompt", "contents", "input", "system", "instructions")
DEFAULT_OUTPUT_TOKENS = 300
DEFAULT_TOOL_MS = 300
DEFAULT_LOOP = {"min": 1, "max": 5}
DEFAULT_FAILURE_RATE = 0.05
GUESS_WIDTH = 3  # copies of the element when gather() fans out over a data-dependent list
MAX_DEPTH = 8

_encoder = None


def count_tokens(text: str) -> int:
    """tiktoken if installed (and its vocabulary is available), else ~4 chars per token."""
    global _encoder
    if _encoder is None:
        try:
            import tiktoken
            _encoder = tiktoken.get_encoding("o200k_base").encode
        except Exception:
            _encoder = False
    if _encoder:
        return len(_encoder(text))
    return -(-len(text) // 4)


class ScanError(ValueError):
    pass


@dataclass
class Func:
    name: str
    node: ast.AST
    module: "Module"
    retries: int = 0  # from a @retry / @backoff decorator


@dataclass
class Module:
    path: str
    tree: ast.Module
    consts: dict = field(default_factory=dict)  # module-level NAME = <expr>


@dataclass
class Ctx:
    func: Func
    locals: dict
    retries: int
    depth: int
    stack: tuple


def _chain(node: ast.AST, through_calls: bool = False) -> list[str]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif through_calls and isinstance(node, ast.Call):  # get_client().chat.completions.create
        parts.extend(reversed(_chain(node.func, True)))
    return list(reversed(parts))


def _is_llm(chain: list[str]) -> bool:
    chain = ["create" if c == "acreate" else c for c in chain]
    if chain[:1] == ["litellm"] and chain[-1] in ("completion", "acompletion"):
        return True
    return any(tuple(chain[-len(s):]) == s for s in LLM_CHAINS)


def _is_tool(chain: list[str]) -> bool:
    if not chain:
        return False
    if chain[0] in HTTP_ROOTS and len(chain) > 1:
        return True
    return chain[0] == "subprocess" or chain[-1] == "execute"


def _retries_from_decorators(fn: ast.AST) -> int:
    """tenacity `stop_after_attempt(n)` / backoff `max_tries=n` -> n - 1 retries."""
    best = 0
    for dec in getattr(fn, "decorator_list", []):
        if not isinstance(dec, ast.Call):
            continue
        name = (_chain(dec.func) or [""])[-1]
        if name not in ("retry", "on_exception", "on_predicate"):
            continue
        for sub in ast.walk(dec):
            if isinstance(sub, ast.Call) and (_chain(sub.func) or [""])[-1] == "stop_after_attempt" and sub.args:
                a = sub.args[0]
                if isinstance(a, ast.Constant) and isinstance(a.value, int):
                    best = max(best, a.value - 1)
        for kw in dec.keywords:
            if kw.arg == "max_tries" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                best = max(best, kw.value.value - 1)
    return best


def load_modules(path: str) -> list[Module]:
    files = []
    if os.path.isdir(path):
        for root, dirs, names in os.walk(path):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("venv", "node_modules", "__pycache__", "site-packages")]
            files += [os.path.join(root, n) for n in sorted(names) if n.endswith(".py")]
    else:
        files = [path]
    mods = []
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=f)
        except SyntaxError as e:
            raise ScanError(f"{f}: {e}") from e
        consts = {}
        for st in tree.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                consts.setdefault(st.targets[0].id, st.value)
        mods.append(Module(f, tree, consts))
    if not mods:
        raise ScanError(f"no Python files found under {path}")
    return mods


class Scanner:
    def __init__(self, modules: list[Module]):
        self.funcs: dict[str, list[Func]] = {}
        for m in modules:
            for node in ast.walk(m.tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.funcs.setdefault(node.name, []).append(Func(node.name, node, m, _retries_from_decorators(node)))
        self.notes: list[str] = []
        self._memo: dict[int, list[dict]] = {}

    # ---------- entry points ----------

    def roots(self) -> list[Func]:
        """Functions with calls to forecast that no other function references."""
        referenced = set()
        for fs in self.funcs.values():
            for f in fs:
                for n in ast.walk(f.node):
                    if isinstance(n, ast.Name) and n.id != f.name:
                        referenced.add(n.id)
                    elif isinstance(n, ast.Attribute) and n.attr != f.name:
                        referenced.add(n.attr)
        return [f for fs in self.funcs.values() for f in fs
                if f.name not in referenced and self._steps_of(f, 0, ())]

    def scan(self, name: Optional[str] = None) -> dict:
        if name:
            fs = self.funcs.get(name)
            if not fs:
                raise ScanError(f"no function named '{name}'")
            entry = fs[0]
        else:
            roots = self.roots()
            if not roots:
                raise ScanError("found no LLM or tool calls to forecast")
            if len(roots) > 1:
                names = ", ".join(sorted(f.name for f in roots))
                raise ScanError(f"several entry points found ({names}); pick one with --function")
            entry = roots[0]
        steps = self._steps_of(entry, 0, ())
        if not steps:
            raise ScanError(f"'{entry.name}' makes no LLM or tool calls")
        return {"name": entry.name, "steps": steps}

    # ---------- functions ----------

    def _steps_of(self, f: Func, depth: int, stack: tuple, retries: int = 0) -> list[dict]:
        key = (id(f.node), retries)
        if depth == 0 and key in self._memo:
            return self._memo[key]
        if id(f.node) in stack:
            self.notes.append(f"{f.name}: recursion is not unrolled; the recursive call is ignored")
            return []
        if depth > MAX_DEPTH:
            self.notes.append(f"{f.name}: call chain deeper than {MAX_DEPTH}; not followed")
            return []
        locs = {}
        for n in ast.walk(f.node):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                locs.setdefault(n.targets[0].id, n.value)
        ctx = Ctx(f, locs, max(retries, f.retries), depth, stack + (id(f.node),))
        steps = self._stmts(f.node.body, ctx)
        if depth == 0:
            self._memo[key] = steps
        return steps

    # ---------- statements ----------

    def _stmts(self, stmts: list[ast.stmt], ctx: Ctx) -> list[dict]:
        out: list[dict] = []
        for i, st in enumerate(stmts):
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.If):
                out += self._expr(st.test, ctx)
                if not st.orelse and st.body and isinstance(st.body[-1], (ast.Return, ast.Raise)):
                    # `if c: return ...` -- the rest of the block only runs when c is false
                    a, rest = self._stmts(st.body, ctx), self._stmts(stmts[i + 1:], ctx)
                    return out + (self._options(st.lineno, ctx, [self._seq(a), self._seq(rest)]) if a else rest)
                out += self._branch(st, ctx)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                out += self._expr(st.iter, ctx)
                out += self._for(st, ctx)
            elif isinstance(st, ast.While):
                body = self._stmts(st.body, ctx)
                if body:
                    out.append(self._loop(body, None, ["iterations"]))
            elif isinstance(st, ast.Try):
                out += self._stmts(st.body, ctx) + self._stmts(st.orelse, ctx) + self._stmts(st.finalbody, ctx)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    out += self._expr(item.context_expr, ctx)
                out += self._stmts(st.body, ctx)
            elif hasattr(ast, "Match") and isinstance(st, ast.Match):
                opts = [self._seq(self._stmts(c.body, ctx)) for c in st.cases]
                out += self._options(st.lineno, ctx, opts)
            else:
                for field_name in ("value", "test", "exc"):
                    v = getattr(st, field_name, None)
                    if isinstance(v, ast.AST):
                        out += self._expr(v, ctx)
        return out

    def _branch(self, st: ast.If, ctx: Ctx) -> list[dict]:
        a, b = self._stmts(st.body, ctx), self._stmts(st.orelse, ctx)
        if not a and not b:
            return []
        return self._options(st.lineno, ctx, [self._seq(a), self._seq(b)])

    def _options(self, line: int, ctx: Ctx, opts: list[Optional[dict]]) -> list[dict]:
        if not any(opts):
            return []
        p = 1 / len(opts)
        built = []
        for i, o in enumerate(opts):
            o = o or {"type": "tool", "name": f"skip@L{line}.{i}", "latency_ms": 0}
            built.append({"p": round(p, 6), **o})
        built[-1]["p"] = round(1 - sum(b["p"] for b in built[:-1]), 6)
        return [{"type": "branch", "options": built, "estimated": ["p"]}]

    def _for(self, st: ast.For, ctx: Ctx) -> list[dict]:
        n = self._count(st.iter, ctx)
        retry = self._retry_loop(st, n)
        if retry is not None:
            inner = Ctx(ctx.func, ctx.locals, max(ctx.retries, retry), ctx.depth, ctx.stack)
            return self._stmts(st.body[0].body, inner)
        body = self._stmts(st.body, ctx)
        if not body:
            return []
        if n is not None and self._has_break(st.body):
            # exits early, so the literal count is a ceiling
            loop = self._loop(body, None, ["iterations"])
            loop["iterations"] = {"min": min(1, n), "max": n}
            return [loop]
        return [self._loop(body, n, [] if n is not None else ["iterations"])]

    @staticmethod
    def _has_break(body: list[ast.stmt]) -> bool:
        todo = list(body)
        while todo:
            x = todo.pop()
            if isinstance(x, ast.Break):
                return True
            if not isinstance(x, (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef, ast.AsyncFunctionDef)):
                todo += [c for c in ast.iter_child_nodes(x) if isinstance(c, ast.stmt)]
        return False

    @staticmethod
    def _retry_loop(st: ast.For, n: Optional[int]) -> Optional[int]:
        """`for _ in range(N): try: ...; break/return except ...` is a retry, not N sequential calls."""
        if n is None or n < 2 or len(st.body) != 1 or not isinstance(st.body[0], ast.Try):
            return None
        body = ast.Module(body=st.body[0].body, type_ignores=[])
        exits = any(isinstance(x, (ast.Break, ast.Return)) for x in ast.walk(body))
        return n - 1 if exits else None

    def _count(self, it: ast.AST, ctx: Ctx) -> Optional[int]:
        if isinstance(it, ast.Name):
            it = ctx.locals.get(it.id, ctx.func.module.consts.get(it.id, it))
        if isinstance(it, (ast.List, ast.Tuple, ast.Set)):
            return len(it.elts)
        if isinstance(it, ast.Call) and _chain(it.func) == ["range"]:
            vals = [a.value if isinstance(a, ast.Constant) and isinstance(a.value, int) else None for a in it.args]
            if None not in vals and vals:
                lo, hi = (0, vals[0]) if len(vals) == 1 else (vals[0], vals[1])
                return max(0, hi - lo)
        return None

    @staticmethod
    def _loop(body: list[dict], n: Optional[int], estimated: list[str]) -> dict:
        d = {"type": "loop", "iterations": n if n is not None else dict(DEFAULT_LOOP), "steps": body}
        if estimated:
            d["estimated"] = estimated
        return d

    @staticmethod
    def _seq(steps: list[dict]) -> Optional[dict]:
        if not steps:
            return None
        return steps[0] if len(steps) == 1 else {"type": "sequence", "steps": steps}

    # ---------- expressions ----------

    def _expr(self, e: ast.AST, ctx: Ctx) -> list[dict]:
        out: list[dict] = []

        def visit(n: ast.AST) -> None:
            if isinstance(n, ast.Call):
                chain = _chain(n.func)
                if chain and chain[-1] == "gather":
                    out.extend(self._gather(n, ctx))
                    return
                if isinstance(n.func, ast.Attribute):
                    visit(n.func.value)
                for a in n.args:
                    visit(a)
                for k in n.keywords:
                    visit(k.value)
                out.extend(self._call(n, chain, ctx))
            elif isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                elt = [n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt]
                sub = [s for x in elt for s in self._expr(x, ctx)]
                if sub:
                    cnt = self._count(n.generators[0].iter, ctx)
                    out.append(self._loop(sub, cnt, [] if cnt is not None else ["iterations"]))
            elif isinstance(n, ast.IfExp):
                visit(n.test)
                a, b = self._expr(n.body, ctx), self._expr(n.orelse, ctx)
                if a or b:
                    out.extend(self._options(n.lineno, ctx, [self._seq(a), self._seq(b)]))
            elif isinstance(n, ast.Lambda):
                return
            else:
                for c in ast.iter_child_nodes(n):
                    visit(c)

        visit(e)
        return out

    def _gather(self, n: ast.Call, ctx: Ctx) -> list[dict]:
        kids = []
        for a in n.args:
            if isinstance(a, ast.Starred):
                inner = a.value
                sub = self._expr(inner, ctx)
                # *[f(x) for x in xs] became a loop; fan it out instead
                if len(sub) == 1 and sub[0]["type"] == "loop":
                    cnt = sub[0]["iterations"]
                    width = cnt if isinstance(cnt, int) else GUESS_WIDTH
                    body = sub[0]["steps"]
                    kids += [self._seq(body)] * width
                    if not isinstance(cnt, int):
                        self.notes.append(f"{ctx.func.name}: gather over a data-dependent list; assumed {GUESS_WIDTH} parallel calls")
                    continue
                kids += [self._seq(sub)] if sub else []
            else:
                s = self._seq(self._expr(a, ctx))
                if s:
                    kids.append(s)
        if not kids:
            return []
        if len(kids) == 1:
            return [kids[0]]
        return [{"type": "parallel", "steps": kids}]

    def _call(self, n: ast.Call, chain: list[str], ctx: Ctx) -> list[dict]:
        if _is_llm(_chain(n.func, True)):
            return [self._llm(n, ctx)]
        if self._pure(n.func) and _is_tool(chain):
            step = {"type": "tool", "name": f"{ctx.func.name}@L{n.lineno}", "latency_ms": DEFAULT_TOOL_MS, "estimated": ["latency_ms"]}
            self._apply_retries(step, ctx)
            return [step]
        target = self._resolve(n, chain, ctx)
        if target is None and chain and chain[-1] in HANDOFF and n.args:
            # asyncio.to_thread(fn, ...), executor.submit(fn, ...): fn runs, though it isn't called here
            fn = n.args[-1] if chain[-1] == "map" else n.args[0]
            target = self._resolve(fn, _chain(fn), ctx)
        if target is not None:
            return [self._copy(s) for s in self._steps_of(target, ctx.depth + 1, ctx.stack, ctx.retries)]
        return []

    @staticmethod
    def _pure(node: ast.AST) -> bool:
        while isinstance(node, ast.Attribute):
            node = node.value
        return isinstance(node, ast.Name)

    def _resolve(self, n: ast.Call, chain: list[str], ctx: Ctx) -> Optional[Func]:
        if not chain or not self._pure(n.func if isinstance(n, ast.Call) else n):
            return None
        if len(chain) == 1 or chain[0] in ("self", "cls"):
            cands = self.funcs.get(chain[-1])
            if not cands:
                return None
            same = [f for f in cands if f.module is ctx.func.module]
            if len(cands) > 1 and len(same) != 1:
                self.notes.append(f"{chain[-1]}() is defined {len(cands)} times; followed the first")
            return (same or cands)[0]
        return None

    @staticmethod
    def _copy(step: dict) -> dict:
        import copy
        return copy.deepcopy(step)

    @staticmethod
    def _apply_retries(step: dict, ctx: Ctx) -> None:
        if ctx.retries:
            step["retries"] = max(step.get("retries", 0), ctx.retries)
            step.setdefault("failure_rate", DEFAULT_FAILURE_RATE)
            est = step.setdefault("estimated", [])
            if "failure_rate" not in est:
                est.append("failure_rate")

    # ---------- LLM calls ----------

    def _llm(self, n: ast.Call, ctx: Ctx) -> dict:
        name = f"{ctx.func.name}@L{n.lineno}"
        kw = {k.arg: k.value for k in n.keywords if k.arg}
        est = []

        model, dyn = self._text(kw["model"], ctx) if "model" in kw else ("", 1)
        if not model or dyn:
            self.notes.append(f"{name}: model is not a literal; set it by hand (and add it to your prices file if needed)")
            model = "UNKNOWN"

        text, dynamic, found = "", 0, False
        for key in PROMPT_KWARGS:
            if key in kw:
                found = True
                t, d = self._text(kw[key], ctx)
                text, dynamic = text + "\n" + t, dynamic + d
        if n.args and not found:
            t, d = self._text(n.args[0], ctx)
            text, dynamic, found = t, d, True
        tin = count_tokens(text) if text.strip() else 0
        if dynamic or not found:
            est.append("input_tokens")
            self.notes.append(
                f"{name}: prompt has {dynamic or 'unknown'} dynamic part(s); input_tokens ({tin}) counts only the template text, so it is a floor"
            )
        if not tin:
            tin = 500

        cap = None
        for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            if key in kw and isinstance(kw[key], ast.Constant) and isinstance(kw[key].value, int):
                cap = kw[key].value
        est.append("output_tokens")
        step = {
            "type": "llm", "name": name, "model": model,
            "input_tokens": tin, "output_tokens": cap or DEFAULT_OUTPUT_TOKENS,
        }
        if cap:
            self.notes.append(f"{name}: output_tokens set to max_tokens ({cap}), a ceiling rather than a typical length")
        step["estimated"] = est
        self._apply_retries(step, ctx)
        return step

    def _text(self, e: ast.AST, ctx: Ctx, depth: int = 0) -> tuple[str, int]:
        """Best-effort string value of an expression -> (text, number of unresolved dynamic parts)."""
        if depth > 6:
            return "", 1
        t = lambda x: self._text(x, ctx, depth + 1)  # noqa: E731
        if isinstance(e, ast.Constant):
            return (e.value, 0) if isinstance(e.value, str) else ("", 0)
        if isinstance(e, ast.JoinedStr):
            s, d = "", 0
            for v in e.values:
                if isinstance(v, ast.Constant):
                    s += str(v.value)
                else:
                    ts, td = t(v.value) if isinstance(v, ast.FormattedValue) else ("", 1)
                    s, d = s + ts, d + (td if td else (0 if ts else 1))
            return s, d
        if isinstance(e, ast.Name):
            v = ctx.locals.get(e.id, ctx.func.module.consts.get(e.id))
            return t(v) if v is not None else ("", 1)
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Add, ast.Mod)):
            a, da = t(e.left)
            if isinstance(e.op, ast.Mod):
                return a, da + 1
            b, db = t(e.right)
            return a + b, da + db
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "format":
            s, d = t(e.func.value)
            fields = sum(1 for _, f, _, _ in string.Formatter().parse(s) if f is not None) if s else 0
            return s, d + fields
        if isinstance(e, (ast.List, ast.Tuple)):
            s, d = "", 0
            for x in e.elts:
                ts, td = t(x)
                s, d = s + "\n" + ts, d + td
            return s, d
        if isinstance(e, ast.Dict):
            s, d = "", 0
            for k, v in zip(e.keys, e.values):
                if isinstance(k, ast.Constant) and k.value in ("content", "text", "parts"):
                    ts, td = t(v)
                    s, d = s + "\n" + ts, d + td
            return s, d
        return "", 1


def scan(path: str, function: Optional[str] = None) -> tuple[dict, list[str]]:
    """Return (spec dict, notes) for the workflow rooted at `function` (auto-detected if omitted)."""
    sc = Scanner(load_modules(path))
    spec = sc.scan(function)
    return spec, list(dict.fromkeys(sc.notes))
