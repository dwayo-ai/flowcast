"""Record real runs as JSONL spans for `flowcast calibrate`.

    from flowcast import trace
    trace.patch_sdks()                  # auto-record every openai / anthropic call

    with trace.run():                   # one workflow run
        answer = await handle(msg)

Spans land in $FLOWCAST_TRACE (default flowcast-trace.jsonl). Each is one line:

    {"run_id", "name", "type": "llm"|"tool", "model", "input_tokens",
     "output_tokens", "latency_ms", "error", "attempt"}

`patch_sdks` names a span `<function>@L<line>` after the code that made the
call, the same names `flowcast scan` gives its steps. For anything else
(a tool, a different SDK) wrap it yourself:

    with trace.span("crm-lookup", type="tool"): ...
    @trace.traced("rerank", type="llm", model="gpt-4o-mini")
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import json
import os
import sys
import threading
import time
import uuid
from typing import Any, Optional

_run_id: contextvars.ContextVar = contextvars.ContextVar("flowcast_run", default=None)
_lock = threading.Lock()
_path: Optional[str] = None


def configure(path: str) -> None:
    global _path
    _path = path


def _out() -> str:
    return _path or os.environ.get("FLOWCAST_TRACE", "flowcast-trace.jsonl")


def _write(rec: dict) -> None:
    line = json.dumps({k: v for k, v in rec.items() if v is not None})
    with _lock, open(_out(), "a", encoding="utf-8") as f:
        f.write(line + "\n")


@contextlib.contextmanager
def run(run_id: Optional[str] = None):
    """Group the spans made inside this block into one workflow run."""
    token = _run_id.set(run_id or uuid.uuid4().hex)
    try:
        yield _run_id.get()
    finally:
        _run_id.reset(token)


def usage_from(resp: Any) -> tuple[Optional[int], Optional[int]]:
    """(input_tokens, output_tokens) from an OpenAI / Anthropic / dict-shaped response."""
    u = resp.get("usage") if isinstance(resp, dict) else getattr(resp, "usage", None)
    if u is None:
        return None, None

    def pick(*keys):
        for k in keys:
            v = u.get(k) if isinstance(u, dict) else getattr(u, k, None)
            if isinstance(v, (int, float)):
                return int(v)
        return None

    return pick("input_tokens", "prompt_tokens"), pick("output_tokens", "completion_tokens")


class Span:
    def __init__(self, name: str, type: str, model: Optional[str], attempt: int):
        self.rec = {"run_id": _run_id.get(), "name": name, "type": type, "model": model, "attempt": attempt}

    def set(self, **fields) -> None:
        self.rec.update(fields)

    def usage(self, resp: Any) -> None:
        tin, tout = usage_from(resp)
        self.set(input_tokens=tin, output_tokens=tout)


@contextlib.contextmanager
def span(name: str, type: str = "llm", model: Optional[str] = None, attempt: int = 1):
    """Time a block and write one span. Mark retries with attempt=2, 3, ...; an exception marks the span failed."""
    sp = Span(name, type, model, attempt)
    t0 = time.perf_counter()
    try:
        yield sp
        sp.rec["error"] = False
    except BaseException:
        sp.rec["error"] = True
        raise
    finally:
        sp.rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        _write(sp.rec)


def traced(name: Optional[str] = None, type: str = "llm", model: Optional[str] = None):
    """Decorator form of `span`; token usage is read from the return value when it has any."""
    def deco(fn):
        label = name or fn.__name__
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*a, **k):
                with span(label, type, model) as sp:
                    out = await fn(*a, **k)
                    sp.usage(out)
                    return out
            return awrapper

        @functools.wraps(fn)
        def wrapper(*a, **k):
            with span(label, type, model) as sp:
                out = fn(*a, **k)
                sp.usage(out)
                return out
        return wrapper
    return deco


_LIBS = ("flowcast.trace", "requests", "httpx", "urllib3", "openai", "anthropic")


def _caller_name() -> str:
    """`function@Lline` of the user code that made the call, skipping this module and the HTTP/SDK libraries."""
    f = sys._getframe(2)  # skip this function and the wrapper
    while f.f_back is not None and any((f.f_globals.get("__name__") or "").split(".")[0] == m.split(".")[0] for m in _LIBS):
        f = f.f_back
    return f"{f.f_code.co_name}@L{f.f_lineno}"


def _record(sp: Span, kind: str, resp: Any) -> None:
    if kind == "llm":
        sp.usage(resp)
    elif getattr(resp, "status_code", 0) >= 500:  # an HTTP error response is a failed attempt, not an exception
        sp.set(error=True)


def _wrap(orig, is_async: bool, kind: str):
    if is_async:
        @functools.wraps(orig)
        async def awrapper(self, *a, **k):
            name = _caller_name()
            with span(name, kind, k.get("model") if kind == "llm" else None) as sp:
                resp = await orig(self, *a, **k)
                _record(sp, kind, resp)
                return resp
        return awrapper

    @functools.wraps(orig)
    def wrapper(self, *a, **k):
        name = _caller_name()
        with span(name, kind, k.get("model") if kind == "llm" else None) as sp:
            resp = orig(self, *a, **k)
            _record(sp, kind, resp)
            return resp
    return wrapper


def patch_class(cls: type, method: str = "create", is_async: Optional[bool] = None, kind: str = "llm") -> None:
    """Record every call of cls.<method> as a span of type `kind` (idempotent)."""
    orig = getattr(cls, method)
    if getattr(orig, "_flowcast", False):
        return
    # SDK decorators can hide that `create` is a coroutine function, so callers may say so.
    new = _wrap(orig, inspect.iscoroutinefunction(orig) if is_async is None else is_async, kind)
    new._flowcast = True
    setattr(cls, method, new)


def _patch_all(targets: list, kind: str) -> list[str]:
    done = []
    for mod, classes, method in targets:
        try:
            m = __import__(mod, fromlist=list(classes))
        except Exception:
            continue
        for c in classes:
            if hasattr(m, c):
                patch_class(getattr(m, c), method, is_async=c.startswith("Async"), kind=kind)
                done.append(f"{mod}.{c}")
    return done


def patch_sdks() -> list[str]:
    """Record every openai / anthropic call (whichever is installed). Returns what it patched.

    Streaming calls (stream=True) are timed but carry no token counts, so calibrate skips their tokens.
    """
    return _patch_all([
        ("openai.resources.chat.completions", ("Completions", "AsyncCompletions"), "create"),
        ("anthropic.resources.messages", ("Messages", "AsyncMessages"), "create"),
    ], "llm")


def patch_http() -> list[str]:
    """Record every requests / httpx call as a tool span, named after the calling code."""
    return _patch_all([
        ("requests.sessions", ("Session",), "request"),
        ("httpx", ("Client", "AsyncClient"), "request"),
    ], "tool")


def patch() -> list[str]:
    return patch_sdks() + patch_http()
