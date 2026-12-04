import asyncio
import json

import pytest

from flowcast import trace


@pytest.fixture
def out(tmp_path):
    p = tmp_path / "t.jsonl"
    trace.configure(str(p))
    yield p
    trace.configure(None)


def read(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


class Usage:
    prompt_tokens, completion_tokens = 11, 4


class Resp:
    usage = Usage()


def test_span_records_timing_error_and_run_id(out):
    with trace.run("r1"):
        with trace.span("a", type="tool"):
            pass
        with pytest.raises(RuntimeError):
            with trace.span("b", type="tool", attempt=2):
                raise RuntimeError
    a, b = read(out)
    assert a["run_id"] == b["run_id"] == "r1" and a["error"] is False and a["latency_ms"] >= 0
    assert b["error"] is True and b["attempt"] == 2


def test_usage_from_openai_anthropic_and_dict_shapes():
    class A:
        class usage:
            input_tokens, output_tokens = 5, 6
    assert trace.usage_from(Resp()) == (11, 4)
    assert trace.usage_from(A()) == (5, 6)
    assert trace.usage_from({"usage": {"prompt_tokens": 1, "completion_tokens": 2}}) == (1, 2)
    assert trace.usage_from(object()) == (None, None)


def test_traced_decorator_sync_and_async(out):
    @trace.traced("s", model="m")
    def f():
        return Resp()

    @trace.traced("c", model="m")
    async def g():
        return Resp()

    f()
    asyncio.run(g())
    s, c = read(out)
    assert (s["name"], s["input_tokens"], s["output_tokens"], s["model"]) == ("s", 11, 4, "m")
    assert c["name"] == "c" and c["input_tokens"] == 11


def test_patch_class_names_spans_after_the_calling_code(out):
    class Sync:
        def create(self, **kw):
            return Resp()

    class Async:
        async def create(self, **kw):
            return Resp()

    trace.patch_class(Sync, is_async=False)
    trace.patch_class(Async, is_async=True)
    trace.patch_class(Sync, is_async=False)  # idempotent

    def my_step():
        return Sync().create(model="gpt-4o")

    async def my_async_step():
        return await Async().create(model="gpt-4o")

    my_step()
    asyncio.run(my_async_step())
    s, a = read(out)
    assert s["name"].startswith("my_step@L") and s["model"] == "gpt-4o" and s["input_tokens"] == 11
    assert a["name"].startswith("my_async_step@L") and a["output_tokens"] == 4
    assert len(read(out)) == 2  # not double-wrapped
