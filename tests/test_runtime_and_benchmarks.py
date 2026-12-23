import argparse
import asyncio
import random

import pytest

from benchmarks.bench_serving import make_prompt, one_request, pct
from benchmarks.common import summarize
from runtimes.sglang_runner import build_command, vllm_equivalent
from runtimes import vllm_custom_op


def test_timing_summary_and_empty_input():
    result = summarize([4.0, 1.0, 3.0, 2.0])
    assert result["median_ms"] == 2.5
    assert result["p10_ms"] == pytest.approx(1.3)
    assert result["p90_ms"] == pytest.approx(3.7)
    assert result["n"] == 4
    with pytest.raises(ValueError, match="timing sample"):
        summarize([])


def test_nearest_rank_percentiles():
    values = list(range(1, 21))
    assert pct(values, 50) == 10
    assert pct(values, 95) == 19
    assert pct([], 95) is None
    with pytest.raises(ValueError):
        pct(values, 101)


def test_prompt_is_deterministic_and_has_requested_word_count():
    a = make_prompt(12, random.Random(7))
    b = make_prompt(12, random.Random(7))
    assert a == b and len(a.split()) == 12


class _Content:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        self._iter = iter(self._chunks)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


class _Response:
    status = 200

    def __init__(self, chunks):
        self.content = _Content(chunks)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


class _Session:
    def __init__(self, chunks):
        self.response = _Response(chunks)
        self.request = None

    def post(self, url, json):
        self.request = (url, json)
        return self.response


def test_streaming_request_handles_split_and_coalesced_sse_chunks():
    chunks = [
        b'data: {"choices":[{"te',
        b'xt":"a"}]}\n\ndata: {"choices":[{"text":"b"}]}\r\n',
        b'data: {"usage":{"completion_tokens":2,"prompt_tokens":3},"choices":[]}\n',
        b'data: [DONE]',
    ]
    session = _Session(chunks)
    result = asyncio.run(one_request(session, "http://server/v1", "model", "hello", 2))
    assert result["ok"] and result["output_tokens"] == 2 and result["prompt_tokens"] == 3
    assert len(result["itl"]) == 1
    assert session.request[0] == "http://server/v1/completions"
    assert session.request[1]["stream_options"] == {"include_usage": True}


def test_sglang_and_vllm_commands_keep_matching_settings():
    args = argparse.Namespace(model="org/model", revision="abc123", dtype="float16", port=30000,
                              mem_fraction=0.8, context_length=2048, eager=True)
    sglang = build_command(args)
    vllm = vllm_equivalent(args)
    assert "abc123" in sglang and "abc123" in vllm
    assert "2048" in sglang and "2048" in vllm
    assert "--disable-cuda-graph" in sglang and "--enforce-eager" in vllm


def test_vllm_stats_can_be_reset():
    vllm_custom_op._STATS.update(custom=3, fallback=2)
    assert vllm_custom_op.stats(reset=True) == {"custom": 3, "fallback": 2}
    assert vllm_custom_op.stats() == {"custom": 0, "fallback": 0}
