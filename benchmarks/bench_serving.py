"""Serving benchmark against any OpenAI-compatible server (vLLM, SGLang).

Uses the streaming /completions endpoint. TTFT is the time to the first non-empty event.
ITL is the gap between non-empty streaming events, which is a token-latency proxy when the
server emits one token per event (the usual vLLM/SGLang behavior). Actual output token counts
come from the final usage block when the server provides one, not from requested max_tokens.
"""
import argparse
import asyncio
import json
import math
import random
import statistics
import time

from benchmarks.common import environment, write


def make_prompt(n_tokens, rng):
    # ~1 token per common word for Llama-style tokenizers; actual count is recorded from usage.
    words = ["the", "model", "GPU", "memory", "kernel", "token", "batch", "cache", "layer", "data"]
    return " ".join(rng.choice(words) for _ in range(n_tokens))


async def one_request(session, url, model, prompt, max_tokens):
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
               "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    chunk_times, usage = [], None
    try:
        async with session.post(f"{url}/completions", json=payload) as resp:
            if resp.status != 200:
                return {"ok": False, "status": resp.status}
            buffer = ""

            def consume(line):
                nonlocal usage
                line = line.rstrip("\r").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    return
                data = json.loads(line[5:].strip())
                if data.get("usage"):
                    usage = data["usage"]
                if data.get("choices") and data["choices"][0].get("text"):
                    chunk_times.append(time.perf_counter())

            async for raw in resp.content:
                buffer += raw.decode("utf-8")
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    consume(line)
            if buffer:
                consume(buffer)
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}
    end = time.perf_counter()
    if not chunk_times:
        return {"ok": False, "error": "no tokens"}
    out_tokens = (usage or {}).get("completion_tokens", len(chunk_times))
    gaps = [b - a for a, b in zip(chunk_times, chunk_times[1:])]
    return {"ok": True, "ttft": chunk_times[0] - start, "e2e": end - start,
            "itl": gaps, "output_tokens": out_tokens,
            "prompt_tokens": (usage or {}).get("prompt_tokens"), "start": start, "end": end}


def pct(xs, p):
    """Nearest-rank percentile (p in [0, 100]), suitable for latency SLO reporting."""
    xs = sorted(xs)
    if not xs:
        return None
    if not 0 <= p <= 100:
        raise ValueError("percentile must be between 0 and 100")
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)]


async def run_level(url, model, prompts, max_tokens, concurrency):
    import aiohttp

    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")

    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def bounded(p):
            async with sem:
                return await one_request(session, url, model, p, max_tokens)
        t0 = time.perf_counter()
        res = await asyncio.gather(*(bounded(p) for p in prompts))
        wall = time.perf_counter() - t0
    ok = [r for r in res if r["ok"]]
    itl = [g for r in ok for g in r["itl"]]
    out_tokens = sum(r["output_tokens"] for r in ok)
    ms = lambda v: v * 1e3 if v is not None else None
    return {"concurrency": concurrency, "completed": len(ok), "failed": len(res) - len(ok),
            "wall_s": wall, "request_throughput": len(ok) / wall,
            "output_throughput_tok_s": out_tokens / wall,
            "ttft_p50_ms": ms(pct([r["ttft"] for r in ok], 50)),
            "ttft_p95_ms": ms(pct([r["ttft"] for r in ok], 95)),
            "itl_p50_ms": ms(pct(itl, 50)), "itl_p95_ms": ms(pct(itl, 95)),
            "e2e_p50_ms": ms(pct([r["e2e"] for r in ok], 50)),
            "e2e_p95_ms": ms(pct([r["e2e"] for r in ok], 95)),
            "mean_output_tokens": statistics.mean([r["output_tokens"] for r in ok]) if ok else 0,
            "errors": [r for r in res if not r["ok"]][:5]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--input-tokens", type=int, default=512)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--warmup-requests", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label", default="", help="e.g. vllm-baseline, vllm-custom, sglang")
    p.add_argument("--output", default="results/serving.json")
    args = p.parse_args()
    if args.requests < 1 or args.warmup_requests < 0:
        p.error("requests must be positive and warmup-requests must be non-negative")
    if args.input_tokens < 1 or args.output_tokens < 1:
        p.error("input-tokens and output-tokens must be positive")
    if any(c < 1 for c in args.concurrency):
        p.error("concurrency values must be positive")

    rng = random.Random(args.seed)
    warmup_prompts = [make_prompt(args.input_tokens, rng) for _ in range(args.warmup_requests)]
    prompts = [make_prompt(args.input_tokens, rng) for _ in range(args.requests)]
    url = args.base_url.rstrip("/")
    if warmup_prompts:
        asyncio.run(run_level(url, args.model, warmup_prompts, args.output_tokens, 1))
    results = {"config": vars(args), "env": environment(), "levels": []}
    for c in args.concurrency:
        lvl = asyncio.run(run_level(url, args.model, prompts, args.output_tokens, c))
        results["levels"].append(lvl)
        print(f"c={c:3d} ok={lvl['completed']} tput={lvl['output_throughput_tok_s']:.1f} tok/s "
              f"ttft_p50={lvl['ttft_p50_ms']} itl_p50={lvl['itl_p50_ms']}")
    write(args.output, results)


if __name__ == "__main__":
    main()
