"""Start ``vllm serve`` and load it over HTTP on localhost. Runs inside the Modal container.

Each request is one chat completion (system + user), greedy, with thinking off and the task's
decoding constraint, exactly as a client of the served model would call it.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
import urllib.request

PORT = 8000
URL = f"http://127.0.0.1:{PORT}"


def start_server(model: str, max_model_len: int, dtype: str = "auto", log_path: str = "/tmp/vllm.log",
                 timeout: float = 1500) -> tuple[subprocess.Popen, float]:
    """Launch the OpenAI-compatible server; return it and its start-up time in seconds."""
    cmd = ["vllm", "serve", model, "--served-model-name", "m", "--host", "127.0.0.1", "--port", str(PORT),
           "--max-model-len", str(max_model_len), "--gpu-memory-utilization", "0.90",
           "--enable-prefix-caching", "--generation-config", "vllm", "--dtype", dtype]
    log = open(log_path, "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {proc.returncode}:\n{tail(log_path)}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=5) as r:
                if r.status == 200:
                    return proc, time.time() - t0
        except OSError:
            pass
        time.sleep(5)
    proc.terminate()
    raise TimeoutError(f"vllm serve not healthy after {timeout:.0f}s:\n{tail(log_path)}")


def tail(path: str, n: int = 60) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


async def _load(systems: list[str], texts: list[str], constraint: dict | None, max_tokens: int,
                concurrency: int) -> tuple[list[dict], float]:
    import aiohttp

    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=900)
    conn = aiohttp.TCPConnector(limit=concurrency)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:

        async def one(i: int) -> dict:
            body = {
                "model": "m",
                "messages": [{"role": "system", "content": systems[i]}, {"role": "user", "content": texts[i]}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if constraint:
                body["structured_outputs"] = constraint
            async with sem:
                t = time.perf_counter()
                async with session.post(f"{URL}/v1/chat/completions", json=body) as r:
                    data = await r.json()
                    if r.status != 200:
                        raise RuntimeError(f"HTTP {r.status}: {str(data)[:500]}")
                latency = time.perf_counter() - t
            usage = data.get("usage") or {}
            return {"i": i, "latency": latency, "pred": data["choices"][0]["message"]["content"] or "",
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0)}

        t0 = time.perf_counter()
        records = await asyncio.gather(*(one(i) for i in range(len(texts))))
        return list(records), time.perf_counter() - t0


def load(system: str | list[str], texts: list[str], constraint: dict | None, max_tokens: int,
         concurrency: int) -> tuple[list[dict], float]:
    """Send every text at the given concurrency; return per-request records and the wall time."""
    systems = [system] * len(texts) if isinstance(system, str) else list(system)
    if len(systems) != len(texts):
        raise ValueError("one system prompt per text")
    return asyncio.run(_load(systems, texts, constraint, max_tokens, concurrency))
