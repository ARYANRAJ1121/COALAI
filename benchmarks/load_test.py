"""Small async HTTP load probe for a COALAI endpoint and a local model."""

from __future__ import annotations

import asyncio
import os
import statistics
import time
import uuid
from collections import Counter

import httpx


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


async def main() -> int:
    base_url = os.environ.get("COALAI_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    api_key = os.environ.get("COALAI_API_KEY", "")
    model = os.environ.get("COALAI_MODEL", "llama3.2:3b")
    request_count = max(1, int(os.environ.get("COALAI_REQUESTS", "30")))
    concurrency = max(1, int(os.environ.get("COALAI_CONCURRENCY", "3")))
    timeout = float(os.environ.get("COALAI_LOAD_TIMEOUT_SECONDS", "120"))
    if not api_key:
        raise SystemExit("Set COALAI_API_KEY to a provisioned tenant key.")

    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    statuses: Counter[str] = Counter()

    async with httpx.AsyncClient(timeout=timeout) as client:
        async def request_one(index: int) -> None:
            payload = {
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": f"Load probe {index} {uuid.uuid4().hex}: reply with one short sentence.",
                }],
                "temperature": 0.7,
                "max_tokens": 48,
            }
            started = time.perf_counter()
            async with semaphore:
                try:
                    response = await client.post(
                        f"{base_url}/v1/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                    latencies.append(time.perf_counter() - started)
                    statuses[str(response.status_code)] += 1
                    if response.status_code >= 400:
                        statuses["error"] += 1
                except httpx.HTTPError:
                    latencies.append(time.perf_counter() - started)
                    statuses["transport_error"] += 1
                    statuses["error"] += 1

        started = time.perf_counter()
        await asyncio.gather(*(request_one(index) for index in range(request_count)))
        elapsed = time.perf_counter() - started

    failures = statuses["error"]
    print(f"requests={request_count} concurrency={concurrency} elapsed_s={elapsed:.2f}")
    print(f"throughput_rps={request_count / elapsed:.2f} error_rate={failures / request_count:.1%}")
    print(
        "latency_ms "
        f"p50={percentile(latencies, 0.50) * 1000:.1f} "
        f"p95={percentile(latencies, 0.95) * 1000:.1f} "
        f"p99={percentile(latencies, 0.99) * 1000:.1f} "
        f"mean={statistics.fmean(latencies) * 1000 if latencies else 0:.1f}"
    )
    print("statuses=" + ", ".join(f"{key}:{value}" for key, value in sorted(statuses.items())))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
