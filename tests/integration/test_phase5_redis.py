from __future__ import annotations

import asyncio
import uuid

import pytest
import pytest_asyncio

from coalai.cache import redis_client
from coalai.cache.redis_client import (
    close_redis,
    init_redis,
    redis_check_quotas,
    redis_delete,
    redis_complete_idempotency,
    redis_get_checked,
    redis_ping,
    redis_set_if_absent,
)
from coalai.gateway import pipeline
from coalai.models.errors import COALAIError, COALAIErrorType
from coalai.reliability.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

pytestmark = pytest.mark.integration


@pytest_asyncio.fixture
async def live_redis():
    init_redis()
    if not await redis_ping():
        await close_redis()
        pytest.skip("Redis is unavailable — skipping Phase 5 Redis integration tests")
    yield
    await close_redis()


@pytest.mark.asyncio
async def test_rpm_and_rpd_are_consumed_atomically_under_concurrency(live_redis) -> None:
    suffix = uuid.uuid4().hex
    rpm_key = f"test:quota:rpm:{suffix}"
    rpd_key = f"test:quota:rpd:{suffix}"
    try:
        results = await asyncio.gather(
            *(
                redis_check_quotas(
                    rpm_key=rpm_key,
                    rpd_key=rpd_key,
                    rpm_limit=5,
                    rpd_limit=100,
                    rpm_ttl_seconds=60,
                    rpd_ttl_seconds=60,
                )
                for _ in range(24)
            )
        )
        assert sum(result[0] for result in results if result is not None) == 5
        assert all(result is not None for result in results)
        assert all(result[2] <= 5 for result in results if result is not None)
    finally:
        await redis_delete(rpm_key, use_case="test")
        await redis_delete(rpd_key, use_case="test")


@pytest.mark.asyncio
async def test_rejected_daily_quota_does_not_consume_minute_quota(live_redis) -> None:
    suffix = uuid.uuid4().hex
    rpm_key = f"test:quota:rpm:{suffix}"
    rpd_key = f"test:quota:rpd:{suffix}"
    try:
        rejected = await redis_check_quotas(
            rpm_key=rpm_key,
            rpd_key=rpd_key,
            rpm_limit=10,
            rpd_limit=0,
            rpm_ttl_seconds=60,
            rpd_ttl_seconds=60,
        )
        assert rejected == (False, "rpd", 0, 0)

        accepted = await redis_check_quotas(
            rpm_key=rpm_key,
            rpd_key=rpd_key,
            rpm_limit=10,
            rpd_limit=1,
            rpm_ttl_seconds=60,
            rpd_ttl_seconds=60,
        )
        assert accepted == (True, None, 1, 1)
    finally:
        await redis_delete(rpm_key, use_case="test")
        await redis_delete(rpd_key, use_case="test")


@pytest.mark.asyncio
async def test_idempotency_reservation_is_atomic(live_redis) -> None:
    key = f"test:idempotency:{uuid.uuid4().hex}"
    try:
        results = await asyncio.gather(
            *(
                redis_set_if_absent(
                    key,
                    f"in_flight:{index}",
                    ttl_seconds=60,
                    use_case="test_idempotency",
                )
                for index in range(20)
            )
        )
        assert results.count(True) == 1
        assert results.count(False) == 19
        # One concurrent contender owns the reservation; only its expected
        # value can promote that reservation to the saved replay response.
        owner = next(index for index in range(20) if results[index])
        assert await redis_complete_idempotency(
            key,
            expected_value=f"in_flight:{owner}",
            completed_value='completed:{"result":"stored"}',
            ttl_seconds=60,
        ) is True
        stored, available = await redis_get_checked(key, use_case="test_idempotency")
        assert available is True
        assert stored == 'completed:{"result":"stored"}'
    finally:
        await redis_delete(key, use_case="test_idempotency")


@pytest.mark.asyncio
async def test_breaker_state_and_half_open_leases_are_shared_between_instances(live_redis) -> None:
    key = f"test:breaker:{uuid.uuid4().hex}"
    first = CircuitBreaker(
        CircuitBreakerConfig(
            failure_threshold=2,
            recovery_time_seconds=0.05,
            half_open_success_threshold=2,
            half_open_max_trials=2,
            canary_timeout_seconds=1.0,
        )
    )
    second = CircuitBreaker(first.config)
    redis_keys = first._redis_keys(key)
    try:
        first_ticket = await first.acquire(key)
        second_ticket = await second.acquire(key)
        assert first_ticket is not None and second_ticket is not None
        error = COALAIError(COALAIErrorType.PROVIDER_TIMEOUT, "upstream timeout")
        await first.report_failure(key, first_ticket, error)
        await second.report_failure(key, second_ticket, error)
        assert await first.acquire(key) is None

        await asyncio.sleep(0.06)
        canary_one = await first.acquire(key)
        canary_two = await second.acquire(key)
        assert canary_one is not None and canary_two is not None
        assert await first.acquire(key) is None

        await first.report_success(key, canary_one)
        await second.report_success(key, canary_two)
        recovered = await first.acquire(key)
        assert recovered is not None
        await first.report_release(key, recovered)
    finally:
        for redis_key in redis_keys:
            await redis_delete(redis_key, use_case="test_circuit_breaker")


@pytest.mark.asyncio
async def test_rate_limit_and_idempotency_fail_closed_when_redis_is_down(
    pipeline_ctx, monkeypatch: pytest.MonkeyPatch
) -> None:
    from redis.asyncio import Redis

    unavailable = Redis.from_url(
        "redis://127.0.0.1:1/0",
        socket_connect_timeout=0.1,
        socket_timeout=0.1,
    )
    monkeypatch.setattr(redis_client, "_client", unavailable)
    monkeypatch.setattr(redis_client.settings, "redis_timeout_seconds", 0.15)
    try:
        with pytest.raises(COALAIError) as quota_error:
            await pipeline.run_rate_limit(pipeline_ctx)
        assert quota_error.value.http_status == 503

        pipeline_ctx.idempotency_key = "redis-outage-test"
        with pytest.raises(COALAIError) as idempotency_error:
            await pipeline.check_idempotency(pipeline_ctx)
        assert idempotency_error.value.http_status == 503
    finally:
        await unavailable.aclose()
