"""
Unit tests for Phase 4: Dynamic Routing & API Expansion.

Tests:
  - GET /v1/models authentication (missing/invalid key -> 401)
  - GET /v1/models listing (OpenAI format compliance)
  - GET /v1/models tenant allowlist filtering
  - Explainable routing decisions (routing_reason in response extension)
  - Tool calling schemas, request parsing, and provider passthrough
  - Tool calling response formatting (buffered and streaming)
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from coalai.main import create_app
from coalai.models.contracts import (
    ExecutionResult,
    FinishReason,
    Message,
    NormalizedChunk,
    NormalizedRequest,
    PipelineContext,
    TenantContext,
    TenantQuotas,
    utcnow,
)
from coalai.gateway.schemas import ChatCompletionRequest, ChatMessage, ModelListResponse


@pytest.fixture
def test_tenant_context() -> TenantContext:
    return TenantContext(
        tenant_id=uuid.uuid4(),
        api_key_id=uuid.uuid4(),
        quotas=TenantQuotas(requests_per_minute=60, requests_per_day=10000),
        enabled_models=[],
    )


@pytest.fixture
def restricted_tenant_context() -> TenantContext:
    return TenantContext(
        tenant_id=uuid.uuid4(),
        api_key_id=uuid.uuid4(),
        quotas=TenantQuotas(requests_per_minute=60, requests_per_day=10000),
        enabled_models=["llama3.2:1b"],
    )


@pytest.fixture
def app():
    from coalai.db.session import get_db_session
    mock_db = AsyncMock()
    mock_db.execute = AsyncMock(return_value=MagicMock(scalars=MagicMock(return_value=MagicMock(all=MagicMock(return_value=[])))))
    async def override_db():
        yield mock_db
    app_instance = create_app()
    app_instance.dependency_overrides[get_db_session] = override_db
    app_instance.state.ollama_provider = MagicMock()
    app_instance.state.retry_policy = MagicMock()
    app_instance.state.circuit_breaker = MagicMock()
    app_instance.state.provider_registry = MagicMock()
    app_instance.state.fallback_router = None
    return app_instance


@pytest.mark.asyncio
async def test_get_models_unauthenticated_returns_401(app):
    """GET /v1/models without Authorization header returns 401."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/v1/models")
        assert response.status_code == 401


@pytest.mark.asyncio
async def test_get_models_authenticated_returns_list(app, test_tenant_context):
    """GET /v1/models returns OpenAI-compatible list of models."""
    transport = ASGITransport(app=app)
    with patch("coalai.gateway.router.verify_api_key", new=AsyncMock(return_value=test_tenant_context)):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get(
                "/v1/models",
                headers={"Authorization": "Bearer coal_sk_validkey123"},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["object"] == "list"
            assert isinstance(data["data"], list)
            assert len(data["data"]) > 0
            first_model = data["data"][0]
            assert "id" in first_model
            assert first_model["object"] == "model"
            assert "owned_by" in first_model


@pytest.mark.asyncio
async def test_get_models_filters_by_tenant_allowlist(app, restricted_tenant_context):
    """GET /v1/models only returns models permitted by tenant's allowlist."""
    transport = ASGITransport(app=app)
    with patch("coalai.gateway.router.verify_api_key", new=AsyncMock(return_value=restricted_tenant_context)):
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get(
                "/v1/models",
                headers={"Authorization": "Bearer coal_sk_validkey123"},
            )
            assert response.status_code == 200
            data = response.json()
            assert len(data["data"]) == 1
            assert data["data"][0]["id"] == "llama3.2:1b"


@pytest.mark.asyncio
async def test_explainable_routing_decision_in_response(app, test_tenant_context):
    """Response extension contains routing_reason explainability field."""
    transport = ASGITransport(app=app)

    mock_result = ExecutionResult(
        success=True,
        content="I am here to help.",
        finish_reason=FinishReason.STOP,
        input_tokens=12,
        output_tokens=6,
        provider_used="ollama",
        model_used="llama3.2:3b",
        provider_request_id="req-123",
        execution_started_at=utcnow(),
        execution_completed_at=utcnow(),
    )

    with (
        patch("coalai.gateway.pipeline.verify_api_key", new=AsyncMock(return_value=test_tenant_context)),
        patch("coalai.gateway.pipeline.run_rate_limit", new=AsyncMock()),
        patch("coalai.gateway.pipeline.check_idempotency", new=AsyncMock()),
        patch("coalai.gateway.pipeline.write_confirmed", new=AsyncMock(return_value=uuid.uuid4())),
        patch("coalai.gateway.pipeline.finalize_idempotency", new=AsyncMock()),
        patch("coalai.accounting.service.check_budget_limit", new=AsyncMock()),
        patch("coalai.gateway.pipeline.execute_completion") as mock_exec,
    ):
        async def fake_execute(ctx, **kwargs):
            ctx.result = mock_result
            ctx.routing_reason = "primary_target"

        mock_exec.side_effect = fake_execute

        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer coal_sk_validkey123"},
                json={
                    "model": "llama3.2:3b",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert response.status_code == 200
            data = response.json()
            assert "coalai" in data
            assert data["coalai"]["routing_reason"] == "primary_target"


def test_tool_calling_schemas():
    """Verify tool calling fields in ChatCompletionRequest and NormalizedRequest."""
    tool_def = {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the weather for a location",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    }

    req = ChatCompletionRequest(
        model="llama3.2:3b",
        messages=[ChatMessage(role="user", content="What is the weather in Delhi?")],
        tools=[tool_def],
        tool_choice="auto",
    )
    assert req.tools is not None
    assert len(req.tools) == 1
    assert req.tool_choice == "auto"

    # Verify pipeline message conversion
    msg = Message(
        role="assistant",
        content=None,
        tool_calls=[{
            "id": "call_123",
            "type": "function",
            "function": {"name": "get_current_weather", "arguments": '{"location":"Delhi"}'},
        }],
    )
    assert msg.role == "assistant"
    assert msg.content is None
    assert msg.tool_calls is not None
    assert msg.tool_calls[0]["id"] == "call_123"


def test_tool_calls_in_execution_result_and_chunk():
    """Verify tool_calls support in ExecutionResult and NormalizedChunk."""
    tool_call_data = [{
        "id": "call_abc",
        "type": "function",
        "function": {"name": "fetch_stock_price", "arguments": '{"ticker":"GOOG"}'},
    }]

    result = ExecutionResult(
        success=True,
        content=None,
        finish_reason=FinishReason.TOOL_CALL,
        input_tokens=15,
        output_tokens=20,
        provider_used="ollama",
        model_used="llama3.2:3b",
        provider_request_id="req-456",
        execution_started_at=utcnow(),
        execution_completed_at=utcnow(),
        tool_calls=tool_call_data,
    )
    assert result.tool_calls == tool_call_data
    assert result.finish_reason == FinishReason.TOOL_CALL

    chunk = NormalizedChunk(
        content="",
        finish_reason=FinishReason.TOOL_CALL,
        tool_calls=tool_call_data,
    )
    assert chunk.tool_calls == tool_call_data
