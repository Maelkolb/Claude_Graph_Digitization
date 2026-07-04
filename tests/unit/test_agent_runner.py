"""run_agent() against a mocked Agent SDK: emit capture, retries, cost accounting."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import graph_digitizer.agents.runner as runner_mod
from graph_digitizer.agents.runner import AgentRunError, run_agent
from graph_digitizer.config import AppConfig
from graph_digitizer.runctx import RunContext


class Answer(BaseModel):
    value: int
    note: str = ""


@pytest.fixture
def ctx(tmp_path: Path) -> RunContext:
    cfg = AppConfig(runs_dir=tmp_path / "runs", emit_max_retries=1)
    return RunContext(cfg, Path("samples/TestGraph3.png"))


def fake_result_message(cost: float = 0.05) -> Any:
    from claude_agent_sdk import ResultMessage

    return ResultMessage(
        subtype="success",
        duration_ms=1234,
        duration_api_ms=1000,
        is_error=False,
        num_turns=3,
        session_id="s1",
        total_cost_usd=cost,
        usage={"input_tokens": 1000, "output_tokens": 200},
    )


def install_fakes(monkeypatch, behaviors: list[str]):
    """Fake the SDK: capture the emit handler per attempt and script agent behavior.

    Each element of ``behaviors`` describes one query() invocation:
    'emit', 'emit_invalid', or 'no_emit'. The REAL emit validation logic
    (make_emit_handler) runs; only query() and the MCP server plumbing are faked.
    """
    from graph_digitizer.tools.server import make_emit_handler

    calls: dict[str, Any] = {"n": 0, "prompts": [], "emit": None}

    def fake_build_tool_server(ctx, output_model, sink, stage):
        calls["emit"] = make_emit_handler(output_model, sink)
        return {"type": "sdk", "name": "gd", "instance": None}

    async def fake_query(prompt: str, options: Any):
        behavior = behaviors[min(calls["n"], len(behaviors) - 1)]
        calls["n"] += 1
        calls["prompts"].append(prompt)
        emit = calls["emit"]
        if behavior == "emit":
            await emit({"value": 42, "note": "ok"})
        elif behavior == "emit_invalid":
            first = await emit({"value": "not-an-int"})
            assert first.get("is_error"), "invalid payload must return a tool error"
            await emit({"value": 7})
        elif behavior == "no_emit":
            pass
        yield fake_result_message()

    monkeypatch.setattr(runner_mod, "build_tool_server", fake_build_tool_server)
    monkeypatch.setattr(runner_mod, "query", fake_query)
    return calls


class TestRunAgent:
    async def test_emit_captured_and_cost_recorded(self, ctx, monkeypatch):
        calls = install_fakes(monkeypatch, ["emit"])
        result, prov = await run_agent("page-analyst", "analyze", Answer, ctx, "detect")
        assert result.value == 42
        assert calls["n"] == 1
        assert prov.input_tokens == 1000
        assert prov.output_tokens == 200
        assert prov.cost_usd == pytest.approx(0.05)
        assert ctx.meter.totals.claude_calls == 1
        assert ctx.manifest.claude_calls[0].tool == "page-analyst"

    async def test_validation_error_recovered_in_conversation(self, ctx, monkeypatch):
        calls = install_fakes(monkeypatch, ["emit_invalid"])
        result, _ = await run_agent("page-analyst", "analyze", Answer, ctx, "detect")
        assert result.value == 7
        assert calls["n"] == 1  # one conversation, self-corrected via tool error

    async def test_no_emit_retries_with_sharper_prompt_then_fails(self, ctx, monkeypatch):
        calls = install_fakes(monkeypatch, ["no_emit", "no_emit"])
        with pytest.raises(AgentRunError):
            await run_agent("page-analyst", "analyze", Answer, ctx, "detect")
        assert calls["n"] == 2  # emit_max_retries=1 -> two attempts
        assert "call mcp__gd__emit_result exactly once" in calls["prompts"][1]

    async def test_no_emit_then_success(self, ctx, monkeypatch):
        calls = install_fakes(monkeypatch, ["no_emit", "emit"])
        result, prov = await run_agent("page-analyst", "analyze", Answer, ctx, "detect")
        assert result.value == 42
        assert calls["n"] == 2
        # Cost accumulates across both attempts of the same logical call.
        assert prov.input_tokens == 2000
