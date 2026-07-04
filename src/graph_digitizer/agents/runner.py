"""run_agent(): one bounded, schema-enforced Claude subagent invocation.

Each pipeline subagent is a fresh ``query()`` conversation with its own system
prompt, a restricted tool list, and the ``gd`` MCP tool server. The agent must
finish by calling ``mcp__gd__emit_result``; the tool handler validates the
payload against the stage's pydantic model. If the conversation ends without
an accepted emit, the call is retried with a sharper instruction (bounded by
``cfg.emit_max_retries``).
"""

from __future__ import annotations

from time import monotonic
from typing import Any, TypeVar

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    ToolUseBlock,
    query,
)
from pydantic import BaseModel

from ..logging_setup import get_logger
from ..models import Provenance
from ..runctx import RunContext
from ..tools.server import build_tool_server
from .definitions import SUBAGENTS

log = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class AgentRunError(RuntimeError):
    """The subagent finished without emitting a valid result."""


def _usage_int(usage: dict[str, Any] | None, key: str) -> int | None:
    if not usage:
        return None
    value = usage.get(key)
    return int(value) if isinstance(value, (int, float)) else None


async def run_agent(
    name: str,
    task_prompt: str,
    output_model: type[T],
    ctx: RunContext,
    stage: str,
) -> tuple[T, Provenance]:
    spec = SUBAGENTS[name]
    agent_cfg = ctx.cfg.agent(name)
    attempts = ctx.cfg.emit_max_retries + 1

    prov = Provenance(stage=stage, tool=name, model_id=agent_cfg.model)
    prompt = task_prompt
    t0 = monotonic()

    for attempt in range(1, attempts + 1):
        sink: dict[str, Any] = {}
        # No permission_mode="bypassPermissions": the CLI rejects it under root.
        # allowed_tools is a strict allowlist — listed tools are auto-permitted,
        # anything else is auto-denied in headless runs, which is exactly the
        # sandboxing we want per subagent.
        options = ClaudeAgentOptions(
            system_prompt=spec.system_prompt(),
            model=agent_cfg.model,
            max_turns=agent_cfg.max_turns,
            allowed_tools=spec.tools,
            disallowed_tools=["Bash", "Write", "Edit", "WebSearch", "WebFetch"],
            mcp_servers={"gd": build_tool_server(ctx, output_model, sink, stage)},
            setting_sources=[],  # do not inherit project/user Claude Code settings
        )
        log.info("agent_started", agent=name, attempt=attempt, model=agent_cfg.model)

        num_turns = 0
        try:
            async for message in query(prompt=prompt, options=options):
                if isinstance(message, AssistantMessage):
                    num_turns += 1
                    for block in message.content:
                        if isinstance(block, ToolUseBlock):
                            log.debug("agent_tool_use", agent=name, tool=block.name)
                elif isinstance(message, ResultMessage):
                    usage = message.usage if isinstance(message.usage, dict) else None
                    prov.input_tokens = (prov.input_tokens or 0) + (
                        _usage_int(usage, "input_tokens") or 0
                    )
                    prov.output_tokens = (prov.output_tokens or 0) + (
                        _usage_int(usage, "output_tokens") or 0
                    )
                    if message.total_cost_usd is not None:
                        prov.cost_usd = (prov.cost_usd or 0.0) + message.total_cost_usd
        except Exception as exc:
            # Stream-level errors (max turns exhausted, transport hiccups) end
            # ONE attempt, not the pipeline. An emit that already landed still
            # counts — the agent may exhaust its turns right after emitting.
            log.warning("agent_stream_error", agent=name, attempt=attempt, error=str(exc))

        if "result" in sink:
            prov.duration_s = monotonic() - t0
            ctx.record_claude_call(prov)
            result: T = sink["result"]
            ctx.save_artifact(stage, f"{name}_result.json", result)
            return result, prov

        log.warning("agent_no_emit", agent=name, attempt=attempt, turns=num_turns)
        prompt = (
            f"{task_prompt}\n\nIMPORTANT: your previous attempt ended WITHOUT calling "
            "mcp__gd__emit_result (it may have run out of turns). Work ECONOMICALLY this "
            "time: take only the few tool calls you strictly need, then call "
            "mcp__gd__emit_result exactly once with the complete payload — that call is "
            "your only accepted output. A slightly less precise emitted result beats a "
            "perfect analysis that never gets emitted."
        )

    prov.duration_s = monotonic() - t0
    ctx.record_claude_call(prov)
    raise AgentRunError(
        f"subagent {name!r} produced no valid {output_model.__name__} after {attempts} attempts"
    )
