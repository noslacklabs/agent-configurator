"""Orchestrator memory, usage, live steps, and failure cleanup in real Langflow graphs."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid

import pytest

from langchain_core.tools import StructuredTool
from lfx.schema.message import Message
from pydantic import BaseModel
from tests.flow_builders import blocks, orchestrated_flow
from tests.mock_configurator import _text, scripted_reply


TEAM = [
    {"agent_name": "Researcher", "agent_role": "Finds facts and dates.", "add_calculator_tool": False,
     "add_current_date_tool": False},
    {"agent_name": "Writer", "agent_role": "Writes the final text.", "add_calculator_tool": False,
     "add_current_date_tool": False},
]


async def _run_session(graph, value: str, session: str):
    await graph.arun([{"input_value": value}], session_id=session)


def _model_messages(calls: list[dict]) -> list[list[tuple[str, str]]]:
    return [
        [(message.get("role", ""), _text(message.get("content"))) for message in call["body"]["messages"]]
        for call in calls
    ]


@pytest.mark.parametrize("pattern", ["Supervisor", "Router", "Parallel + aggregate"])
@pytest.mark.parametrize("with_earlier_turn", [False, True])
async def test_history_is_session_scoped_and_sent_once(
    configurator, pattern, with_earlier_turn, monkeypatch
):
    blocks()
    flow_id = uuid.uuid4()
    components = {}
    input_ids = {}
    previous_text = "alpha earlier turn"
    current_text = "alpha current question" if with_earlier_turn else "fresh current question"
    previous = Message(
        id=str(uuid.uuid4()), text=previous_text, sender="User", sender_name="User", session_id="alpha"
    )

    async def history(*, session_id, **_kwargs):
        component = components[session_id]
        current = component.input_value
        assert isinstance(current, Message)
        input_ids[session_id] = current.id
        # Langflow has already stored the current Chat Input message by this point.
        return ([previous] if with_earlier_turn else []) + [current]

    monkeypatch.setattr(sys.modules["coworkai_blocks_orchestrator"], "aget_agent_chat_history", history)
    session = f"history-{pattern}-{with_earlier_turn}"
    graph, parts = orchestrated_flow(TEAM, pattern, "demo_main", current_text)
    graph.flow_id = flow_id
    components[session] = parts["orchestrator"]
    before = len(configurator.app.state.chat_calls)
    await _run_session(graph, current_text, session)
    calls = [call for call in configurator.app.state.chat_calls[before:] if call["agent_id"] == "Orchestrator"]
    assert calls
    sent = _model_messages(calls)[0]
    if pattern == "Parallel + aggregate":
        system = sys.modules["coworkai_blocks_orchestrator"].DEFAULT_AGGREGATE_PROMPT
        merge = (
            f"Request:\n{current_text}\n\nAnswers:\n"
            f"[Researcher]\nEcho: {current_text}\n\n[Writer]\nEcho: {current_text}"
        )
        expected = [("system", system)]
        if with_earlier_turn:
            expected.append(("user", previous_text))
        expected.append(("user", merge))
    else:
        if pattern == "Supervisor":
            system = sys.modules["coworkai_blocks_orchestrator"].DEFAULT_SUPERVISOR_PROMPT
        else:
            system = (
                "You route a request to the one agent best suited to handle it.\n"
                "Agents:\n- Researcher: Finds facts and dates.\n- Writer: Writes the final text.\n"
                "Reply with exactly one of: Researcher, Writer\nReply with the name only."
            )
        expected = [("system", system)]
        if with_earlier_turn:
            expected.append(("user", previous_text))
        expected.append(("user", current_text))

    assert sent == expected
    assert input_ids[session] is not None


@pytest.mark.parametrize(
    ("pattern", "solo_agent"),
    [
        ("Supervisor", ""),
        ("Sequential", ""),
        ("Router", ""),
        ("Parallel + aggregate", ""),
        ("Supervisor", "Researcher"),
    ],
)
async def test_usage_is_total_for_every_call_including_subagents_and_solo(
    configurator, pattern, solo_agent
):
    request = "ask the Researcher" if pattern == "Supervisor" else "question for today"
    graph, parts = orchestrated_flow(TEAM, pattern, "demo_main", request, solo_agent=solo_agent)
    before = len(configurator.app.state.chat_calls)
    await _run_session(graph, request, f"usage-{pattern}-{solo_agent or 'normal'}")
    calls = configurator.app.state.chat_calls[before:]
    expected_input = sum(
        len(_text(message.get("content")).split())
        for call in calls for message in call["body"].get("messages", [])
    )
    expected_output = sum(
        len(_text(scripted_reply(call["body"]).get("content")).split()) or 5
        for call in calls
    )
    usage = parts["orchestrator"]._orchestration_result.properties.usage
    assert usage.input_tokens == expected_input
    assert usage.output_tokens == expected_output
    assert usage.total_tokens == expected_input + expected_output


@pytest.mark.parametrize("pattern", ["Supervisor", "Sequential", "Router", "Parallel + aggregate", "Solo Agent"])
async def test_live_steps_reuse_one_message_id_and_save_final_message(
    configurator, monkeypatch, pattern
):
    solo_agent = "Researcher" if pattern == "Solo Agent" else ""
    selected_pattern = "Supervisor" if pattern == "Solo Agent" else pattern
    request = "ask the Researcher" if selected_pattern == "Supervisor" else "a short question"
    graph, parts = orchestrated_flow(TEAM, selected_pattern, "demo_main", request, solo_agent=solo_agent)
    orchestrator = parts["orchestrator"]
    published = []
    published_ids = []
    stored_ids = []
    updated_ids = []
    original_publish = orchestrator._publish
    original_store = orchestrator._store_message
    original_update = orchestrator._update_stored_message

    async def capture(message):
        result = await original_publish(message)
        published.append([block.model_dump() for block in result.content_blocks])
        published_ids.append(result.get_id())
        return result

    async def capture_store(message):
        result = await original_store(message)
        stored_ids.append(result.get_id())
        return result

    async def capture_update(message):
        updated_ids.append(message.get_id())
        return await original_update(message)

    monkeypatch.setattr(orchestrator, "_publish", capture)
    monkeypatch.setattr(orchestrator, "_store_message", capture_store)
    monkeypatch.setattr(orchestrator, "_update_stored_message", capture_update)
    await _run_session(graph, request, f"live-{pattern}")
    result = orchestrator._orchestration_result

    assert any(block.get("output") is None for snapshot in published for block in snapshot)
    assert any(block.get("output") is not None for snapshot in published for block in snapshot)
    assert published_ids[0]
    assert len(set(published_ids)) == 1
    assert result.get_id() == published_ids[0]
    assert stored_ids == [result.get_id()]
    assert updated_ids == [result.get_id()]
    if selected_pattern == "Supervisor" and not solo_agent:
        calls = [call for call in configurator.app.state.chat_calls if call["agent_id"] == "Orchestrator"]
        model_args = json.loads(calls[0]["reply"]["tool_calls"][0]["function"]["arguments"])
        agent_step = next(block for block in result.content_blocks if block.type == "tool_use")
        assert agent_step.tool_input == model_args


@pytest.mark.parametrize(
    ("pattern", "solo_agent"),
    [
        ("Supervisor", ""),
        ("Sequential", ""),
        ("Router", ""),
        ("Parallel + aggregate", ""),
        ("Supervisor", "Researcher"),
    ],
)
async def test_failed_agent_removes_partial_message_and_reraises_original(
    configurator, monkeypatch, pattern, solo_agent
):
    request = "ask the Researcher" if pattern == "Supervisor" else "trigger failure"
    graph, parts = orchestrated_flow(TEAM, pattern, "demo_main", request, solo_agent=solo_agent)
    orchestrator = parts["orchestrator"]
    original_error = RuntimeError(f"agent failed in {pattern} {solo_agent}")
    events = []
    deleted = []
    original_delete = sys.modules["coworkai_blocks_orchestrator"].delete_message

    class FailArgs(BaseModel):
        input_value: str

    async def fail(*_args, **_kwargs):
        raise original_error

    tool = StructuredTool(
        name="Researcher",
        description="Fails while handling a task.",
        args_schema=FailArgs,
        coroutine=fail,
        metadata={"coworkai_agent": "Researcher"},
    )

    def agent_tools():
        return [tool]

    async def delete(id_):
        deleted.append(id_)
        await original_delete(id_)

    async def event(message, id_=None, category=None):
        events.append((message.get_id(), category))

    monkeypatch.setattr(orchestrator, "_agent_tools", agent_tools)
    monkeypatch.setattr(sys.modules["coworkai_blocks_orchestrator"], "delete_message", delete)
    monkeypatch.setattr(orchestrator, "_send_message_event", event)
    with pytest.raises(Exception) as caught:
        await _run_session(graph, request, f"failure-{pattern}-{solo_agent or 'normal'}")

    cause = caught.value
    while cause is not None and cause is not original_error:
        cause = cause.__cause__
    assert cause is original_error
    assert deleted and deleted[0]
    removed_events = [event for event in events if event[1] == "remove_message"]
    assert removed_events == [(deleted[0], "remove_message")]


async def test_parallel_failure_stops_the_other_agents(configurator, monkeypatch):
    graph, parts = orchestrated_flow(TEAM, "Parallel + aggregate", "demo_main", "go")
    orchestrator = parts["orchestrator"]
    events = []
    finished = []

    async def fail(input_value: str):
        raise RuntimeError("boom")

    async def slow(input_value: str):
        await asyncio.sleep(0.3)
        finished.append(input_value)
        return "late"

    async def event(message, id_=None, category=None):
        events.append((message.get_id(), category))

    tools = [
        StructuredTool.from_function(coroutine=fail, name="Failing", description="Fails."),
        StructuredTool.from_function(coroutine=slow, name="Slow", description="Answers late."),
    ]
    monkeypatch.setattr(orchestrator, "_agent_tools", lambda: tools)
    monkeypatch.setattr(orchestrator, "_send_message_event", event)
    with pytest.raises(Exception, match="boom"):
        await _run_session(graph, "go", "parallel-failure")
    await asyncio.sleep(0.5)

    removed = next(index for index, item in enumerate(events) if item[1] == "remove_message")
    message_id = events[removed][0]
    assert message_id
    assert not finished
    assert message_id not in [item[0] for item in events[removed + 1:]]
