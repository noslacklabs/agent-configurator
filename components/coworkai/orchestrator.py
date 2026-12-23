import asyncio
import time
import uuid

from agent_configurator.chat_model import ConfiguredChatModel
from agent_configurator.trace import as_report, slugify, unwrap_tool_output
from langchain.agents import create_agent
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from lfx.base.agents.token_callback import TokenUsageCallbackHandler
from lfx.components.models_and_agents.agent_helpers.messages_input_builder import build_initial_messages
from lfx.components.models_and_agents.memory import _safe_graph_user_id, aget_agent_chat_history
from lfx.custom.custom_component.component import Component
from lfx.io import DropdownInput, HandleInput, IntInput, MessageInput, MultilineInput, Output, StrInput
from lfx.memory import delete_message
from lfx.schema.content_types import ToolContent
from lfx.schema.message import Message
from lfx.utils.constants import MESSAGE_SENDER_AI

SUPERVISOR = "Supervisor"
SEQUENTIAL = "Sequential"
ROUTER = "Router"
PARALLEL = "Parallel + aggregate"


DEFAULT_SUPERVISOR_PROMPT = (
    "You coordinate a team of agents. Each agent is available to you as a tool. Decide which agent should "
    "handle each part of the request, give it everything it needs in one message, and call agents again "
    "if their answers are incomplete. When the work is done, give the user the final answer yourself."
)
DEFAULT_AGGREGATE_PROMPT = (
    "Several agents answered the same request independently. Combine their answers into one answer for "
    "the user. Keep what is correct and useful, resolve contradictions, and do not mention the agents."
)


class OrchestratorAgentComponent(Component):
    display_name = "Orchestrator Agent"
    description = (
        "Runs several agents together. Connect the Agent output of each agent, pick a pattern, and "
        "every agent call shows as a step with the agent's name, its input and its output."
    )
    icon = "network"
    name = "CoworkAIOrchestrator"

    inputs = [
        StrInput(
            name="agent_name",
            display_name="Orchestrator Name",
            info="Sent to the usage log for the orchestrator's own LLM calls.",
            value="Orchestrator",
        ),
        HandleInput(
            name="model",
            display_name="Configured LLM",
            info="Connect a Configured LLM block. Sequential does not call it.",
            input_types=["LanguageModel"],
        ),
        HandleInput(
            name="agents",
            display_name="Agents",
            info="Connect the Agent output of one or more Agent blocks. For Sequential, connection order is run order.",
            input_types=["Tool"],
            is_list=True,
            required=True,
        ),
        DropdownInput(
            name="pattern",
            display_name="Pattern",
            info=(
                "Supervisor: the orchestrator's LLM decides which agents to call, possibly several times. "
                "Sequential: agents run in order, each receiving the previous answer. "
                "Router: one LLM call picks exactly one agent. "
                "Parallel + aggregate: all agents run at once, then one LLM call merges the answers."
            ),
            options=[SUPERVISOR, SEQUENTIAL, ROUTER, PARALLEL],
            value=SUPERVISOR,
        ),
        MessageInput(
            name="input_value",
            display_name="Input",
            info="The request to handle.",
        ),
        MultilineInput(
            name="system_prompt",
            display_name="Orchestrator Instructions",
            info="Optional. Replaces the default instructions for Supervisor and for the Parallel merge step.",
            value="",
        ),
        IntInput(
            name="max_iterations",
            display_name="Max Iterations",
            info="Supervisor only: the most LLM calls the orchestrator may make in one run.",
            value=10,
            advanced=True,
        ),
        IntInput(
            name="n_messages",
            display_name="Number of Chat History Messages",
            info="Number of earlier messages to include in orchestrator decisions and aggregate answers.",
            value=100,
            advanced=True,
        ),
        StrInput(
            name="solo_agent",
            display_name="Solo Agent",
            info=(
                "Leave empty. When set to an agent's name, the pattern is skipped and the input goes straight "
                "to that one agent. The evaluator sets this per run to score a single agent inside the flow."
            ),
            value="",
            advanced=True,
        ),
    ]

    outputs = [
        Output(display_name="Response", name="response", method="orchestrate"),
    ]

    # -- helpers ----------------------------------------------------------

    def _label(self) -> str:
        return (self.agent_name or "").strip() or "Orchestrator"

    def _llm(self) -> ConfiguredChatModel:
        model = self.model
        if not isinstance(model, ConfiguredChatModel):
            msg = f"{self._label()}: connect a Configured LLM block. The {self.pattern} pattern needs it."
            raise ValueError(msg)  # noqa: TRY004
        return model.with_agent_id(self._label())

    def _agent_tools(self) -> list:
        connected = self.agents
        if connected is None:
            connected = []
        if not isinstance(connected, list):
            connected = [connected]
        tools = []
        for item in connected:
            tools.extend(item if isinstance(item, list) else [item])
        tools = [tool for tool in tools if tool is not None]
        if not tools:
            msg = f"{self._label()}: connect at least one agent to the Agents port."
            raise ValueError(msg)
        # Langflow renames clashing tools by appending the block id, so compare the names people gave.
        names = [self._display(tool).lower() for tool in tools]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            msg = f"{self._label()}: agent names must be unique. Repeated: {', '.join(duplicates)}"
            raise ValueError(msg)
        return tools

    @staticmethod
    def _display(tool) -> str:
        return (tool.metadata or {}).get("coworkai_agent") or tool.name

    @staticmethod
    def _report(tool, task: str, raw) -> dict:
        """Normalise whatever a connected tool returned into an agent report."""
        value = unwrap_tool_output(raw)
        report = as_report(value)
        if report:
            return report
        label = (tool.metadata or {}).get("coworkai_agent") or tool.name
        return {"coworkai_agent": label, "input": task, "output": value if isinstance(value, str) else str(value),
                "tools_called": []}

    async def _call(self, tool, task: str, usage: TokenUsageCallbackHandler) -> dict:
        result = await tool.ainvoke(
            {"type": "tool_call", "name": tool.name, "args": {"input_value": task}, "id": f"call_{uuid.uuid4().hex[:12]}"},
            config={"callbacks": [usage]},
        )
        if isinstance(result, ToolMessage) and result.status == "error":
            msg = f"Agent '{self._display(tool)}' failed: {result.content}"
            raise RuntimeError(msg)
        return self._report(tool, task, result)

    @staticmethod
    def _step(tool_name: str, report: dict) -> ToolContent:
        return ToolContent(
            name=tool_name,
            tool_input={"input_value": report.get("input", "")},
            output=report,
            header={"title": f"Agent **{report.get('coworkai_agent', tool_name)}**", "icon": "Bot"},
        )

    async def _history(self) -> list:
        graph = self.graph
        current = self.input_value
        current_id = getattr(current, "id", None)
        history = await aget_agent_chat_history(
            session_id=graph.session_id,
            flow_id=getattr(graph, "flow_id", None),
            n_messages=self.n_messages,
            user_id=_safe_graph_user_id(self),
        )
        return [item for item in history if getattr(item, "id", None) != current_id]

    def _initial_messages(self, history: list, current=None) -> list:
        return build_initial_messages(
            input_value=self.input_value if current is None else current,
            chat_history=history,
        )

    def _live_message(self, text: str = "") -> Message:
        session_id = self.graph.session_id if hasattr(self, "graph") else None
        return Message(
            text=text,
            sender=MESSAGE_SENDER_AI,
            sender_name=self._label(),
            session_id=session_id,
            content_blocks=[],
            properties={"icon": "Network", "state": "partial"},
        )

    async def _publish(self, message: Message) -> Message:
        return await self.send_message(message, skip_db_update=True)

    async def _run_agent_step(self, tool, task: str, message: Message, usage, *, lock=None):
        async def add_pending():
            step = ToolContent(
                name=tool.name,
                tool_input={"input_value": task},
                header={"title": f"Calling **{self._display(tool)}**", "icon": "Bot"},
            )
            message.content_blocks.append(step)
            await self._publish(message)
            return step

        if lock:
            async with lock:
                step = await add_pending()
        else:
            step = await add_pending()

        started = time.perf_counter()
        report = await self._call(tool, task, usage)

        async def finish():
            step.output = report
            step.duration = int((time.perf_counter() - started) * 1000)
            step.header = {"title": f"Agent **{report.get('coworkai_agent', tool.name)}**", "icon": "Bot"}
            await self._publish(message)

        if lock:
            async with lock:
                await finish()
        else:
            await finish()
        return report, step

    # -- patterns ---------------------------------------------------------

    async def _run_solo(self, tools: list, task: str, message: Message, usage):
        wanted = (self.solo_agent or "").strip()
        by_name = {}
        for tool in tools:
            by_name[tool.name.lower()] = tool
            by_name[self._display(tool).lower()] = tool
            by_name[slugify(self._display(tool)).lower()] = tool
        tool = by_name.get(wanted.lower()) or by_name.get(slugify(wanted).lower())
        if tool is None:
            available = ", ".join(self._display(item) for item in tools)
            msg = f"{self._label()}: solo agent '{wanted}' is not connected. Connected agents: {available}"
            raise ValueError(msg)
        # "solo" lets the evaluator confirm the switch really took effect. If the tweak that sets
        # solo_agent stops matching this block, the flow would otherwise run its normal pattern
        # and be scored under one agent's name.
        report, step = await self._run_agent_step(tool, task, message, usage)
        report["solo"] = True
        return report["output"], [step]

    async def _run_sequential(self, tools: list, task: str, message: Message, usage):
        steps = []
        current = task
        for tool in tools:
            report, step = await self._run_agent_step(tool, current, message, usage)
            steps.append(step)
            current = report["output"]
        return current, steps

    async def _run_router(self, tools: list, task: str, history: list, message: Message, usage):
        names = [tool.name for tool in tools]
        listing = "\n".join(f"- {tool.name}: {tool.description}" for tool in tools)
        system = (
            "You route a request to the one agent best suited to handle it.\n"
            f"Agents:\n{listing}\n"
            f"Reply with exactly one of: {', '.join(names)}\n"
            "Reply with the name only."
        )
        reply = await self._llm().ainvoke(
            [SystemMessage(system), *self._initial_messages(history)], config={"callbacks": [usage]}
        )
        answer = (reply.content if isinstance(reply.content, str) else str(reply.content)).strip().lower()
        # Longest name first so "billing_support" is not mistaken for "billing".
        chosen = next((tool for tool in sorted(tools, key=lambda t: -len(t.name)) if tool.name.lower() in answer), None)
        if chosen is None:
            msg = f"{self._label()}: the router answered '{reply.content}', which is not one of: {', '.join(names)}"
            raise ValueError(msg)
        report, step = await self._run_agent_step(chosen, task, message, usage)
        return report["output"], [step]

    async def _run_parallel(self, tools: list, task: str, history: list, message: Message, usage):
        publish_lock = asyncio.Lock()
        runs = [
            asyncio.create_task(self._run_agent_step(tool, task, message, usage, lock=publish_lock)) for tool in tools
        ]
        try:
            results = await asyncio.gather(*runs)
        except BaseException:
            # Left running, the other agents would keep calling the model and update a removed message.
            for run in runs:
                run.cancel()
            await asyncio.gather(*runs, return_exceptions=True)
            raise
        reports, steps = zip(*results, strict=True)
        answers = "\n\n".join(f"[{report['coworkai_agent']}]\n{report['output']}" for report in reports)
        system = (self.system_prompt or "").strip() or DEFAULT_AGGREGATE_PROMPT
        merge_request = f"Request:\n{task}\n\nAnswers:\n{answers}"
        reply = await self._llm().ainvoke(
            [SystemMessage(system), *self._initial_messages(history, current=merge_request)],
            config={"callbacks": [usage]},
        )
        return (reply.content if isinstance(reply.content, str) else str(reply.content)), steps

    async def _run_supervisor(self, tools: list, task: str, history: list, message: Message, usage):
        system = (self.system_prompt or "").strip() or DEFAULT_SUPERVISOR_PROMPT
        max_calls = max(1, int(self.max_iterations or 10))

        class LiveAgentSteps(AsyncCallbackHandler):
            def __init__(callback_self):
                callback_self.by_name = {tool.name: tool for tool in tools}
                callback_self.pending = {}

            async def on_tool_start(callback_self, serialized, input_str, *, run_id, inputs=None, **kwargs):
                name = (serialized or {}).get("name") or kwargs.get("name") or "agent"
                tool = callback_self.by_name.get(name)
                if tool is None:
                    return
                label = self._display(tool)
                raw_input = inputs if isinstance(inputs, dict) else (
                    input_str if isinstance(input_str, dict) else {"input_value": str(input_str)}
                )
                step = ToolContent(
                    name=name,
                    tool_input=raw_input,
                    header={"title": f"Calling **{label}**", "icon": "Bot"},
                )
                message.content_blocks.append(step)
                callback_self.pending[str(run_id)] = (step, time.perf_counter(), tool, raw_input)
                await self._publish(message)

            async def on_tool_end(callback_self, output, *, run_id, **kwargs):
                pending = callback_self.pending.pop(str(run_id), None)
                if pending is None:
                    return
                step, started, tool, raw_input = pending
                task_sent = raw_input.get("input_value", "")
                report = self._report(tool, task_sent, output) if tool else {
                    "coworkai_agent": step.name or "agent", "input": task_sent,
                    "output": str(getattr(output, "content", output)), "tools_called": []}
                step.output = report
                step.duration = int((time.perf_counter() - started) * 1000)
                step.header = {"title": f"Agent **{report.get('coworkai_agent', step.name)}**", "icon": "Bot"}
                await self._publish(message)

        live = LiveAgentSteps()
        graph = create_agent(model=self._llm(), tools=tools, system_prompt=system)
        # Each iteration is one model step plus one tool step in the graph.
        result = await graph.ainvoke(
            {"messages": self._initial_messages(history)},
            config={"recursion_limit": 2 * max_calls + 1, "callbacks": [usage, live]},
        )

        by_name = {tool.name: tool for tool in tools}
        requested = {}
        steps = message.content_blocks
        final = ""
        for result_message in result["messages"]:
            if isinstance(result_message, AIMessage):
                for call in result_message.tool_calls:
                    requested[call["id"]] = call
                if isinstance(result_message.content, str) and result_message.content:
                    final = result_message.content
            elif isinstance(result_message, ToolMessage):
                call = requested.get(result_message.tool_call_id, {})
                name = result_message.name or call.get("name") or "tool"
                if name not in by_name:
                    continue
                task_sent = (call.get("args") or {}).get("input_value", "")
                tool = by_name.get(name)
                report = self._report(tool, task_sent, result_message) if tool else {
                    "coworkai_agent": name, "input": task_sent,
                    "output": str(result_message.content), "tools_called": []}
                # Live callback already published each completed agent call. Keep this
                # result pass only as a fallback for callback implementations that omit it.
                existing = next((step for step in steps if step.name == name and step.output is None), None)
                if existing is not None:
                    existing.output = report
                    existing.header = {"title": f"Agent **{report.get('coworkai_agent', name)}**", "icon": "Bot"}
                elif not any(step.name == name and step.output is not None for step in steps):
                    steps.append(self._step(name, report))
        return final, steps

    # -- output -----------------------------------------------------------

    async def orchestrate(self) -> Message:
        task = self.input_value
        task = task if isinstance(task, str) else getattr(task, "text", str(task))
        tools = self._agent_tools()
        history = await self._history()
        live_message = self._live_message()
        # Match AgentComponent: the first publication creates the one persistent chat row;
        # later updates reuse its ID and never add duplicate rows.
        live_message = await self.send_message(live_message)
        usage = TokenUsageCallbackHandler()

        try:
            if (self.solo_agent or "").strip():
                text, steps = await self._run_solo(tools, task, live_message, usage)
            elif self.pattern == SEQUENTIAL:
                text, steps = await self._run_sequential(tools, task, live_message, usage)
            elif self.pattern == ROUTER:
                text, steps = await self._run_router(tools, task, history, live_message, usage)
            elif self.pattern == PARALLEL:
                text, steps = await self._run_parallel(tools, task, history, live_message, usage)
            else:
                text, steps = await self._run_supervisor(tools, task, history, live_message, usage)
        except Exception:
            try:
                message_id = live_message.get_id()
                if message_id:
                    await delete_message(id_=message_id)
                await self._send_message_event(live_message, category="remove_message")
            except Exception:
                # Preserve the run error; cleanup is best-effort like AgentComponent's partial bubble cleanup.
                pass
            raise

        session_id = self.graph.session_id if hasattr(self, "graph") else None
        message = live_message
        message.text = text
        message.sender = MESSAGE_SENDER_AI
        message.sender_name = self._label()
        message.session_id = session_id
        message.content_blocks = steps
        message.properties.state = "complete"
        message.properties.icon = "Network"
        message.properties.usage = usage.get_usage()
        if message.get_id():
            message = await self._update_stored_message(message)
            await self._send_message_event(message)
        self._orchestration_result = message
        self.status = message
        return message
