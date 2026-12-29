from __future__ import annotations

import importlib.resources
import json
import re
import textwrap
import time
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Generator, Literal, Type

import yaml
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from ..context import CondenserBase, ContextBuilder, ObservationTrimmer, TokenBudget, content_text
from ..context.base import View
from ..core.errors import (
    AgentError,
    AgentExecutionError,
    AgentGenerationError,
    AgentMaxStepsError,
    AgentParsingError,
    AgentToolCallError,
    AgentToolExecutionError,
)
from ..core.monitor import AgentLogger, LogLevel, Monitor, Timing, TokenUsage
from ..memory.memory import (
    ActionStep,
    AgentMemory,
    CallbackRegistry,
    FinalAnswerStep,
    MemoryStep,
    PlanningStep,
    ReflectionStep,
    ReportStep,
    SystemPromptStep,
    TaskStep,
)
from ..model.models import BaseModel, agglomerate_stream_deltas
from ..model.schema import ChatMessage, ChatMessageStreamDelta, MessageRole
from ..state import CheckpointStore, RunState, RunStatus, SessionState
from ..state.state import ToolExecutionState, ToolExecutionStatus
from ..tool import PermissionManager, Tool, ToolDispatcher, ToolExecutor, ToolRegistry, validate_tool_arguments
from ..tool.result import ToolResult
from ..utils import is_valid_name, parse_json_if_needed, populate_template
from .schema import EMPTY_PROMPT_TEMPLATES, PromptTemplates

if TYPE_CHECKING:
    import PIL

YELLOW_HEX = "#FFD700"

_REFLECTION_PROMPT = """You are reviewing your own work before continuing a task.

Write ONE JSON object and nothing else:
{"on_track": true, "issues": ["..."], "verify_needed": false, "verify_actions": [], "need_replan": false}

- "issues": concrete problems visible in the recent steps (wrong results, repeated identical calls, dead ends).
- "verify_actions": tool calls, using ONLY tools actually available to you, that would check an issue;
  each item is {"tool": "...", "arguments": {...}, "why": "..."}. Empty list if nothing needs checking.
- "need_replan": true only if the current approach is failing and the plan must be rebuilt."""

_REPORT_PROMPT = """Write a short progress update for the human operator.
1-3 sentences: what has been done so far, what happens next, anything they should know.
Plain text only, based on the work so far — no speculation."""


@dataclass
class StepPolicy:
    """Decides what kind of step to run next: action / plan / reflect / report.

    L1 rules only — deterministic triggers over run-state, zero extra model
    calls. ``planning_interval`` is read from the agent at decision time (it
    stays a mutable agent attribute so hosts can suppress planning mid-run);
    it now acts as a CAP on the gap between plans, not a fixed metronome.
    Reflection and reporting are opt-in so existing behavior is unchanged.
    """

    reflect: bool = False
    reflect_on_errors: int = 2
    reflect_at_remaining: tuple[float, ...] = (0.5, 0.2)
    reflect_before_final: bool = True
    max_reflections: int = 3
    report_interval: int | None = None

    def decide(self, ctx: dict) -> str:
        forced = ctx["forced"]
        interval = ctx["planning_interval"]
        if forced == "plan" and interval is not None:
            return "plan"
        if self.reflect and forced == "reflect" and ctx["reflections_used"] < self.max_reflections:
            return "reflect"
        if interval is not None and (not ctx["planned"] or ctx["steps_since_plan"] >= interval):
            return "plan"
        if self.reflect and ctx["reflections_used"] < self.max_reflections:
            if (
                ctx["consecutive_errors"] >= self.reflect_on_errors
                or ctx["duplicate_call"]
                or ctx["milestone"] is not None
            ):
                return "reflect"
        if (
            self.report_interval is not None
            and ctx["has_reporter"]
            and ctx["step_number"] > 1
            and ctx["steps_since_report"] >= self.report_interval
        ):
            return "report"
        return "action"

#: Function-name grammar every OpenAI-compatible provider enforces on tools.
#: A managed agent's ``name`` is sent as a tool name, so it has to match.
_API_TOOL_NAME = re.compile(r"[A-Za-z0-9_-]+")


def _delegated_task_preview(arguments: Any, limit: int = 160) -> str:
    """The delegated task, shortened. This error lands in the CALLER's context:
    echoing a 13,000-character task back (tracked session) taught the caller
    nothing it did not write itself, and crowded out the actual cause."""
    task = arguments.get("task") if isinstance(arguments, dict) else arguments
    text = str(task or "")
    return text if len(text) <= limit else text[:limit] + "…"


@dataclass
class ToolCall:
    """A resolved tool call request: framework-owned, provider-independent."""

    name: str
    arguments: Any
    id: str

    def dict(self):
        return {"name": self.name, "arguments": self.arguments, "id": self.id}


@dataclass
class ActionOutput:
    output: Any
    is_final_answer: bool

@dataclass
class ToolOutput:
    id: str
    output: Any
    is_final_answer: bool
    observation: str
    tool_call: ToolCall
    #: Set when THIS call failed inside a parallel batch: the error is already
    #: part of ``observation`` (scoped to its own call id); the loop raises it
    #: as the step error after every sibling has reported.
    error: AgentError | None = None

class RunResult:
    output: Any | None
    state:Literal["success","max_steps_error"]
    steps:list[dict]
    token_usage:TokenUsage | None
    timing: Timing
    
    def __init__(self, output=None, state=None, steps=None, token_usage=None, timing=None, messages=None):
        # Handle deprecated 'messages' parameter
        if messages is not None:
            if steps is not None:
                raise ValueError("Cannot specify both 'messages' and 'steps' parameters. Use 'steps' instead.")
            steps = messages

        # Initialize with dataclass fields
        self.output = output
        self.state = state
        self.steps = steps
        self.token_usage = token_usage
        self.timing = timing

    @property
    def messages(self):
        return self.steps

    def dict(self):
        return {
            "output": self.output,
            "state": self.state,
            "steps": self.steps,
            "token_usage": self.token_usage.dict() if self.token_usage is not None else None,
            "timing": self.timing.dict(),
        }

class MultiStepAgent(ABC):
    def __init__(
        self,
        tools: list[Tool],
        model: BaseModel,
        prompt_templates: PromptTemplates | None = None,
        instructions: str | None = None,
        max_steps: int = 20,
        add_base_tools: bool = False,
        verbosity_level: LogLevel = LogLevel.INFO,
        managed_agents: list | None = None,
        step_callbacks: list[Callable] | dict[Type[MemoryStep], Callable | list[Callable]] | None = None,
        planning_interval: int | None = None,
        step_policy: StepPolicy | None = None,
        reporter: Callable[[str], None] | None = None,
        name: str | None = None,
        description: str | None = None,
        provide_run_summary: bool = False,
        final_answer_checks: list[Callable] | None = None,
        max_reply_continuations: int = 0,
        return_full_result: bool = False,
        tool_timeout: float | None = 30.0,
        permission_manager: PermissionManager | None = None,
        condenser: CondenserBase | None = None,
        observation_trimmer: ObservationTrimmer | None = None,
        token_budget: TokenBudget | None = None,
        checkpoint_store: CheckpointStore | None = None,
        session_id: str | None = None,
        tools_whitelist: set[str] | None = None,
        logger: AgentLogger | None = None,
    ):
        self.agent_name = self.__class__.__name__
        self.model = model
        self.prompt_templates = prompt_templates or EMPTY_PROMPT_TEMPLATES
        if prompt_templates is not None:
            missing_keys = set(EMPTY_PROMPT_TEMPLATES.keys()) - set(prompt_templates.keys())
            assert not missing_keys, (
                f"Some prompt templates are missing from your custom `prompt_templates`: {missing_keys}"
            )
            for key, value in EMPTY_PROMPT_TEMPLATES.items():
                if isinstance(value, dict):
                    for subkey in value.keys():
                        assert key in prompt_templates.keys() and (subkey in prompt_templates[key].keys()), (
                            f"Some prompt templates are missing from your custom `prompt_templates`: {subkey} under {key}"
                        )

        self.max_steps = max_steps
        self.step_number = 0
        self.planning_interval = planning_interval
        self.policy = step_policy or StepPolicy()
        self.reporter = reporter
        self.state: dict[str, Any] = {}
        self.name = self._validate_name(name)
        self.description = description
        self.provide_run_summary = provide_run_summary
        self.final_answer_checks = final_answer_checks if final_answer_checks is not None else []
        self.max_reply_continuations = max(0, int(max_reply_continuations))
        self.return_full_result = return_full_result
        self.instructions = instructions
        self._setup_managed_agents(managed_agents)
        # Validate names before registration: the ValueError for duplicates
        # covers tools AND managed agents, and must fire before the registry
        # would raise its own ToolDefinitionError.
        self._validate_tools_and_managed_agents(tools, managed_agents)
        if tools_whitelist is not None:
            # Role-based tool subsets (M8 workers): remove anything outside the
            # whitelist from the tools list BEFORE registration so the registry,
            # permissions and prompt all reflect the reduced surface.
            tools = [t for t in tools if t.name in tools_whitelist]
        self._setup_tools(tools, add_base_tools)

        self.task: str | None = None
        self.memory = AgentMemory(self.system_prompt)

        # Context engine (M3): the model sees the (possibly condensed, trimmed)
        # rolling view built by ContextBuilder, never raw memory. Without any
        # context-engine part the legacy full-history path is used.
        self.condenser = condenser
        self.observation_trimmer = observation_trimmer
        self.token_budget = token_budget
        if condenser is not None or observation_trimmer is not None or token_budget is not None:
            self._context_builder = ContextBuilder(
                condenser=condenser,
                trimmer=observation_trimmer,
                budget=token_budget,
                model=model,
            )
            # The budget is the condenser's HARD pressure signal: token
            # pressure must trigger condensation before the request goes out.
            if token_budget is not None and condenser is not None:
                condenser.budget = token_budget
        else:
            self._context_builder = None

        # Persistence (M4). None keeps the pre-M4 in-memory-only behavior.
        # Session identity is agent-instance-scoped: multiple run() calls on the
        # same agent share one session, unless an explicit session_id continues
        # an existing one.
        self.checkpoint_store = checkpoint_store
        self.session_id = session_id if session_id is not None else str(uuid.uuid4())
        self.session_created_at = time.time()
        self.current_run_id: str | None = None
        self._run_start_time: float | None = None

        if logger is None:
            self.logger = AgentLogger(level=verbosity_level)
        else:
            self.logger = logger

        self.monitor = Monitor(self.model, self.logger)
        # Tool runtime (M2): registry -> dispatcher(permissions) -> executor.
        self.permission_manager = permission_manager if permission_manager is not None else PermissionManager()
        self.tool_executor = ToolExecutor(timeout=tool_timeout, logger=self.logger)
        self.tool_dispatcher = ToolDispatcher(
            registry=self.tool_registry,
            permission_manager=self.permission_manager,
            executor=self.tool_executor,
            logger=self.logger,
        )
        self._setup_step_callbacks(step_callbacks)
        self.stream_outputs = False

    def _setup_managed_agents(self, managed_agents: list | None)->None:
        self.managed_agents = {}
        if managed_agents is not None:
            for agent in managed_agents:
                if not isinstance(agent, MultiStepAgent):
                    raise ValueError(
                        f"Managed agent must be an instance of MultiStepAgent, got {type(agent).__name__}"
                    )
                if agent.name is None:
                    raise ValueError("Managed agent must have a name.")
                if not _API_TOOL_NAME.fullmatch(agent.name):
                    # Fail at build time with the real cause: the name goes to the
                    # provider as a tool name, and a non-ASCII one ("编码专家")
                    # otherwise surfaces as an opaque HTTP 400 on the first step.
                    raise ValueError(
                        f"Managed agent name {agent.name!r} is sent to the model provider as a tool "
                        "name and must match ^[A-Za-z0-9_-]+$ (ASCII letters, digits, '_' and '-'). "
                        "Use an ASCII identifier as `name` and put the display text in `description`."
                    )
                self.managed_agents[agent.name] = agent
            for agent in self.managed_agents.values():
                agent.inputs = {
                    "task": {"type": "string", "description": "Long detailed description of the task."},
                    "additional_args": {
                        "type": "object",
                        "description": "Dictionary of extra inputs to pass to the managed agent, e.g. images, dataframes, or any other contextual data it may need.",
                        "nullable": True,
                    },
                }
                agent.output_type = "string"

    def _setup_tools(self, tools: list[Tool], add_base_tools: bool) -> None:
        # The registry is the single tool store (M2); `self.tools` stays as its
        # live view for prompt rendering and managed-agent wiring.
        self.tool_registry = ToolRegistry()
        self.tool_registry.register_tools(tools)
        if add_base_tools:
            pass
        self.tools = self.tool_registry.tools

    def _validate_tools_and_managed_agents(self, tools: list[Tool], managed_agents: list | None) -> None:
        tool_and_managed_agent_names = [tool.name for tool in tools]
        if managed_agents is not None:
            tool_and_managed_agent_names += [agent.name for agent in managed_agents]
        if self.name:
            tool_and_managed_agent_names.append(self.name)
        if len(tool_and_managed_agent_names) != len(set(tool_and_managed_agent_names)):
            raise ValueError(
                "Each tool or managed_agent should have a unique name! You passed these duplicate names: "
                f"{[name for name in tool_and_managed_agent_names if tool_and_managed_agent_names.count(name) > 1]}"
            )

    def _setup_step_callbacks(self, step_callbacks):
        # Initialize step callbacks registry
        self.step_callbacks = CallbackRegistry()
        if step_callbacks:
            # Register callbacks list only for ActionStep for backward compatibility
            if isinstance(step_callbacks, list):
                for callback in step_callbacks:
                    self.step_callbacks.register(ActionStep, callback)
            # Register callbacks dict for specific step classes
            elif isinstance(step_callbacks, dict):
                for step_cls, callbacks in step_callbacks.items():
                    if not isinstance(callbacks, list):
                        callbacks = [callbacks]
                    for callback in callbacks:
                        self.step_callbacks.register(step_cls, callback)
            else:
                raise ValueError("step_callbacks must be a list or a dict")
        # Register monitor update_metrics for ActionStep and PlanningStep, so that monitor
        # totals include planning tokens, consistent with RunResult.token_usage
        self.step_callbacks.register(ActionStep, self.monitor.update_metrics)
        self.step_callbacks.register(PlanningStep, self.monitor.update_metrics)
        self.step_callbacks.register(ReflectionStep, self.monitor.update_metrics)
        self.step_callbacks.register(ReportStep, self.monitor.update_metrics)

    @abstractmethod
    def initialize_system_prompt(self) -> str:
        """To be implemented in child classes"""
        ...

    def __call__(self, task: str, additional_args: dict | None = None, **kwargs) -> Any:
        """Agent-as-tool: managed agents are handed to the model like tools
        (``inputs``/``output_type`` are assigned in ``_setup_managed_agents``),
        so the class has to be callable for a delegation to actually run.

        Every delegation is a self-contained subtask, hence a fresh run."""
        kwargs.pop("sanitize_inputs_outputs", None)
        result = self.run(task=task, additional_args=additional_args, reset=True, return_full_result=True)
        return result.output
    @property
    def system_prompt(self)-> str:
        return self.initialize_system_prompt()

    @system_prompt.setter
    def system_prompt(self, value: str):
        raise AttributeError(
            """The 'system_prompt' property is read-only. Use 'self.prompt_templates["system_prompt"]' instead."""
        )

    def _validate_name(self, name: str | None) -> str | None:
        if name is not None and not is_valid_name(name):
            raise ValueError(f"Agent name '{name}' must be a valid Python identifier and not a reserved keyword.")
        return name

    def run(
        self,
        task: str,
        stream: bool = False,
        reset: bool = True,
        images: list["PIL.Image.Image"] | None = None,
        additional_args: dict | None = None,
        max_steps: int | None = None,
        return_full_result: bool | None = None,
    ) -> Any | RunResult:

        max_steps = max_steps or self.max_steps
        self.task = task
        self.interrupt_switch = False
        if additional_args:
            self.state.update(additional_args)
            self.task += f"""
            You have been provided with these additional arguments, that you can access directly using the keys as variables:
            {str(additional_args)}."""

        self.memory.system_prompt = SystemPromptStep(system_prompt=self.system_prompt)
        if reset:
            self.memory.reset()
            self.monitor.reset()
            if self._context_builder is not None:
                self._context_builder.reset()

        self.logger.log_task(
            content=self.task.strip(),
            subtitle=f"{type(self.model).__name__} - {(self.model.model_id if hasattr(self.model, 'model_id') else '')}",
            level=LogLevel.INFO,
            title=self.name if hasattr(self, "name") else None,
        )
        self.memory.steps.append(TaskStep(task=self.task, task_images=images))

        # Checkpoint point ①: the run is a persistable entity from its first
        # second. TaskStep is event-stream row 0; the run row says RUNNING.
        if self.checkpoint_store is not None:
            self.current_run_id = str(uuid.uuid4())
            self._run_start_time = time.time()
            self._append_checkpoint_step(self.memory.steps[0])
            self._checkpoint_progress()
            # Session identity persists before the first run: last_run_id may
            # still point at an earlier run (reset=False continuation).
            self.checkpoint_store.save_session(self._build_session_state())

        if getattr(self, "python_executor", None):
            self.python_executor.send_variables(variables=self.state)
            self.python_executor.send_tools({**self.tools, **self.managed_agents})

        if stream:
            # The steps are returned as they are executed through a generator to iterate on.
            return self._run_stream(task=self.task, max_steps=max_steps, images=images)

        run_start_time = time.time()
        try:
            steps = list(self._run_stream(task=self.task, max_steps=max_steps, images=images))
        except BaseException as e:
            # Checkpoint point ⑤ (failure exit): implementation-level errors
            # (AgentGenerationError) and real crashes must leave an ERROR row,
            # not a dangling RUNNING one. A run already finalized (PAUSED by
            # the interrupt path) keeps its status — pause is terminal intent.
            if self.checkpoint_store is not None and self.current_run_id is not None:
                existing = self.checkpoint_store.get(self.current_run_id)
                if existing is None or existing.status is RunStatus.RUNNING:
                    self._checkpoint_terminal(RunStatus.ERROR, error=f"{type(e).__name__}: {e}")
            raise

        # Outputs are returned only at the end. We only look at the last step.
        assert isinstance(steps[-1], FinalAnswerStep)
        output = steps[-1].output

        # Checkpoint point ⑤ (success exit): SUCCESS or MAX_STEPS_ERROR
        # depending on how the loop terminated (same semantics as RunResult.state).
        if self.checkpoint_store is not None and self.current_run_id is not None:
            if self.memory.steps and isinstance(getattr(self.memory.steps[-1], "error", None), AgentMaxStepsError):
                terminal_status = RunStatus.MAX_STEPS_ERROR
            else:
                terminal_status = RunStatus.SUCCESS
            self._checkpoint_terminal(terminal_status)

        return_full_result = return_full_result if return_full_result is not None else self.return_full_result
        if return_full_result:
            total_input_tokens = 0
            total_output_tokens = 0
            correct_token_usage = True
            for step in self.memory.steps:
                if isinstance(step, (ActionStep, PlanningStep)):
                    if step.token_usage is None:
                        correct_token_usage = False
                        break
                    else:
                        total_input_tokens += step.token_usage.input_tokens
                        total_output_tokens += step.token_usage.output_tokens
            if correct_token_usage:
                token_usage = TokenUsage(input_tokens=total_input_tokens, output_tokens=total_output_tokens)
            else:
                token_usage = None

            if self.memory.steps and isinstance(getattr(self.memory.steps[-1], "error", None), AgentMaxStepsError):
                state = "max_steps_error"
            else:
                state = "success"

            step_dicts = self.memory.get_full_steps()

            return RunResult(
                output=output,
                token_usage=token_usage,
                steps=step_dicts,
                timing=Timing(start_time=run_start_time, end_time=time.time()),
                state=state,
            )

        return output

    def resume(
        self,
        run_id: str,
        stream: bool = False,
        max_steps: int | None = None,
        return_full_result: bool | None = None,
    ) -> Any | RunResult:
        """Resume a persisted run from its checkpoint (M4).

        Rebuilds memory + context view + cursor from the event stream, then
        continues the loop under a FRESH run row (same session). Replay guard:
        tool calls recorded as SUCCEEDED/DENIED/TIMEOUT are not re-executed —
        their effects are already visible in the rebuilt observations, so the
        model sees the outcomes instead of repeating the calls.
        """
        if self.checkpoint_store is None:
            raise ValueError("resume() requires a checkpoint_store; construct the agent with one.")
        run = self.checkpoint_store.get(run_id)
        if run is None:
            raise ValueError(f"No persisted run '{run_id}' in the checkpoint store.")
        if run.status not in (RunStatus.PAUSED, RunStatus.RUNNING):
            raise ValueError(
                f"Run '{run_id}' is terminal ({run.status.value}); only paused or "
                "crash-interrupted (running) runs can be resumed."
            )

        # 1-2. Rehydrate the event stream into a fresh AgentMemory.
        self.task = run.task
        self.memory = AgentMemory(self.system_prompt)
        self.memory.steps = self.checkpoint_store.load_steps(run_id, rehydrate=True)
        self.monitor.reset()

        # 3. Rebuild the rolling context view: the steps in the stream ARE the
        # already-condensed history; the cursor says where sync left off.
        if self._context_builder is not None:
            self._context_builder.reset()
            self._context_builder._view = View(
                steps=list(self.memory.steps),
                summary=run.context_view.summary,
                summary_offset=run.context_view.summary_offset,
                condensation=run.context_view.condensation,
            )
            self._context_builder._synced_step_count = run.viewed_step_count

        # 4-5. Continue the loop under a FRESH run row (same session): the old
        # row stays as the pause/crash audit record. Replay guard: SUCCEEDED /
        # DENIED / TIMEOUT calls are already visible in the rebuilt
        # observations — the model sees outcomes, never replays side effects.
        self.current_run_id = None  # force run() to issue a fresh run row
        return self.run(
            task=run.task,
            stream=stream,
            reset=False,  # memory/view were just rebuilt — do not wipe them
            max_steps=max_steps,
            return_full_result=return_full_result,
        )

    def _checkpoint_terminal(self, status: RunStatus, error: str | None = None) -> None:
        """Checkpoint point ⑤: persist the terminal status before run() returns.

        The FinalAnswerStep is not part of the event stream (it is the run's
        output, not a history step) — the terminal run row IS its durable form.
        """
        if self.checkpoint_store is None or self.current_run_id is None:
            return
        view, cursor = self._current_view_and_cursor()
        self.checkpoint_store.save_run(
            RunState(
                run_id=self.current_run_id,
                session_id=self.session_id,
                task=self.task or "",
                status=status,
                steps_number=len(self.memory.steps),
                steps=self.memory.steps,
                context_view=view,
                viewed_step_count=cursor,
                token_usage=self.monitor.get_total_token_counts(),
                timing=Timing(start_time=self._run_start_time or time.time(), end_time=time.time()),
                error=error,
            )
        )
        # Checkpoint point ⑥: the session survives the run — context snapshot
        # plus the pointer for "resume this session's latest run".
        self.checkpoint_store.save_session(self._build_session_state())

    def _checkpoint_interrupted(self) -> None:
        """Checkpoint point ④: cancellation/pause — persist PAUSED before the
        interrupt error propagates, so the run can be resumed later."""
        if self.checkpoint_store is None or self.current_run_id is None:
            return
        view, cursor = self._current_view_and_cursor()
        self.checkpoint_store.save_run(
            RunState(
                run_id=self.current_run_id,
                session_id=self.session_id,
                task=self.task or "",
                status=RunStatus.PAUSED,
                steps_number=len(self.memory.steps),
                steps=self.memory.steps,
                context_view=view,
                viewed_step_count=cursor,
                token_usage=self.monitor.get_total_token_counts(),
                timing=Timing(start_time=self._run_start_time or time.time()),
                error="interrupted",
            )
        )

    def _run_stream(
        self, task: str, max_steps: int, images: list["PIL.Image.Image"] | None = None
    ) -> Generator[
        ActionStep | PlanningStep | ReflectionStep | ReportStep | FinalAnswerStep | ChatMessageStreamDelta
    ]:
        self.step_number = 1
        returned_final_answer = False
        self._planned_this_run = False
        self._steps_since_plan = 0
        self._steps_since_report = 0
        self._consecutive_errors = 0
        self._reflections_used = 0
        self._milestones_reflected = set()
        self._pending_milestone = None
        self._pre_final_reflect_done = False
        self._force_reflection = False
        self._force_plan = False
        self._seen_calls = set()
        self._last_duplicate_call = False
        while not returned_final_answer and self.step_number <= max_steps:
            if self.interrupt_switch:
                # Checkpoint point ④: persist PAUSED before propagating, so a
                # cancelled run is resumable instead of vanishing.
                self._checkpoint_interrupted()
                raise AgentError("Agent interrupted.", self.logger)

            # Meta decision: what kind of round to run (plan / reflect / report /
            # action). Meta steps do not consume the step budget — only action
            # steps do, exactly as planning never did.
            decision = self.policy.decide(self._policy_context(max_steps))

            if decision == "plan":
                planning_start_time = time.time()
                planning_step = None
                for element in self._generate_planning_step(
                    task, is_first_step=len(self.memory.steps) == 1, step=self.step_number
                ):  # Don't use the attribute step_number here, because there can be steps from previous runs
                    yield element
                    planning_step = element
                assert isinstance(planning_step, PlanningStep)  # Last yielded element should be a PlanningStep
                planning_end_time = time.time()
                planning_step.timing = Timing(
                    start_time=planning_start_time,
                    end_time=planning_end_time,
                )
                self._finalize_step(planning_step)
                self.memory.steps.append(planning_step)
                if self.checkpoint_store is not None:
                    self._append_checkpoint_step(planning_step)
                    self._checkpoint_progress()
                self._planned_this_run = True
                self._steps_since_plan = 0

            elif decision == "reflect":
                reflection_step = self._generate_reflection_step(task, max_steps)
                self._finalize_step(reflection_step)
                self.memory.steps.append(reflection_step)
                if self.checkpoint_store is not None:
                    self._append_checkpoint_step(reflection_step)
                    self._checkpoint_progress()
                yield reflection_step
                self._reflections_used += 1
                self._consecutive_errors = 0
                self._last_duplicate_call = False
                self._force_reflection = False
                if self._pending_milestone is not None:
                    self._milestones_reflected.add(self._pending_milestone)
                    self._pending_milestone = None
                if isinstance(reflection_step.reflection, dict) and reflection_step.reflection.get("need_replan"):
                    self._force_plan = True

            elif decision == "report":
                report_step = self._generate_report_step(task)
                self._finalize_step(report_step)
                self.memory.steps.append(report_step)
                if self.checkpoint_store is not None:
                    self._append_checkpoint_step(report_step)
                    self._checkpoint_progress()
                yield report_step
                self._steps_since_report = 0

            # Start action step!
            action_step_start_time = time.time()
            action_step = ActionStep(
                step_number=self.step_number,
                timing=Timing(start_time=action_step_start_time),
                observations_images=images,
            )
            self.logger.log_rule(f"Step {self.step_number}", level=LogLevel.INFO)
            try:
                for output in self._step_stream(action_step):
                    # Yield all
                    yield output

                    if isinstance(output, ActionOutput) and output.is_final_answer:
                        if (
                            self.policy.reflect
                            and self.policy.reflect_before_final
                            and self.final_answer_checks
                            and not self._pre_final_reflect_done
                            and self._reflections_used < self.policy.max_reflections
                        ):
                            self._pre_final_reflect_done = True
                            self._force_reflection = True
                            draft = content_text(output.output).strip()
                            action_step.observations = (
                                (action_step.observations + "\n" if action_step.observations else "")
                                + "Final answer withheld: your draft was:\n"
                                + draft[:2000]
                                + "\nReflect on it now — verify the key claims with tools if needed — "
                                "then give your final answer again."
                            )
                            continue
                        final_answer = output.output
                        self.logger.log(
                            Text(f"Final answer: {final_answer}", style=f"bold {YELLOW_HEX}"),
                            level=LogLevel.INFO,
                        )

                        if self.final_answer_checks:
                            self._validate_final_answer(final_answer)
                        returned_final_answer = True
                        action_step.is_final_answer = True

            except AgentGenerationError as e:
                # Agent generation errors are not caused by a Model error but an implementation error: so we should raise them and exit.
                raise e
            except AgentError as e:
                # Other AgentError types are caused by the Model, so we should log them and iterate.
                action_step.error = e
            finally:
                # Flag budget exhaustion BEFORE finalizing so callbacks and the monitor
                # observe it, and yield each action step exactly once.
                if (
                    not returned_final_answer
                    and self.step_number == max_steps
                    and action_step.error is None
                ):
                    action_step.error = AgentMaxStepsError(
                        f"Max steps {max_steps} reached without a final answer.", self.logger
                    )
                self._finalize_step(action_step)
                self.memory.steps.append(action_step)
                if self.checkpoint_store is not None:
                    self._append_checkpoint_step(action_step)
                    self._checkpoint_progress()
                yield action_step
                if action_step.error is not None:
                    self._consecutive_errors += 1
                else:
                    self._consecutive_errors = 0
                duplicate = False
                for tc in action_step.tool_calls or []:
                    signature = (
                        tc.name,
                        json.dumps(parse_json_if_needed(tc.arguments), sort_keys=True, default=str),
                    )
                    if signature in self._seen_calls:
                        duplicate = True
                    self._seen_calls.add(signature)
                self._last_duplicate_call = duplicate
                self._steps_since_plan += 1
                self._steps_since_report += 1
                self.step_number += 1

        if not returned_final_answer:
            # The loop only exits without a final answer when the step budget is exhausted.
            final_answer = self._handle_max_steps_reached(task)
        final_answer_step = FinalAnswerStep(final_answer)
        self._finalize_step(final_answer_step)
        yield final_answer_step

    def _policy_context(self, max_steps: int) -> dict:
        remaining = (max_steps - self.step_number + 1) / max_steps
        milestone = next(
            (
                f
                for f in self.policy.reflect_at_remaining
                if remaining <= f and f not in self._milestones_reflected
            ),
            None,
        )
        self._pending_milestone = milestone
        return {
            "planning_interval": self.planning_interval,
            "planned": self._planned_this_run,
            "steps_since_plan": self._steps_since_plan,
            "steps_since_report": self._steps_since_report,
            "consecutive_errors": self._consecutive_errors,
            "duplicate_call": self._last_duplicate_call,
            "milestone": milestone,
            "reflections_used": self._reflections_used,
            "forced": "reflect" if self._force_reflection else "plan" if self._force_plan else None,
            "has_reporter": self.reporter is not None,
            "step_number": self.step_number,
        }

    def _generate_reflection_step(self, task: str, max_steps: int) -> ReflectionStep:
        start_time = time.time()
        input_messages = [
            ChatMessage(role=MessageRole.SYSTEM, content=[{"type": "text", "text": _REFLECTION_PROMPT}]),
            *self.write_memory_to_messages(summary_mode=True),
            ChatMessage(
                role=MessageRole.USER,
                content=[{"type": "text", "text": (
                    f"Task:\n{task}\n\nRemaining steps: {max_steps - self.step_number + 1} of {max_steps}. "
                    "Review the history above — especially the latest steps — and reply with the JSON object only."
                )}],
            ),
        ]
        response = self.model.generate(input_messages)
        raw = content_text(response.content or "").strip()
        reflection: dict | str = raw
        try:
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end > start:
                reflection = json.loads(raw[start : end + 1])
        except Exception:
            reflection = raw
        return ReflectionStep(
            model_input_messages=input_messages,
            model_output_message=ChatMessage(role=MessageRole.ASSISTANT, content=raw),
            reflection=reflection,
            timing=Timing(start_time=start_time, end_time=time.time()),
            token_usage=response.token_usage,
        )

    def _generate_report_step(self, task: str) -> ReportStep:
        start_time = time.time()
        input_messages = [
            ChatMessage(role=MessageRole.SYSTEM, content=[{"type": "text", "text": _REPORT_PROMPT}]),
            *self.write_memory_to_messages(summary_mode=True),
            ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": f"Task:\n{task}"}]),
        ]
        response = self.model.generate(input_messages)
        report = content_text(response.content or "").strip()
        if self.reporter is not None:
            try:
                self.reporter(report)
            except Exception as e:
                self.logger.log(f"reporter failed: {e}", level=LogLevel.DEBUG)
        return ReportStep(
            report=report,
            timing=Timing(start_time=start_time, end_time=time.time()),
            token_usage=response.token_usage,
        )

    def _substitute_state_variables(self, arguments: Any) -> Any:
        """Replace argument values that reference state variables with their values."""
        if isinstance(arguments, dict):
            return {
                key: (self.state[value] if isinstance(value, str) and value in self.state else value)
                for key, value in arguments.items()
            }
        if isinstance(arguments, str) and arguments in self.state:
            return self.state[arguments]
        return arguments

    def _handle_max_steps_reached(self, task: str) -> Any:
        """Ask the model for a best-effort final answer once the step budget is exhausted."""
        final_answer = self.model.generate(
            [
                ChatMessage(
                    role=MessageRole.USER,
                    content=[{"type": "text", "text": self.prompt_templates["final_answer"]["pre_messages"]}],
                ),
                *self.write_memory_to_messages(summary_mode=True),
                ChatMessage(
                    role=MessageRole.USER,
                    content=[
                        {
                            "type": "text",
                            "text": populate_template(
                                self.prompt_templates["final_answer"]["post_messages"],
                                variables={"task": task},
                            ),
                        }
                    ],
                ),
            ]
        )
        final_answer = final_answer.content
        self.logger.log(
            Text(f"Max steps reached: {self.max_steps}, so returning {final_answer}.", style="bold red"),
            level=LogLevel.ERROR,
        )
        return final_answer

    def _validate_final_answer(self, final_answer: Any):
        for check_function in self.final_answer_checks:
            try:
                assert check_function(final_answer, self.memory, agent=self)
            except Exception as e:
                raise AgentError(f"Check {check_function.__name__} failed with error: {e}", self.logger)

    def _finalize_step(self, memory_step: ActionStep | PlanningStep | FinalAnswerStep):
        if not isinstance(memory_step, FinalAnswerStep):
            memory_step.timing.end_time = time.time()
        self.step_callbacks.callback(memory_step, agent=self)

    # ------------------------------------------------------------------
    # Persistence (M4)
    # ------------------------------------------------------------------

    def _build_session_state(self) -> SessionState:
        """Assemble the session-level state from agent attributes (M4)."""
        import pyagent

        return SessionState(
            session_id=self.session_id,
            created_at=self.session_created_at,
            context=self.state,
            last_run_id=self.current_run_id,
            metadata={
                "agent_name": self.agent_name,
                "model_id": getattr(self.model, "model_id", None),
                "max_steps": self.max_steps,
                "tools": sorted(self.tools.keys()),
                "managed_agents": sorted(self.managed_agents.keys()),
                "pyagent_version": pyagent.__version__,
            },
        )

    def _current_view_and_cursor(self) -> tuple[View, int]:
        """The rolling context view and its memory-consumption cursor.

        The cursor is ALWAYS in memory.steps row units — it records how far
        the event stream has been consumed into the view, and is unaffected
        by condensation (a condensed view of 3 steps can have cursor 87).
        """
        if self._context_builder is not None:
            return self._context_builder.view, self._context_builder._synced_step_count
        # No context engine: the view is the full history, nothing condensed.
        return View(steps=list(self.memory.steps)), len(self.memory.steps)

    def _append_checkpoint_step(self, step: ActionStep | PlanningStep | TaskStep) -> None:
        """Persist one event-stream row right after memory.steps.append.

        The index is the row number (len-1 after append), NOT the loop step
        number — planning steps occupy rows without occupying loop rounds.
        """
        self.checkpoint_store.append_step(
            self.current_run_id, self.session_id, len(self.memory.steps) - 1, step
        )

    def _checkpoint_progress(self) -> None:
        """Checkpoint point ②: after each step is finalized and appended.

        Order matters: the steps row (data) is written by _append_checkpoint_step
        before this run-row upsert (cursor), so a crash in between leaves a
        cursor that UNDER-counts reality — never one pointing past existing rows.
        """
        if self.checkpoint_store is None or self.current_run_id is None:
            return
        view, cursor = self._current_view_and_cursor()
        self.checkpoint_store.save_run(
            RunState(
                run_id=self.current_run_id,
                session_id=self.session_id,
                task=self.task or "",
                status=RunStatus.RUNNING,
                steps_number=len(self.memory.steps),
                steps=self.memory.steps,
                context_view=view,
                viewed_step_count=cursor,
                token_usage=self.monitor.get_total_token_counts(),
                timing=Timing(start_time=self._run_start_time or time.time()),
                error=None,
            )
        )

    def write_memory_to_messages(
        self,
        summary_mode: bool = False,
    ) -> list[ChatMessage]:
        if self._context_builder is not None:
            # M3: single composition point — sync/condense → trim → render → budget check.
            return self._context_builder.build(self.memory, summary_mode=summary_mode)
        messages = self.memory.system_prompt.to_messages(summary_mode=summary_mode)
        for memory_step in self.memory.steps:
            messages.extend(memory_step.to_messages(summary_mode=summary_mode))
        return messages
    
    def _generate_planning_step(self, task, is_first_step: bool, step: int)-> Generator[ChatMessageStreamDelta | PlanningStep]:
        start_time = time.time()
        if is_first_step:
            input_messages = [
                ChatMessage(
                    role=MessageRole.USER,
                    content=[
                        {
                            "type": "text",
                            "text": populate_template(
                                self.prompt_templates["planning"]["initial_plan"],
                                variables={"task": task, "tools": self.tools, "managed_agents": self.managed_agents},
                            ),
                        }
                    ],
                )
            ]
            if self.stream_outputs and hasattr(self.model, "generate_stream"):
                plan_message_content = ""
                output_stream = self.model.generate_stream(input_messages, stop_sequences=["<end_plan>"])  # type: ignore
                input_tokens, output_tokens = 0, 0
                with Live("", console=self.logger.console, vertical_overflow="visible") as live:
                    for event in output_stream:
                        if event.content is not None:
                            plan_message_content += event.content
                            live.update(Markdown(plan_message_content))
                            if event.token_usage:
                                input_tokens = event.token_usage.input_tokens
                                output_tokens += event.token_usage.output_tokens
                        yield event
            else:
                plan_message = self.model.generate(input_messages, stop_sequences=["<end_plan>"])
                plan_message_content = plan_message.content
                input_tokens, output_tokens = 0, 0
                if plan_message.token_usage:
                    input_tokens = plan_message.token_usage.input_tokens
                    output_tokens = plan_message.token_usage.output_tokens
            plan = textwrap.dedent(
                f"""Here are the facts I know and the plan of action that I will follow to solve the task:\n```\n{plan_message_content}\n```"""
            )

        else:
            memory_messages = self.write_memory_to_messages(summary_mode = True)
            plan_update_pre = ChatMessage(
                role=MessageRole.SYSTEM,
                content=[
                    {
                        "type": "text",
                        "text": populate_template(
                            self.prompt_templates["planning"]["update_plan_pre_messages"], variables={"task": task}
                        ),
                    }
                ],
            )
            plan_update_post = ChatMessage(
                role=MessageRole.USER,
                content=[
                    {
                        "type": "text",
                        "text": populate_template(
                            self.prompt_templates["planning"]["update_plan_post_messages"],
                            variables={
                                "task": task,
                                "tools": self.tools,
                                "managed_agents": self.managed_agents,
                                "remaining_steps": (self.max_steps - step),
                            },
                        ),
                    }
                ],
            )
            input_messages = [plan_update_pre] + memory_messages + [plan_update_post]
            if self.stream_outputs and hasattr(self.model, "generate_stream"):
                plan_message_content = ""
                input_tokens, output_tokens = 0, 0
                with Live("", console=self.logger.console, vertical_overflow="visible") as live:
                    for event in self.model.generate_stream(
                        input_messages,
                        stop_sequences=["<end_plan>"],
                    ):  # type: ignore
                        if event.content is not None:
                            plan_message_content += event.content
                            live.update(Markdown(plan_message_content))
                            if event.token_usage:
                                input_tokens = event.token_usage.input_tokens
                                output_tokens += event.token_usage.output_tokens
                        yield event
            else:
                plan_message = self.model.generate(input_messages, stop_sequences=["<end_plan>"])
                plan_message_content = plan_message.content
                input_tokens, output_tokens = 0, 0
                if plan_message.token_usage:
                    input_tokens = plan_message.token_usage.input_tokens
                    output_tokens = plan_message.token_usage.output_tokens
            plan = textwrap.dedent(
                f"""I still need to solve the task I was given:\n```\n{self.task}\n```\n\nHere are the facts I know and my new/updated plan of action to solve the task:\n```\n{plan_message_content}\n```"""
            )
        log_headline = "Initial plan" if is_first_step else "Updated plan"
        self.logger.log(Rule(f"[bold]{log_headline}", style="orange"), Text(plan), level=LogLevel.INFO)
        yield PlanningStep(
            model_input_messages=input_messages,
            plan=plan,
            model_output_message=ChatMessage(role=MessageRole.ASSISTANT, content=plan_message_content),
            token_usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            timing=Timing(start_time=start_time, end_time=time.time()),
        )

    def _step_stream(
        self, memory_step: ActionStep
    ) -> Generator[ChatMessageStreamDelta | ToolCall | ToolOutput | ActionOutput]:
        """
        Perform one step in the ReAct framework: the agent thinks, acts, and observes the result.
        Yields ChatMessageStreamDelta during the run if streaming is enabled.
        At the end, yields either None if the step is not final, or the final answer.
        """
        raise NotImplementedError("This method should be implemented in child classes")

class ToolCallingAgent(MultiStepAgent):
    def __init__(
        self,
        tools: list[Tool],
        model: BaseModel,
        prompt_templates: PromptTemplates | None = None,
        planning_interval: int | None = None,
        stream_outputs: bool = False,
        max_tool_threads: int | None = None,
        **kwargs,
    ):
        prompt_templates = prompt_templates or yaml.safe_load(
            # Pin the encoding: read_text() otherwise falls back to the locale
            # encoding (GBK/cp936 on Chinese Windows) and chokes on the UTF-8
            # em-dashes inside the yaml prompts.
            importlib.resources.files("pyagent.prompts")
            .joinpath("toolcalling_agent.yaml")
            .read_text(encoding="utf-8")
        )
        super().__init__(
            tools=tools,
            model=model,
            prompt_templates=prompt_templates,
            planning_interval=planning_interval,
            **kwargs,
        )
        # Streaming setup
        self.stream_outputs = stream_outputs
        if self.stream_outputs and not hasattr(self.model, "generate_stream"):
            raise ValueError(
                "`stream_outputs` is set to True, but the model class implements no `generate_stream` method."
            )
        # Tool calling setup
        self.max_tool_threads = max_tool_threads

    @property
    def tools_and_managed_agents(self):
        """Returns a combined list of tools and managed agents."""
        return list(self.tools.values()) + list(self.managed_agents.values())

    def initialize_system_prompt(self) -> str:
        system_prompt = populate_template(
            self.prompt_templates["system_prompt"],
            variables={
                "tools": self.tools,
                "managed_agents": self.managed_agents,
                "custom_instructions": self.instructions,
            },
        )
        return system_prompt

    def _step_stream(
        self, memory_step: ActionStep
    ) -> Generator[ChatMessageStreamDelta | ToolCall | ToolOutput | ActionOutput]:
        memory_step.model_input_messages = self.write_memory_to_messages().copy()

        # A reply the step has to reject — empty, or a "final answer" the
        # checks turn down ("Now I'll write the tests." with no tool call) —
        # used to END the step as an error and cost a whole step of the budget.
        # Models that narrate before every action lost a third to a half of
        # their run that way (tracked: 25 of 80 coordinator steps, 35 of 80
        # coder steps). With ``max_reply_continuations`` the model is re-prompted
        # inside the SAME step instead; the budget only pays for what it did.
        nudges: list[ChatMessage] = []
        for attempt in range(self.max_reply_continuations + 1):
            chat_message = yield from self._generate_reply(
                memory_step, [*memory_step.model_input_messages, *nudges])
            if chat_message.tool_calls:
                for tool_call in chat_message.tool_calls:
                    tool_call.function.arguments = self._normalize_tool_arguments(tool_call)
                final_answer, got_final_answer = None, False
                for output in self.process_tool_calls(chat_message, memory_step):
                    yield output
                yield ActionOutput(output=final_answer, is_final_answer=got_final_answer)
                return

            reply = content_text(chat_message.content).strip()
            rejection: str | None = None
            if not reply:
                rejection = (
                    "Model returned an empty reply. Either call a tool to continue "
                    "working, or provide a substantive final answer."
                )
            elif self.final_answer_checks:
                try:
                    self._validate_final_answer(chat_message.content)
                except AgentError as e:
                    rejection = str(e)
            if rejection is None or attempt >= self.max_reply_continuations:
                if rejection is not None and not reply:
                    raise AgentParsingError(rejection, self.logger)
                # A non-empty reply is yielded as the final answer: the caller
                # re-runs the checks, so a still-rejected one is recorded as a
                # step error exactly as before.
                yield ActionOutput(output=chat_message.content, is_final_answer=True)
                return
            # Same shape the model sees for an errored step, minus the lost step.
            nudges.append(ChatMessage(
                role=MessageRole.TOOL_RESPONSE,
                content=[{"type": "text", "text": (
                    f"Error:\n{rejection}\nNow let's retry: take care not to repeat previous errors! "
                    "If you have retried several times, try a completely different approach."
                )}],
            ))

    def _generate_reply(
        self, memory_step: ActionStep, input_messages: list[ChatMessage]
    ) -> Generator[ChatMessageStreamDelta, None, ChatMessage]:
        """One model call for ``memory_step``: yields the stream deltas as they
        arrive and returns the reply. Records it on the step; token usage adds
        up over in-step continuations."""
        try:
            if self.stream_outputs and hasattr(self.model, "generate_stream"):
                output_stream = self.model.generate_stream(
                    input_messages,
                    stop_sequences=["Observation:", "Calling tools:"],
                    tools_to_call_from=self.tools_and_managed_agents,
                )

                chat_message_stream_deltas: list[ChatMessageStreamDelta] = []
                with Live("", console=self.logger.console, vertical_overflow="visible") as live:
                    for event in output_stream:
                        chat_message_stream_deltas.append(event)
                        live.update(
                            Markdown(agglomerate_stream_deltas(chat_message_stream_deltas).render_as_markdown())
                        )
                        yield event
                chat_message = agglomerate_stream_deltas(chat_message_stream_deltas)

            else:
                chat_message: ChatMessage = self.model.generate(
                    input_messages,
                    stop_sequences=["Observation:", "Calling tools:"],
                    tools_to_call_from=self.tools_and_managed_agents,
                )
                self.logger.log_markdown(
                    content=str(chat_message.content or chat_message.raw or ""),
                    title="Output message of the LLM:",
                    level=LogLevel.DEBUG,
                )
        except Exception as e:
            raise AgentGenerationError(f"Error while generating output:\n{e}", self.logger) from e

        memory_step.model_input_messages = input_messages
        memory_step.model_output_message = chat_message
        memory_step.model_output = chat_message.content
        usage = chat_message.token_usage
        if usage is not None and memory_step.token_usage is not None:
            usage = TokenUsage(
                input_tokens=usage.input_tokens + memory_step.token_usage.input_tokens,
                output_tokens=usage.output_tokens + memory_step.token_usage.output_tokens,
                cached_tokens=usage.cached_tokens + memory_step.token_usage.cached_tokens,
            )
        memory_step.token_usage = usage
        return chat_message

    def _normalize_tool_arguments(self, tool_call: ChatMessageToolCall) -> Any:
        """Parsed arguments for one requested call, with the provider quirk that
        wraps them in the calling envelope undone: ``{"arguments": {"command":
        ...}}``. Recovered only when unambiguous — the single key is literally
        ``arguments`` and the target does not itself take an ``arguments`` input
        (five such calls failed in a tracked session; the model lost a step to
        each before "fixing its nesting mistake")."""
        arguments = parse_json_if_needed(tool_call.function.arguments)
        target = self.tools.get(tool_call.function.name) or self.managed_agents.get(tool_call.function.name)
        if (
            isinstance(arguments, dict)
            and set(arguments) == {"arguments"}
            and isinstance(arguments["arguments"], dict)
            and "arguments" not in (getattr(target, "inputs", None) or {})
        ):
            return arguments["arguments"]
        return arguments


    def process_tool_calls(
        self, chat_message: ChatMessage, memory_step: ActionStep
    ) -> Generator[ToolCall | ToolOutput]:

        parallel_calls: list[ToolCall] = []
        assert chat_message.tool_calls is not None
        for chat_tool_call in chat_message.tool_calls:
            tool_call = ToolCall(
                name=chat_tool_call.function.name, arguments=chat_tool_call.function.arguments, id=chat_tool_call.id
            )
            yield tool_call
            parallel_calls.append(tool_call)

        # Helper function to process a single tool call
        def process_single_tool_call(tool_call: ToolCall) -> ToolOutput:
            tool_name = tool_call.name
            tool_arguments = tool_call.arguments or {}
            self.logger.log(
                Panel(Text(f"Calling tool: '{tool_name}' with arguments: {tool_arguments}")),
                level=LogLevel.INFO,
            )
            tool_call_result = self.execute_tool_call(tool_name, tool_arguments, call_id=tool_call.id)
        
            observation = str(tool_call_result).strip()
            self.logger.log(
                f"Observations: {observation.replace('[', '|')}",  # escape potential rich-tag-like components
                level=LogLevel.INFO,
            )
            is_final_answer = False  # Plan B: tools never end the run; only a no-tool-call reply does.

            return ToolOutput(
                id=tool_call.id,
                output=tool_call_result,
                is_final_answer=is_final_answer,
                observation=observation,
                tool_call=tool_call,
            )

        # Process tool calls in parallel
        outputs = {}
        first_error: AgentError | None = None

        def collect(tool_call: ToolCall, run: Callable[[], ToolOutput]) -> ToolOutput:
            """One failing call must not swallow its siblings: the failure is
            recorded against its OWN call id and the batch keeps going. The
            first error is re-raised once every result is in, so the step
            still ends as an error step (same contract as a single failing
            call) — but with every sibling observation preserved on it."""
            nonlocal first_error
            try:
                return run()
            except AgentError as error:
                if first_error is None:
                    first_error = error
                return ToolOutput(
                    id=tool_call.id,
                    output=None,
                    is_final_answer=False,
                    observation=f"Error for call {tool_call.id} ({tool_call.name}): {error}",
                    tool_call=tool_call,
                    error=error,
                )

        if len(parallel_calls) == 1:
            # If there's only one call, process it directly
            tool_call = parallel_calls[0]
            tool_output = process_single_tool_call(tool_call)
            outputs[0] = tool_output
            yield tool_output
        else:
            # If multiple tool calls, process them in parallel
            with ThreadPoolExecutor(self.max_tool_threads) as executor:
                futures = {}
                for index, tool_call in enumerate(parallel_calls):
                    ctx = copy_context()
                    futures[executor.submit(ctx.run, process_single_tool_call, tool_call)] = index
                for future in as_completed(futures):
                    tool_call = parallel_calls[futures[future]]
                    tool_output = collect(tool_call, future.result)
                    outputs[futures[future]] = tool_output
                    yield tool_output

        memory_step.tool_calls = parallel_calls
        memory_step.observations = memory_step.observations or ""
        for tool_output in [outputs[k] for k in sorted(outputs.keys())]:
            memory_step.observations += tool_output.observation + "\n"
        memory_step.observations = (
            memory_step.observations.rstrip("\n") if memory_step.observations else memory_step.observations
        )
        if first_error is not None:
            raise first_error

    def _checkpoint_tool_execution(
        self,
        call_id: str,
        tool_name: str,
        arguments: dict | str,
        result: "ToolResult | None",
        status: ToolExecutionStatus,
    ) -> None:
        """Checkpoint point ③: persist one tool call's lifecycle state.

        First cut: a single row at the terminal state (the in-flight
        EXECUTING row matters once side-effecting tools arrive in M5 — resume
        then needs to know a call was cut mid-execution). Errors raised into
        the loop are recorded as their own statuses so resume can distinguish
        'already ran' from 'was rejected' from 'crashed'.
        """
        if self.checkpoint_store is None or self.current_run_id is None:
            return
        self.checkpoint_store.save_tool_execution(
            ToolExecutionState(
                call_id=call_id,
                run_id=self.current_run_id,
                tool_name=tool_name,
                arguments=arguments,
                status=status,
                result=result,
                timing=Timing(start_time=time.time()),
            ),
            step_number=self.step_number,
        )

    def execute_tool_call(self, tool_name: str, arguments: dict[str, str] | str, call_id: str | None = None) -> Any:
        """Route a model-requested tool call through the tool runtime (M2).

        Managed agents keep the direct call path (formalized in the multi-agent
        milestone); real tools go through ToolDispatcher: validate arguments,
        check permissions, execute with timeout. Every failure comes back as a
        normalized ToolResult whose error we raise into the loop's error model.
        """
        arguments = self._substitute_state_variables(arguments)
        effective_call_id = call_id or str(uuid.uuid4())

        if tool_name in self.managed_agents:
            tool = self.managed_agents[tool_name]
            try:
                validate_tool_arguments(tool, arguments)
            except (ValueError, TypeError) as e:
                if self.checkpoint_store is not None:
                    self._checkpoint_tool_execution(
                        effective_call_id, tool_name, arguments, None, ToolExecutionStatus.FAILED
                    )
                raise AgentToolCallError(str(e), self.logger) from e
            try:
                output = tool(**arguments) if isinstance(arguments, dict) else tool(arguments)
                if self.checkpoint_store is not None:
                    self._checkpoint_tool_execution(
                        effective_call_id,
                        tool_name,
                        arguments,
                        ToolResult(
                            tool_name=tool_name, call_id=effective_call_id, output=output, duration=0.0
                        ),
                        ToolExecutionStatus.SUCCEEDED,
                    )
                return output
            except Exception as e:
                if self.checkpoint_store is not None:
                    self._checkpoint_tool_execution(
                        effective_call_id, tool_name, arguments, None, ToolExecutionStatus.FAILED
                    )
                raise AgentToolExecutionError(
                    f"Error executing request to team member '{tool_name}' with task "
                    f"'{_delegated_task_preview(arguments)}': {e}\n"
                    "Please try again or request to another team member",
                    self.logger,
                ) from e

        result = self.tool_dispatcher.dispatch(tool_name, arguments, call_id=effective_call_id)
        if self.checkpoint_store is not None:
            status = (
                ToolExecutionStatus.DENIED
                if result.denied
                else ToolExecutionStatus.TIMEOUT
                if result.timed_out
                else ToolExecutionStatus.FAILED
                if result.error is not None
                else ToolExecutionStatus.SUCCEEDED
            )
            self._checkpoint_tool_execution(effective_call_id, tool_name, arguments, result, status)
        if result.error is not None:
            raise result.error
        return result.output
