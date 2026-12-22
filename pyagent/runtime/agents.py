from __future__ import annotations

import importlib.resources
import textwrap
import time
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

from ..context import CondenserBase, ContextBuilder, ObservationTrimmer, TokenBudget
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
    SystemPromptStep,
    TaskStep,
)
from ..model.models import BaseModel, agglomerate_stream_deltas
from ..model.schema import ChatMessage, ChatMessageStreamDelta, MessageRole
from ..tool import PermissionManager, Tool, ToolDispatcher, ToolExecutor, ToolRegistry, validate_tool_arguments
from ..utils import is_valid_name, parse_json_if_needed, populate_template
from .schema import EMPTY_PROMPT_TEMPLATES, PromptTemplates

if TYPE_CHECKING:
    import PIL

YELLOW_HEX = "#FFD700"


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
        name: str | None = None,
        description: str | None = None,
        provide_run_summary: bool = False,
        final_answer_checks: list[Callable] | None = None,
        return_full_result: bool = False,
        tool_timeout: float | None = 30.0,
        permission_manager: PermissionManager | None = None,
        condenser: CondenserBase | None = None,
        observation_trimmer: ObservationTrimmer | None = None,
        token_budget: TokenBudget | None = None,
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
        self.state: dict[str, Any] = {}
        self.name = self._validate_name(name)
        self.description = description
        self.provide_run_summary = provide_run_summary
        self.final_answer_checks = final_answer_checks if final_answer_checks is not None else []
        self.return_full_result = return_full_result
        self.instructions = instructions
        self._setup_managed_agents(managed_agents)
        # Validate names before registration: the ValueError for duplicates
        # covers tools AND managed agents, and must fire before the registry
        # would raise its own ToolDefinitionError.
        self._validate_tools_and_managed_agents(tools, managed_agents)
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

    @abstractmethod
    def initialize_system_prompt(self) -> str:
        """To be implemented in child classes"""
        ...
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

        if getattr(self, "python_executor", None):
            self.python_executor.send_variables(variables=self.state)
            self.python_executor.send_tools({**self.tools, **self.managed_agents})

        if stream:
            # The steps are returned as they are executed through a generator to iterate on.
            return self._run_stream(task=self.task, max_steps=max_steps, images=images)

        run_start_time = time.time()
        steps = list(self._run_stream(task=self.task, max_steps=max_steps, images=images))

        # Outputs are returned only at the end. We only look at the last step.
        assert isinstance(steps[-1], FinalAnswerStep)
        output = steps[-1].output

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

    def _run_stream(
        self, task: str, max_steps: int, images: list["PIL.Image.Image"] | None = None
    ) -> Generator[ActionStep | PlanningStep | FinalAnswerStep | ChatMessageStreamDelta]:
        self.step_number = 1
        returned_final_answer = False
        while not returned_final_answer and self.step_number <= max_steps:
            if self.interrupt_switch:
                raise AgentError("Agent interrupted.", self.logger)

            # Run a planning step if scheduled
            if self.planning_interval is not None and (
                self.step_number == 1 or (self.step_number - 1) % self.planning_interval == 0
            ):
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
                yield action_step
                self.step_number += 1

        if not returned_final_answer:
            # The loop only exits without a final answer when the step budget is exhausted.
            final_answer = self._handle_max_steps_reached(task)
        final_answer_step = FinalAnswerStep(final_answer)
        self._finalize_step(final_answer_step)
        yield final_answer_step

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
        memory_messages = self.write_memory_to_messages()

        input_messages = memory_messages.copy()
        memory_step.model_input_messages = input_messages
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
            memory_step.model_output_message = chat_message
            memory_step.model_output = chat_message.content
            memory_step.token_usage = chat_message.token_usage
        except Exception as e:
            raise AgentGenerationError(f"Error while generating output:\n{e}", self.logger) from e
        
        if chat_message.tool_calls:
            # Tool-calling step: execute every requested tool and append observations.
            for tool_call in chat_message.tool_calls:
                tool_call.function.arguments = parse_json_if_needed(tool_call.function.arguments)
            final_answer, got_final_answer = None, False
            for output in self.process_tool_calls(chat_message, memory_step):
                yield output
        else:
            # Plan B termination: a reply without tool calls IS the final answer.
            if chat_message.content is None:
                raise AgentParsingError(
                    "Model returned neither tool calls nor content, cannot terminate the run.", self.logger
                )
            final_answer = chat_message.content
            got_final_answer = True
        yield ActionOutput(
            output=final_answer,
            is_final_answer=got_final_answer,
        )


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
                    tool_output = future.result()
                    outputs[futures[future]] = tool_output
                    yield tool_output

        memory_step.tool_calls = parallel_calls
        memory_step.observations = memory_step.observations or ""
        for tool_output in [outputs[k] for k in sorted(outputs.keys())]:
            memory_step.observations += tool_output.observation + "\n"
        memory_step.observations = (
            memory_step.observations.rstrip("\n") if memory_step.observations else memory_step.observations
        )

    def execute_tool_call(self, tool_name: str, arguments: dict[str, str] | str, call_id: str | None = None) -> Any:
        """Route a model-requested tool call through the tool runtime (M2).

        Managed agents keep the direct call path (formalized in the multi-agent
        milestone); real tools go through ToolDispatcher: validate arguments,
        check permissions, execute with timeout. Every failure comes back as a
        normalized ToolResult whose error we raise into the loop's error model.
        """
        arguments = self._substitute_state_variables(arguments)

        if tool_name in self.managed_agents:
            tool = self.managed_agents[tool_name]
            try:
                validate_tool_arguments(tool, arguments)
            except (ValueError, TypeError) as e:
                raise AgentToolCallError(str(e), self.logger) from e
            try:
                return tool(**arguments) if isinstance(arguments, dict) else tool(arguments)
            except Exception as e:
                raise AgentToolExecutionError(
                    f"Error executing request to team member '{tool_name}' with arguments {str(arguments)}: {e}\n"
                    "Please try again or request to another team member",
                    self.logger,
                ) from e

        result = self.tool_dispatcher.dispatch(tool_name, arguments, call_id=call_id or "")
        if result.error is not None:
            raise result.error
        return result.output
