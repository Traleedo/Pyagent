"""WorkspaceAgent: a ToolCallingAgent assembled by the workspace, with the two
fixes/choices the workbench needs — without touching pyagent/.

1. Generic system prompt (role + tools + operator instructions) instead of the
   coding-agent's workspace template.
2. ``_append_checkpoint_step`` override: the framework's run() writes
   ``memory.steps[0]`` as the first row of EVERY run; with multi-turn chat
   (``reset=False``) that duplicates the FIRST-EVER task step into the new
   run's event stream. Writing ``memory.steps[-1]`` is equivalent for every
   existing call site (the caller always appends the step right before) and
   fixes the multi-turn row.

Also keeps a quiet rich console: UI state comes from the event stream, not
from console rendering.
"""

from __future__ import annotations

import importlib.resources
import io
import re

import yaml
from rich.console import Console

from pyagent.context import CondenserBase, ObservationTrimmer, TokenBudget
from pyagent.core.errors import AgentError
from pyagent.core.monitor import AgentLogger, LogLevel
from pyagent.memory.memory import ActionStep
from pyagent.model.models import BaseModel
from pyagent.runtime.agents import StepPolicy, ToolCallingAgent
from pyagent.runtime.schema import PromptTemplates
from pyagent.state import CheckpointStore
from pyagent.tool import PermissionManager, Tool

_QUIET_CONSOLE = Console(file=io.StringIO(), quiet=True, force_terminal=False)

#: First-person markers of work that is ABOUT to happen rather than done —
#: replies that ANNOUNCE instead of act end the run prematurely. They are
#: bounced back through the standard error-feedback channel (same idea as the
#: coding agent's intent gate, kept generic for any workspace role).
_INTENT_PATTERN = re.compile(
    r"(我会|我将|我来|我这就|我马上|我准备|我打算|我先|我再|我继续|我开始|我改用|我换成|让我们?"
    r"|(现在|接下来|下一步|然后|随后|接着|之后|下面)(我)?(来|去|开始|继续|将|会|准备|打算)"
    r"|(下一步|接下来|之后|随后)(是|为)(编写|实现|修复|运行|测试|检查|查看|读取|创建|添加|处理|补全|完善"
    r"|重构|安装|验证|确认|调整|更新|删除|迁移|构建|写|改)"
    r"|i\s*(will|'ll|am going to|'m going to)|\blet me\b|\blet'?s\b|\bi (now )?(proceed|continue)\b)",
    re.IGNORECASE,
)

#: Sequencing openers at the START of a sentence. Enumerating full phrases
#: ("现在查看/现在读取/接下来实现…") never converges — the opener is the
#: robust signal; whether the sentence REPORTS or merely ANNOUNCES is decided
#: by the markers below.
_ANNOUNCE_OPENERS = re.compile(
    r"^(现在|接下来|接着|然后|下面|首先|其次|马上|先|再|同时|此外|下一步|随后|之后|最后"
    r"|now|next|then|first|second|finally|lastly|after that)",
    re.IGNORECASE,
)
#: Chinese markers of a sentence that reports, explains or recommends instead
#: of announcing the next action (perfective 了/已, result words, descriptive
#: copulas, suggestions).
_REPORTS = re.compile(
    r"(了|已|完成|通过|成功|可用|可以|能够|即可|位于|如下|结果|总结|报告|清单|✅|✔"
    r"|由|是|为|有|包括|包含|等于|属于|指|表示|叫做|建议|推荐|请你|需要你|欢迎)"
)
#: An English sentence with a subject right after the opener ("Finally, all
#: tests pass") is a statement; an imperative has none ("Then run the tests").
_EN_STATEMENT_SUBJECTS = re.compile(
    r"^(?:now|next|then|first|second|finally|lastly|after that)\b[\s,:.-]*"
    r"(i|we|you|it|this|that|these|those|the|a|an|all|there|here|each|both|some|my|our|its|every"
    r"|what|everything|nothing)\b",
    re.IGNORECASE,
)
#: The framework's own planning preamble echoed back as an "answer": the model
#: copied the prompt it was shown instead of doing the work.
_PLANNING_ECHO = re.compile(
    r"^(i still need to solve the task|here are the facts i know|you still need to solve the task"
    r"|我(仍|还)需要解决)",
    re.IGNORECASE,
)
#: Nothing but a BARE action — an instruction to itself, not a report ("读一下
#: users 路由，确认缺口。"). It has no first-person marker and no sequencing
#: adverb, so the rules above never saw it: a worker ended a whole delegation
#: with that sentence and the coordinator had to delegate the work again.
#: A softened verb ("…一下") is an announcement on its own; a bare verb counts
#: only when an object follows it (so "创建用户需要…" — a statement about a
#: compound — is left alone).
_BARE_ACTION = re.compile(
    r"^(?:就|先|再|也|然后|接着|现在|接下来|下面)?(?:我)?(?:来)?"
    r"(?:(?:读|看|查看|检查|确认|核对|跑|测试|试|梳理|对比)一?下"
    r"|(?:读取|查看|检查|确认|核对|运行|测试|验证|修复|实现|编写|创建|新建|添加|删除|更新|调整|重构|安装|构建"
    r"|打开|调用|继续|尝试|使用|采用|改为|换成|补上|补全|梳理|对比)(?=[\s：:，,、`a-zA-Z_./（(]|$))"
)
_BOUNCE_MESSAGE = (
    "This reply reads like a PLAN for next actions, not a final answer. "
    "Perform the actions with tool calls now, and only reply with a "
    "summary of what you ACTUALLY did once the work is done. If this truly "
    "is your complete answer, restate it as a direct conclusion WITHOUT a "
    "sequencing opener (现在/接下来/首先/then/next…)."
)
_BOUNCE_MESSAGE_STRONG = (
    "You have replied WITHOUT tool calls {n} times in a row while announcing "
    "the next action; every such reply is bounced back and costs a step. In "
    "THIS reply either call the tools that do the work, or — if the task is "
    "really finished — write the final summary as plain statements of what "
    "was done, WITHOUT a sequencing opener (现在/接下来/首先/then/next…)."
)
_PLANNING_ECHO_MESSAGE = (
    "That reply copied the planning prompt instead of doing the work. Call "
    "the tools that carry out the plan now; reply with text only once the "
    "task is finished."
)
#: A stubborn model must not burn the whole step budget on bounced replies.
_MAX_CONSECUTIVE_BOUNCES = 4
#: Signals that a reply reports ACCOMPLISHMENTS (vs. announcing work).
_RESULT_SIGNALS = re.compile(
    r"(已完成|已创建|已写入|已修复|已通过|已建立|全部完成|测试通过"
    r"|总结|结果|报告|清单|计划|如下|✅)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?])|(?<=\.)(?=\s|$)|\n+")
_TAIL_CHARS = 300
#: A bare action only counts as an announcement while the reply (or its last
#: sentence) stays short — a long text that merely opens with a verb is a report.
_BARE_ACTION_MAX_CHARS = 160
#: What turns a verb-led sentence into a STATEMENT. Deliberately narrower than
#: ``_REPORTS``: its single characters and result words sit inside nouns and
#: purpose clauses ("路**由**", "确认全部**通过**") and excused the very
#: announcements this rule exists for.
_STATEMENT_MARKERS = re.compile(
    r"(了|已|完成|成功|可用|可以|能够|即可|位于|如下|结果|总结|报告|清单|✅|✔"
    r"|等于|属于|叫做|建议|推荐|请你|需要你|欢迎|没有|无|不会|不能|不允许)"
)


def _is_bare_action(sentence: str) -> bool:
    """``sentence`` says what to do next and nothing about what was done."""
    sentence = sentence.strip()
    return (
        len(sentence) < _BARE_ACTION_MAX_CHARS
        and _BARE_ACTION.match(sentence) is not None
        and not _STATEMENT_MARKERS.search(sentence)
    )


def _last_sentence(text: str) -> str:
    """The final sentence of a reply — where an announcement sits ("…。现在我来检查…")."""
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text) if p and p.strip()]
    return parts[-1][-_TAIL_CHARS:] if parts else ""


def _trailing_bounces(memory) -> int:
    """Bounced text-only replies at the tail of the step history."""
    count = 0
    for step in reversed(list(getattr(memory, "steps", None) or [])):
        if isinstance(step, ActionStep) and not step.tool_calls and step.error is not None and step.model_output:
            count += 1
        else:
            break
    return count


def _final_answer_not_a_plan(final_answer, memory, agent) -> bool:
    text = final_answer if isinstance(final_answer, str) else str(final_answer)
    stripped = text.strip()
    head = stripped[:160]
    if _PLANNING_ECHO.match(stripped[:80]):
        raise AssertionError(_PLANNING_ECHO_MESSAGE)

    # A stubborn model must not burn the whole step budget on bounced replies:
    # the wording escalates, and after several strikes in a row the text is
    # accepted as the (honest) final answer.
    bounces = _trailing_bounces(memory)

    def refuse() -> None:
        if bounces >= 2:
            raise AssertionError(_BOUNCE_MESSAGE_STRONG.format(n=bounces + 1))
        raise AssertionError(_BOUNCE_MESSAGE)

    if bounces < _MAX_CONSECUTIVE_BOUNCES:
        if _INTENT_PATTERN.search(head):
            refuse()
        # "现在查看 X 的完整内容。" — announces the next action and stops. Short
        # replies led by a sequencing adverb are announcements, not answers —
        # unless the sentence reports or explains ("现在可以通过 uvicorn 启动。").
        if (_ANNOUNCE_OPENERS.match(stripped[:6]) and len(stripped) < 240
                and not _REPORTS.search(stripped) and not _EN_STATEMENT_SUBJECTS.match(stripped)):
            refuse()
        # "读一下 users 路由，确认缺口。" — a bare action with no marker the
        # rules above look for; it ends a delegation as if it were a report.
        if _is_bare_action(stripped):
            refuse()
        # The announcement often follows a status line ("依赖已安装。现在我来检查…",
        # "Core layers written. Now schemas…"), so judge the LAST sentence too.
        tail = _last_sentence(stripped)
        if _INTENT_PATTERN.search(tail) or _is_bare_action(tail) or (
                _ANNOUNCE_OPENERS.match(tail[:12])
                and not _REPORTS.search(tail)
                and not _EN_STATEMENT_SUBJECTS.match(tail)
        ):
            refuse()
    # Session task list still has open items and the reply carries no
    # accomplishment signal → premature ending. The todo state is a much
    # stronger "work remains" signal than any phrase pattern.
    store = getattr(agent, "_workspace_todo_store", None)
    if store is not None:
        try:
            items = store.read()
        except Exception:
            items = []
        open_items = [i for i in items if i.get("status") != "completed"]
        if open_items and not _RESULT_SIGNALS.search(stripped[:400]):
            raise AssertionError(
                f"This reply ends the run while the session task list still has "
                f"{len(open_items)} unfinished item(s). Continue with tool calls "
                "until they are done (keep the list updated via todo_write), then "
                "reply with an answer reporting what was actually accomplished."
            )
    return True


def _load_default_prompts() -> dict:
    """The framework's shipped prompt yaml (UTF-8 pinned, same as the runtime's
    own loader — locale fallback chokes on the em-dashes on Chinese Windows)."""
    raw = (
        importlib.resources.files("pyagent.prompts")
        .joinpath("toolcalling_agent.yaml")
        .read_text(encoding="utf-8")
    )
    return yaml.safe_load(raw)


class _AgentInterrupted(AgentError):
    """Raised by the interrupt proxy; carries the wording the chat consumer
    maps to the interrupt path ("interrupted")."""


def _interrupted(agent) -> bool:
    """This agent's own switch, or its parent's: 停止 must reach the workers and
    sub-agents running on behalf of the agent the operator stopped (they are
    linked through ``interrupt_parent`` by the factory)."""
    if getattr(agent, "interrupt_switch", False):
        return True
    parent = getattr(agent, "interrupt_parent", None)
    return parent is not None and bool(getattr(parent, "interrupt_switch", False))


class _InterruptibleModel:
    """Per-agent model proxy: aborts an in-flight provider stream the moment
    ``interrupt_switch`` flips, instead of letting 停止 wait out the whole
    generation (tens of seconds for long answers).

    Before raising it checkpoints the run as PAUSED (the same state the
    framework's own loop-top interrupt writes) — without this the abort
    unwinds as a generation error and the run row would stay RUNNING
    ("crash-ambiguous") instead of cleanly resumable."""

    def __init__(self, inner: BaseModel, agent: "WorkspaceAgent"):
        self._inner = inner
        self._agent = agent

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _check_interrupt(self) -> None:
        if _interrupted(self._agent):
            try:
                self._agent._checkpoint_interrupted()
            except Exception:
                pass  # a checkpoint write failure must not block the abort
            raise _AgentInterrupted("Agent interrupted.", self._agent.logger)

    def generate(self, *args, **kwargs):
        self._check_interrupt()
        return self._inner.generate(*args, **kwargs)

    def generate_stream(self, *args, **kwargs):
        self._check_interrupt()
        for event in self._inner.generate_stream(*args, **kwargs):
            self._check_interrupt()  # abort between deltas: pause is instant
            yield event


SYSTEM_PROMPT_TEMPLATE = """You are {{ agent_name }}, an agent in the PyAgent Workspace.
{% if agent_description %}Role: {{ agent_description }}
{% endif %}
{% if custom_instructions %}Operator instructions (highest priority):
{{ custom_instructions }}

{% endif %}Available tools:
{%- for tool in tools.values() %}
- {{ tool.to_tool_calling_prompt() }}
{%- endfor %}
{%- if managed_agents %}

Team members you can delegate to (call them like tools). Each member runs its
OWN full agent loop and replies with its final answer; it sees NOTHING of this
conversation, so the task you pass must be completely self-contained (goal,
relevant paths, constraints, expected output). Delegate a whole, verifiable
subtask rather than one small step, and check what each member reports:
{%- for worker in managed_agents.values() %}
- {{ worker.name }}{% if worker.display_name and worker.display_name != worker.name %} ({{ worker.display_name }}){% endif %}: {{ worker.description or "no description" }}
{%- endfor %}
Members are bound to you because this work is meant to be DELEGATED: hand
each subtask to the member whose role matches (see the descriptions above)
instead of doing that work yourself — a coding task goes to the coder, a
review to the reviewer. Your own steps are reading files, keeping the todo
list, and verifying what members report.
{%- endif %}

Working rules:
1. Solve the task with the tools you have; call a tool whenever action is needed.
2. NEVER reply with an empty message. End the run only with a substantive
   final answer that reports what you did and the result.
3. A reply WITHOUT tool calls is your FINAL answer and ends the run. Never end
   a reply by announcing what you will do next ("I will now…", "Let me…",
   "现在我来…", "接下来…") — if work remains, make the tool calls in that same
   reply. Finish the whole task before answering with plain text.
4. Create and edit files ONLY with write_file / edit_file / apply_patch — never
   by echoing text through the shell (quoting and escaping make that
   unreliable and waste steps). Use shell only to run commands (tests, builds,
   installers); a multi-line script is written to a file first, then run.
"""


class WorkspaceAgent(ToolCallingAgent):
    """A workspace-configured agent instance (one per active chat session)."""

    def __init__(
        self,
        *,
        name: str,
        display_name: str = "",
        description: str = "",
        instructions: str = "",
        tools: list[Tool],
        model: BaseModel,
        permission_manager: PermissionManager | None = None,
        checkpoint_store: CheckpointStore | None = None,
        session_id: str | None = None,
        condenser: CondenserBase | None = None,
        observation_trimmer: ObservationTrimmer | None = None,
        token_budget: TokenBudget | None = None,
        max_steps: int = 40,
        tool_timeout: float = 60.0,
        managed_agents: list | None = None,
        planning_interval: int = 0,
        step_policy: StepPolicy | None = None,
        strict_completion: bool = True,
        max_reply_continuations: int = 2,
    ) -> None:
        system_prompt = SYSTEM_PROMPT_TEMPLATE
        # Planning prompts come from the framework's proven yaml (facts survey
        # + high-level plan, <end_plan> terminated); they were blanked before,
        # which made any planning_interval produce empty plans. Managed-agent
        # task/report templates stay inert: delegation passes the raw task
        # string straight to worker.run (verified: AgentTool.forward).
        yaml_prompts = _load_default_prompts()
        templates = PromptTemplates(
            system_prompt=system_prompt,
            planning=yaml_prompts["planning"],
            managed_agent={"task": "", "report": ""},
            final_answer={
                "pre_messages": "",
                "post_messages": (
                    "The step budget is exhausted. Summarize the current state of "
                    "the task '{task}' and what remains."
                ),
            },
        )
        # ``name`` is an ASCII call name (it becomes a tool name when other
        # agents delegate to this one); the free-text name lives here. Set
        # BEFORE super().__init__: the framework renders the system prompt
        # (which reads it) while constructing.
        self.display_name = display_name or name
        super().__init__(
            tools=tools,
            model=model,
            prompt_templates=templates,
            instructions=instructions or None,
            max_steps=max_steps,
            tool_timeout=tool_timeout,
            permission_manager=permission_manager,
            checkpoint_store=checkpoint_store,
            session_id=session_id,
            condenser=condenser,
            observation_trimmer=observation_trimmer,
            token_budget=token_budget,
            managed_agents=managed_agents,
            planning_interval=planning_interval or None,
            step_policy=step_policy,
            stream_outputs=True,  # the workbench UI is event-driven end to end
            verbosity_level=LogLevel.ERROR,
            logger=AgentLogger(level=LogLevel.ERROR, console=_QUIET_CONSOLE),
            final_answer_checks=[_final_answer_not_a_plan] if strict_completion else None,
            # An announce-only or empty reply is re-prompted INSIDE its step.
            # Recording each one as a failed step cost DeepSeek-driven runs a
            # third to a half of their budget (tracked: 25/80 coordinator
            # steps, 35/80 coder steps) and ran both out of steps.
            max_reply_continuations=max_reply_continuations,
            name=name,
            description=description or None,
        )
        # Per-agent interrupt-aware wrapper over the SHARED model instance:
        # makes 停止 abort in-flight provider streams immediately.
        self.model = _InterruptibleModel(model, self)
        # The framework only initializes the switch inside run(); direct
        # execute_tool_call / model calls before the first run must not crash.
        self.interrupt_switch = False

    def initialize_system_prompt(self) -> str:
        from pyagent.utils import populate_template

        return populate_template(self.prompt_templates["system_prompt"], variables={
            "agent_name": self.display_name,
            "agent_description": self.description or "",
            "custom_instructions": self.instructions or "",
            "tools": self.tools,
            "managed_agents": self.managed_agents,
        })

    def execute_tool_call(self, tool_name, arguments, call_id=None):
        """Skip in-flight tool execution the instant 停止 is requested —
        without this, a stop waited out the tool's full timeout (60s). The
        error feeds back as a skipped call; the loop's interrupt check then
        pauses the run immediately."""
        if _interrupted(self):
            raise AgentError("Agent interrupted.", self.logger)
        return super().execute_tool_call(tool_name, arguments, call_id=call_id)

    def __call__(self, task: str, additional_args: dict | None = None, **kwargs) -> Any:
        """Agent-as-tool entry (the framework calls a managed worker like a
        tool). With a delegation runner installed — every workbench chat
        session — the task runs streamed, traced and interruptible; without
        one the framework's plain call applies."""
        kwargs.pop("sanitize_inputs_outputs", None)
        runner = getattr(self, "_delegation_runner", None)
        if runner is None:
            return super().__call__(task, additional_args=additional_args)
        return runner(self, task, additional_args)

    _has_run_once: bool = False
    _suppressed_planning: int | None = None

    def run(self, *args, **kwargs):
        """Plan once per SESSION, not per RUN: the framework's planning trigger
        fires at step 1 of every run(), so in multi-turn chat every follow-up
        question re-derived the whole facts-survey + plan from scratch instead
        of continuing the work. A CONTINUING run (``reset=False``: a chat
        follow-up, a resume) therefore skips planning once the session has
        planned; a FRESH run (``reset=True``: a delegated task) is a new task
        and gets the interval back. Only an interval suppressed HERE is
        restored — whatever the host configured on the instance stays."""
        reset = kwargs.get("reset", args[2] if len(args) > 2 else True)
        if reset:
            if self._suppressed_planning is not None:
                self.planning_interval, self._suppressed_planning = self._suppressed_planning, None
        elif self._has_run_once and self.planning_interval is not None:
            self._suppressed_planning, self.planning_interval = self.planning_interval, None
        try:
            return super().run(*args, **kwargs)
        finally:
            self._has_run_once = True

    def _append_checkpoint_step(self, step) -> None:
        """Multi-turn fix (see module docstring): persist the step that was
        JUST appended (steps[-1]), not the run-invariant steps[0]."""
        if self.checkpoint_store is None or self.current_run_id is None:
            return
        self.checkpoint_store.append_step(
            self.current_run_id, self.session_id, len(self.memory.steps) - 1, self.memory.steps[-1]
        )
