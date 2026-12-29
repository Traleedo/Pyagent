"""Assembly of the coding agent instance from framework parts (M5)."""

from __future__ import annotations

import os
import re
from pathlib import Path

from pyagent.context import CondenserBase, LLMSummarizingCondenser, MaskingCondenser
from pyagent.context.retrieval import RetrievalCondenser
from pyagent.context.tokens import content_text
from pyagent.core.monitor import AgentLogger, LogLevel
from pyagent.memory import MemoryStore, SCOPE_PROJECT, make_memory_tools
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.runtime.schema import PromptTemplates
from pyagent.state import CheckpointStore
from pyagent.tool import (
    EditFileTool,
    GlobTool,
    GrepTool,
    ListDirTool,
    PermissionDecision,
    PermissionManager,
    ReadFileTool,
    ShellTool,
    Tool,
    WorkspaceSandbox,
    WriteFileTool,
    scan_dangerous_shell_command,
)

#: The {{WORKSPACE_PATH}} token is substituted with the real root (plain
#: string replace — the template also contains jinja braces, so str.format
#: is not an option).
SYSTEM_PROMPT_TEMPLATE = """You are a careful coding agent working inside the workspace directory: {{WORKSPACE_PATH}}

You can ONLY read and modify files inside this workspace — the sandbox rejects everything else.

Available tools:
{%- for tool in tools.values() %}
- {{ tool.to_tool_calling_prompt() }}
{%- endfor %}

Working rules:
1. NEVER edit a file blindly: read_file first, then use edit_file with an exact,
   unique old_str (copy indentation as-is). Use write_file only for new files.
2. Locate code with glob/grep before reading large directories.
3. Verify your changes: run the project's tests with the shell tool when a test
   command is discoverable (e.g. `python -m pytest tests -q`). A change is NOT
   done until tests (or an explicit manual verification) have run.
4. Paths in tool calls are relative to the workspace root, forward slashes.
5. NEVER reply with an empty message. If the task is not finished, call the
   next tool; only end the run with a substantive final summary: what you
   changed, what you verified, and anything left unfinished.
6. Do NOT narrate future work ("I will now...", "接下来我会..."). Announcing a
   plan instead of acting ends the run prematurely — replies that only
   describe what you INTEND to do are rejected. Act via tool calls, then
   summarize what you ACTUALLY did.
{%- if custom_instructions %}

Additional instructions from the operator:
{{custom_instructions}}
{%- endif %}
"""


def coding_prompt_templates(workspace_root: Path) -> PromptTemplates:
    """Minimal template set: a workspace-aware system prompt; other keys are
    required by the framework contract but unused without planning_interval."""
    system_prompt = SYSTEM_PROMPT_TEMPLATE.replace(
        "{{WORKSPACE_PATH}}", str(workspace_root)
    )
    return PromptTemplates(
        system_prompt=system_prompt,
        planning={
            "initial_plan": "",
            "update_plan_pre_messages": "",
            "update_plan_post_messages": "",
        },
        managed_agent={"task": "", "report": ""},
        final_answer={
            "pre_messages": "",
            "post_messages": "The step budget is exhausted. Summarize the current state of the task '{task}' and what remains.",
        },
    )


def _shell_dangerous_matcher(tool_name, tool, arguments) -> bool:
    """Permission matcher: destructive shell commands need operator approval."""
    if tool_name != "shell":
        return False
    command = arguments.get("command", "") if isinstance(arguments, dict) else str(arguments)
    return scan_dangerous_shell_command(command) is not None


def build_coding_agent(
    workspace: str | Path,
    model: BaseModel,
    *,
    checkpoint_store: CheckpointStore | None = None,
    session_id: str | None = None,
    condenser: CondenserBase | None = None,
    token_budget=None,
    max_steps: int = 40,
    tool_timeout: float = 60.0,
    allow_shell: bool = True,
    instructions: str | None = None,
    strict_completion: bool = True,
    final_answer_checks: list | None = None,
    shell_approval_handler=None,
    memory_store: MemoryStore | None = None,
    auto_extract_memories: bool = True,
    memory_max_entries: int = 50,
    tools_whitelist: set[str] | None = None,
    name: str | None = None,
    verbosity_level: LogLevel = LogLevel.INFO,
    logger: AgentLogger | None = None,
) -> "CodingAgent":
    """Assemble a coding agent over ``workspace`` from framework parts.

    Tools: read/write/list/glob/grep/edit (+shell when allowed). The shell is
    wired through M2's PermissionManager — ``allow_shell=False`` installs a
    DENY rule so requests come back to the model as permission feedback
    instead of executing.

    Final-answer quality gates: ``strict_completion=True`` (default) attaches
    the built-in gates; ``final_answer_checks`` overrides them with a custom
    list; both disabled (strict_completion=False, no override) means any
    no-tool-call reply terminates the run unchecked.

    ``memory_store`` (M7) attaches long-term memory: project memories are
    injected into the system prompt, memory_add/search/forget tools are
    registered, and (``auto_extract_memories=True``) each completed run
    distills 0-3 durable facts into the store, trimmed to
    ``memory_max_entries``.
    """
    sandbox = WorkspaceSandbox(workspace)

    tools: list[Tool] = [
        ReadFileTool(sandbox),
        WriteFileTool(sandbox),
        ListDirTool(sandbox),
        GlobTool(sandbox),
        GrepTool(sandbox),
        EditFileTool(sandbox),
        ShellTool(sandbox, timeout=tool_timeout),  # always registered: deny is
        # a PERMISSION (structured feedback the model can correct), not a
        # missing tool (unknown-tool errors teach the model nothing).
    ]

    permission_manager = PermissionManager()
    if not allow_shell:
        # Total shell ban: DENY first so it wins over the approval rule below.
        permission_manager.deny("shell")
    else:
        # Destructive commands (rm -rf, format, curl|sh, ...) require operator
        # approval. With no approval handler configured this FAILS CLOSED:
        # the model gets a structured denial instead of the command running.
        permission_manager.add_rule(_shell_dangerous_matcher, PermissionDecision.NEEDS_APPROVAL)
        if shell_approval_handler is not None:
            permission_manager.approval_handler = shell_approval_handler

    if final_answer_checks is None:
        final_answer_checks = default_final_answer_checks() if strict_completion else None

    return CodingAgent(
        tools=tools,
        model=model,
        prompt_templates=coding_prompt_templates(sandbox.root),
        instructions=instructions,
        max_steps=max_steps,
        tool_timeout=tool_timeout,
        permission_manager=permission_manager,
        condenser=condenser,
        token_budget=token_budget,
        checkpoint_store=checkpoint_store,
        session_id=session_id,
        name=name,
        tools_whitelist=tools_whitelist,
        final_answer_checks=final_answer_checks,
        memory_store=memory_store,
        auto_extract_memories=auto_extract_memories,
        memory_max_entries=memory_max_entries,
        verbosity_level=verbosity_level,
        logger=logger,
    )


def default_condenser(embedder=None, model=None):
    """With an embedder + model: summarize-and-retrieve (summary keeps the
    narrative, retrieval brings forgotten details back). Legacy masking
    otherwise."""
    if embedder is not None and model is not None:
        return RetrievalCondenser(LLMSummarizingCondenser(model, max_size=24, keep_first=1), embedder)
    return MaskingCondenser(keep_recent=3)


def embedder_from_env():
    model_id = os.getenv("PYAGENT_EMBEDDING_MODEL_ID")
    api_key = os.getenv("PYAGENT_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not model_id or not api_key:
        return None
    from pyagent.model import OpenAIEmbedder

    return OpenAIEmbedder(
        model_id,
        api_base=os.getenv("PYAGENT_EMBEDDING_API_BASE"),
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# Final-answer quality gates (M1 final_answer_checks, applied to the coding
# domain). Plan B treats any no-tool-call reply as termination — these checks
# reject replies that LOOK terminal but are not, bouncing the model back to
# work via the standard error-feedback channel.
# ---------------------------------------------------------------------------

#: Future-tense / narration openers: the reply announces work instead of doing it.
_INTENT_PATTERN = re.compile(
    r"(我会|我将|我会先|接下来我|现在我会|现在让我|现在我来|让我来|让我先|让我检查|下一步我"
    r"|i\s*(will|am going to)|i'll|let me|next,? i\s*(will|'ll))",
    re.IGNORECASE,
)

#: Tools that change the workspace; using them obligates verification.
_MUTATING_TOOL_NAMES = {"edit_file", "write_file"}


def _final_answer_not_a_plan(final_answer, memory, agent) -> bool:
    """Reject replies that announce future work instead of reporting results."""
    text = final_answer if isinstance(final_answer, str) else content_text(final_answer)
    head = text.strip()[:160]
    if _INTENT_PATTERN.search(head):
        raise AssertionError(
            "This reply reads like a PLAN for next actions, not a final answer. "
            "If those actions are needed, perform them now with tool calls; only "
            "send the final summary once the work is actually done and verified."
        )
    return True


def _changes_must_be_verified(final_answer, memory, agent) -> bool:
    """Reject completion while files were modified but never verified via shell."""
    mutated = False
    verified = False
    for step in getattr(memory, "steps", []):
        calls = getattr(step, "tool_calls", None) or []
        names = {getattr(tc, "name", None) for tc in calls}
        if names & _MUTATING_TOOL_NAMES:
            mutated = True
        if "shell" in names and not getattr(step, "error", None):
            verified = True
    if mutated and not verified:
        raise AssertionError(
            "You modified files with write_file/edit_file but never ran a "
            "verification command with the shell tool. Run the relevant tests "
            "or commands first, then reply with the summary INCLUDING the "
            "verification result."
        )
    return True


def default_final_answer_checks() -> list:
    """Quality gates applied to every would-be final answer (strict mode)."""
    return [_final_answer_not_a_plan, _changes_must_be_verified]


_EXTRACTION_PROMPT = """Review the task and the steps above. Extract 0-3 durable, project-level facts or lessons worth remembering for FUTURE tasks (conventions, root causes, environment quirks, operator preferences).

Reply with at most 3 lines, each formatted exactly:
- Title: fact text

If nothing is worth remembering long-term, reply with exactly: NONE"""


_REPLY_NONE = "NONE"


class CodingAgent(ToolCallingAgent):
    """ToolCallingAgent + long-term memory (M7).

    - Startup injection: project memories are rendered into the system prompt
      (re-rendered every run, so newly saved facts appear immediately).
    - Self-service memory tools (memory_add/search/forget) let the model
      record and recall facts during the run.
    - Post-run extraction (M7.3): after a successful non-streaming run, one
      extra model call distills 0-3 durable facts into the store, and the
      memory is trimmed to ``memory_max_entries`` (oldest non-protected go
      first) so it cannot grow without bound.
    """

    def __init__(
        self,
        *,
        memory_store: MemoryStore | None = None,
        auto_extract_memories: bool = True,
        memory_max_entries: int = 50,
        **kwargs,
    ):
        self.memory_store = memory_store
        self.auto_extract_memories = auto_extract_memories and memory_store is not None
        self.memory_max_entries = memory_max_entries
        super().__init__(**kwargs)
        if memory_store is not None:
            # Registered after super().__init__: run() re-renders the system
            # prompt at every start, so the tools list includes them where it
            # matters (the prompt the model actually sees).
            for tool in make_memory_tools(memory_store):
                self.tool_registry.register(tool)
            self.tools = self.tool_registry.tools

    def initialize_system_prompt(self) -> str:
        prompt = super().initialize_system_prompt()
        if self.memory_store is not None:
            rendered = self.memory_store.render_for_context(
                self.memory_store.list(scope=SCOPE_PROJECT)
            )
            if rendered:
                prompt += "\n\n" + rendered
        return prompt

    def run(self, *args, **kwargs):
        result = super().run(*args, **kwargs)
        # stream=True returns a live generator: extraction would race the
        # consumer, so it only runs on the drained (non-streaming) path.
        if kwargs.get("stream") or not self.auto_extract_memories:
            return result
        try:
            self._extract_memories_from_last_run()
            self._trim_memories()
        except Exception as e:  # extraction is best-effort; never poison the result
            self.logger.log(
                f"[memory] auto-extraction skipped: {type(e).__name__}: {e}", level=LogLevel.DEBUG
            )
        return result

    def _extract_memories_from_last_run(self) -> None:
        messages = self.write_memory_to_messages()
        messages.append(
            ChatMessage(role=MessageRole.USER, content=_EXTRACTION_PROMPT)
        )
        response = self.model.generate(messages)
        text = content_text(response.content)
        if text.strip().upper() == _REPLY_NONE or not text.strip():
            return
        stored = 0
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("- ") or ": " not in line:
                continue
            title, content = line[2:].split(": ", 1)
            try:
                self.memory_store.add(SCOPE_PROJECT, title.strip()[:80], content.strip())
                stored += 1
            except ValueError as e:  # over-limit / read-only: skip, keep extracting
                self.logger.log(f"[memory] skipped entry: {e}", level=LogLevel.DEBUG)
        if stored:
            self.logger.log(f"[memory] auto-extracted {stored} memories.", level=LogLevel.INFO)

    def _trim_memories(self) -> None:
        entries = self.memory_store.list(scope=SCOPE_PROJECT)
        excess = entries[self.memory_max_entries:]  # list is newest-first
        for entry in excess:
            if not entry.read_only:
                try:
                    self.memory_store.forget(entry.memory_id)
                except ValueError:
                    pass


__all__ = [
    "build_coding_agent",
    "coding_prompt_templates",
    "default_condenser",
    "default_final_answer_checks",
    "_final_answer_not_a_plan",
    "_changes_must_be_verified",
]
