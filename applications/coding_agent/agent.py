"""Assembly of the coding agent instance from framework parts (M5)."""

from __future__ import annotations

import re
from pathlib import Path

from pyagent.context import CondenserBase, MaskingCondenser
from pyagent.context.tokens import content_text
from pyagent.core.monitor import AgentLogger, LogLevel
from pyagent.model.models import BaseModel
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
    verbosity_level: LogLevel = LogLevel.INFO,
    logger: AgentLogger | None = None,
) -> ToolCallingAgent:
    """Assemble a coding agent over ``workspace`` from framework parts.

    Tools: read/write/list/glob/grep/edit (+shell when allowed). The shell is
    wired through M2's PermissionManager — ``allow_shell=False`` installs a
    DENY rule so requests come back to the model as permission feedback
    instead of executing.

    Final-answer quality gates: ``strict_completion=True`` (default) attaches
    the built-in gates; ``final_answer_checks`` overrides them with a custom
    list; both disabled (strict_completion=False, no override) means any
    no-tool-call reply terminates the run unchecked.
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

    return ToolCallingAgent(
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
        final_answer_checks=final_answer_checks,
        verbosity_level=verbosity_level,
        logger=logger,
    )


def default_condenser():
    """Bounded context for coding sessions: mask old tool outputs."""
    return MaskingCondenser(keep_recent=3)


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


__all__ = [
    "build_coding_agent",
    "coding_prompt_templates",
    "default_condenser",
    "default_final_answer_checks",
    "_final_answer_not_a_plan",
    "_changes_must_be_verified",
]
