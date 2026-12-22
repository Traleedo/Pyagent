"""Assembly of the coding agent instance from framework parts (M5)."""

from __future__ import annotations

from pathlib import Path

from pyagent.context import CondenserBase, MaskingCondenser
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
    PermissionManager,
    ReadFileTool,
    ShellTool,
    Tool,
    WorkspaceSandbox,
    WriteFileTool,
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
    verbosity_level: LogLevel = LogLevel.INFO,
    logger: AgentLogger | None = None,
) -> ToolCallingAgent:
    """Assemble a coding agent over ``workspace`` from framework parts.

    Tools: read/write/list/glob/grep/edit (+shell when allowed). The shell is
    wired through M2's PermissionManager — ``allow_shell=False`` installs a
    DENY rule so requests come back to the model as permission feedback
    instead of executing.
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
        permission_manager.deny("shell")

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
        verbosity_level=verbosity_level,
        logger=logger,
    )


def default_condenser():
    """Bounded context for coding sessions: mask old tool outputs."""
    return MaskingCondenser(keep_recent=3)


__all__ = ["build_coding_agent", "coding_prompt_templates", "default_condenser"]
