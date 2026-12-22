from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from enum import Enum
import logging

from pyagent.memory.memory import MemoryStep
from pyagent.context.base import View
from pyagent.core.monitor import TokenUsage,Timing
from pyagent.tool.result import ToolResult

logger = logging.getLogger(__name__)

class RunStatus(Enum):
    RUNNING = "running"
    PAUSED = "paused"
    SUCCESS = "success"
    MAX_STEPS_ERROR = "max_steps_error"
    ERROR = "error"


#: Legal state-machine transitions. Terminal statuses (SUCCESS / MAX_STEPS_ERROR
#: / ERROR) have no outgoing edges: a finished or failed run stays that way.
#: The write-time guard in CheckpointStore.save_run enforces this table.
ALLOWED_TRANSITIONS: dict["RunStatus", set["RunStatus"]] = {
    RunStatus.RUNNING: {
        RunStatus.PAUSED,
        RunStatus.SUCCESS,
        RunStatus.MAX_STEPS_ERROR,
        RunStatus.ERROR,
    },
    RunStatus.PAUSED: {
        RunStatus.RUNNING,  # resume
        RunStatus.ERROR,    # resume failed
    },
    RunStatus.SUCCESS: set(),
    RunStatus.MAX_STEPS_ERROR: set(),
    RunStatus.ERROR: set(),
}

class ToolExecutionStatus(Enum):
    PENDING = "pending"
    EXECUTING = "executing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DENIED = "denied"
    TIMEOUT = "timeout"

@dataclass
class SessionState:
    session_id: str
    created_at: float
    context:dict[str,Any]
    last_run_id:str | None
    metadata:dict[str,Any]


@dataclass
class RunState:
    run_id: str
    session_id:str
    task: str
    status: RunStatus
    steps_number: int
    steps: list[MemoryStep]
    context_view: View
    viewed_step_count: int
    token_usage: TokenUsage | None
    timing: Timing
    error: str | None

@dataclass
class ToolExecutionState:
    call_id: str
    run_id: str
    tool_name: str
    arguments: dict | str
    status: ToolExecutionStatus
    result: ToolResult | None
    timing: Timing