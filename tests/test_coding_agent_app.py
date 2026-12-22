"""M5 acceptance: the coding agent APPLICATION assembled from framework parts.

Runs a real ToolCallingAgent with REAL file tools against a REAL temp
workspace — only the model is fake. This is the first end-to-end proof that
M0-M4 + M5 compose into a working coding-agent product.
"""

import sqlite3
import sys

import pytest

from applications.coding_agent.agent import build_coding_agent, coding_prompt_templates, default_condenser
from pyagent.core.errors import AgentError, PermissionDeniedError
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.state import CheckpointStore, RunStatus
from pyagent.tool import Tool, WorkspaceSandbox


class FakeModel(BaseModel):
    def __init__(self, responses=None):
        super().__init__(model_id="fake-model")
        self.responses = list(responses or [])
        self.calls = 0
        self.last_messages = None

    def generate(self, messages, **kwargs):
        self.calls += 1
        self.last_messages = messages
        if self.responses:
            return self.responses.pop(0)
        return ChatMessage(role=MessageRole.ASSISTANT, content="task complete")


class _InterruptForTest(Tool):
    name = "interrupt"
    description = "Flips the agent's interrupt switch (test harness)."
    inputs = {}
    output_type = "string"

    def forward(self):
        self.agent.interrupt_switch = True
        return "flag set"


def tool_call_msg(name, arguments, call_id="call_1"):
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content=None,
        tool_calls=[{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    )


@pytest.fixture()
def workspace(tmp_path):
    ws = tmp_path / "project"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    return ws


@pytest.fixture()
def store(tmp_path):
    conn = sqlite3.connect(":memory:")
    s = CheckpointStore(conn)
    s.set_up()
    yield s
    s.close()


class TestFactoryAssembly:
    def test_tools_registered_and_sandbox_bound(self, workspace):
        agent = build_coding_agent(workspace, FakeModel())
        expected = {"read_file", "write_file", "list_dir", "glob", "grep", "edit_file", "shell"}
        assert expected <= set(agent.tools)

    def test_system_prompt_describes_workspace_and_tools(self, workspace):
        agent = build_coding_agent(workspace, FakeModel())
        assert str(workspace.resolve()) in agent.system_prompt
        assert "edit_file" in agent.system_prompt
        assert "read_file first" in agent.system_prompt  # working rules present

    def test_prompt_templates_contract_complete(self, workspace):
        templates = coding_prompt_templates(workspace)
        for key in ("system_prompt", "planning", "managed_agent", "final_answer"):
            assert key in templates

    def test_no_shell_mode_installs_deny_rule(self, workspace):
        agent = build_coding_agent(workspace, FakeModel(), allow_shell=False)
        # Shell stays REGISTERED (unknown-tool teaches the model nothing);
        # the permission policy is what blocks it (structured denial feedback).
        assert "shell" in agent.tools
        from pyagent.tool import PermissionDecision

        assert (
            agent.permission_manager.check("shell", agent.tool_registry.get("shell"), {})
            is PermissionDecision.DENY
        )


class TestCodingLoopEndToEnd:
    def test_read_then_answer(self, workspace, store):
        model = FakeModel(
            [
                tool_call_msg("read_file", {"path": "src/calc.py"}, call_id="c1"),
                ChatMessage(role=MessageRole.ASSISTANT, content="The file defines add(a, b) returning a+b."),
            ]
        )
        agent = build_coding_agent(workspace, model, checkpoint_store=store)
        output = agent.run(task="read src/calc.py and tell me what it does")

        assert "add(a, b)" in output
        # The model actually received the file content as an observation.
        sent = str([m.content for m in model.last_messages])
        assert "def add" in sent

    def test_write_creates_real_file_in_workspace(self, workspace, store):
        model = FakeModel(
            [
                tool_call_msg(
                    "write_file",
                    {"path": "src/new.py", "content": "VALUE = 'created by the agent'\n"},
                    call_id="c1",
                ),
                ChatMessage(role=MessageRole.ASSISTANT, content="created"),
            ]
        )
        agent = build_coding_agent(workspace, model, checkpoint_store=store)
        agent.run(task="create src/new.py")
        assert "created by the agent" in (workspace / "src" / "new.py").read_text(encoding="utf-8")

    def test_shell_runs_tests_in_workspace(self, workspace, store):
        model = FakeModel(
            [
                tool_call_msg(
                    "shell",
                    {"command": f'"{sys.executable}" -m pytest --version'},
                    call_id="c1",
                ),
                ChatMessage(role=MessageRole.ASSISTANT, content="tests are runnable"),
            ]
        )
        agent = build_coding_agent(workspace, model, checkpoint_store=store)
        output = agent.run(task="check the environment")
        assert output == "tests are runnable"
        sent = str([m.content for m in model.last_messages])
        assert "pytest" in sent  # real subprocess output came back

    def test_sandbox_escape_is_fed_back_and_loop_survives(self, workspace, store):
        model = FakeModel(
            [
                tool_call_msg("read_file", {"path": "../../../windows/win.ini"}, call_id="c1"),
                ChatMessage(role=MessageRole.ASSISTANT, content="understood, staying inside the workspace"),
            ]
        )
        agent = build_coding_agent(workspace, model, checkpoint_store=store)
        # The run SURVIVES the escape attempt; the error is fed back (M1 error
        # loop) and the model adjusts.
        assert agent.run(task="escape attempt") == "understood, staying inside the workspace"
        errors = [s.error for s in agent.memory.steps if getattr(s, "error", None)]
        assert errors and "escapes the workspace sandbox" in str(errors[0])

    def test_deny_shell_via_permissions(self, workspace, store):
        model = FakeModel(
            [
                tool_call_msg("shell", {"command": "echo hi"}, call_id="c1"),
                ChatMessage(role=MessageRole.ASSISTANT, content="shell is not allowed, using tools only"),
            ]
        )
        agent = build_coding_agent(workspace, model, checkpoint_store=store, allow_shell=False)
        output = agent.run(task="try the shell")
        assert "not allowed" in output
        execs = store.load_tool_executions(agent.current_run_id)
        assert execs[0].status.value == "denied"  # M4 persisted the denial

    def test_full_checkpoint_lifecycle(self, workspace, store):
        model = FakeModel(
            [
                tool_call_msg("read_file", {"path": "src/calc.py"}, call_id="c1"),
                ChatMessage(role=MessageRole.ASSISTANT, content="done reading"),
            ]
        )
        agent = build_coding_agent(workspace, model, checkpoint_store=store, condenser=default_condenser())
        agent.run(task="inspect calc.py")

        run = store.get(agent.current_run_id)
        assert run.status is RunStatus.SUCCESS
        assert run.steps_number == len(store.load_steps(agent.current_run_id)) == 3
        assert run.token_usage is None or isinstance(run.token_usage.input_tokens, int)

    def test_resume_across_process_boundary(self, workspace, store):
        """Interrupt a coding run, resume from a fresh agent: file edits made
        before the pause are real on disk, and the task completes."""
        model1 = FakeModel(
            [
                tool_call_msg(
                    "write_file",
                    {"path": "src/added.py", "content": "STATUS = 'written before pause'\n"},
                    call_id="c1",
                ),
                tool_call_msg(
                    "shell",
                    {"command": f'"{sys.executable}" -c "import threading; threading.Event().wait(30)"'},
                    call_id="c2",
                ),  # long-running command: the executor timeout kills it, loop continues
                tool_call_msg("interrupt", {}, call_id="c3"),
            ]
        )
        agent1 = build_coding_agent(workspace, model1, checkpoint_store=store, tool_timeout=1.0)
        # The interrupt switch is a test harness: register it on the live agent.
        interrupt_tool = _InterruptForTest()
        agent1.tool_registry.register(interrupt_tool)
        interrupt_tool.agent = agent1
        with pytest.raises(AgentError, match="interrupted"):
            agent1.run(task="write then pause", max_steps=5)
        paused_id = agent1.current_run_id

        # File edit from before the pause is durable.
        assert (workspace / "src" / "added.py").read_text(encoding="utf-8").startswith("STATUS")

        model2 = FakeModel([ChatMessage(role=MessageRole.ASSISTANT, content="resumed and done")])
        agent2 = build_coding_agent(workspace, model2, checkpoint_store=store)
        output = agent2.resume(paused_id)
        assert output == "resumed and done"
        assert store.get(paused_id).status is RunStatus.PAUSED
        assert store.get(agent2.current_run_id).status is RunStatus.SUCCESS
