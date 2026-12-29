"""M10.2 acceptance tests: 停止 lands IMMEDIATELY.

Two mechanisms make stop instantaneous instead of waiting out a 60s tool
timeout or a long generation:
- ``WorkspaceAgent.execute_tool_call`` refuses to run tools once the switch
  is set;
- the ``_InterruptibleModel`` proxy aborts provider streams between deltas.

Both raise the framework's AgentError with "interrupted" wording, which the
chat consumer maps to the interrupt path (rows stay resumable).
"""

import pytest

from pyagent.core.errors import AgentError
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, ChatMessageStreamDelta, MessageRole
from pyagent.runtime.agents import ToolCallingAgent
from pyagent.tool import Tool
from applications.workspace.services.workspace_agent import WorkspaceAgent, _InterruptibleModel


class FakeModel(BaseModel):
    def __init__(self):
        super().__init__(model_id="fake-model")
        self.generate_calls = 0

    def generate(self, messages, stop_sequences=None, response_format=None,
                 tools_to_call_from=None, **kwargs):
        self.generate_calls += 1
        return ChatMessage(role=MessageRole.ASSISTANT, content="done")

    def generate_stream(self, messages, stop_sequences=None, response_format=None,
                        tools_to_call_from=None, **kwargs):
        for piece in ("你", "好", "，正在生成长回答"):
            yield ChatMessageStreamDelta(content=piece)


class EchoTool(Tool):
    name = "echo"
    description = "Echo back the text."
    inputs = {"text": {"type": "string", "description": "Text to echo."}}
    output_type = "string"

    def forward(self, text: str) -> str:
        return f"echo: {text}"


def make_agent(model=None) -> WorkspaceAgent:
    return WorkspaceAgent(
        name="t",
        description="",
        tools=[EchoTool()],
        model=model or FakeModel(),
        max_steps=3,
        strict_completion=False,
    )


class TestImmediateStop:
    def test_tool_call_skipped_when_interrupted(self):
        agent = make_agent()
        agent.interrupt_switch = True
        with pytest.raises(AgentError, match="interrupted"):
            agent.execute_tool_call("echo", {"text": "hi"}, call_id="c1")

    def test_tool_call_runs_normally_when_not_interrupted(self):
        agent = make_agent()
        out = agent.execute_tool_call("echo", {"text": "hi"}, call_id="c1")
        assert "echo: hi" in str(out)

    def test_generate_refused_when_interrupted(self):
        agent = make_agent()
        agent.interrupt_switch = True
        with pytest.raises(AgentError, match="interrupted"):
            agent.model.generate([], stop_sequences=[])

    def test_stream_aborts_between_deltas(self):
        agent = make_agent()
        inner = agent.model._inner  # the raw FakeModel behind the proxy
        seen = 0
        with pytest.raises(AgentError, match="interrupted"):
            for delta in agent.model.generate_stream([], stop_sequences=[]):
                seen += 1
                assert seen < 3  # must abort before the 3rd delta
                if seen == 1:
                    agent.interrupt_switch = True  # flip mid-stream
        assert seen == 1

    def test_stream_untouched_without_interrupt(self):
        agent = make_agent()
        deltas = [d.content for d in agent.model.generate_stream([], stop_sequences=[])]
        assert deltas == ["你", "好", "，正在生成长回答"]

    def test_proxy_delegates_attributes_to_inner_model(self):
        agent = make_agent()
        assert agent.model.model_id == "fake-model"
        assert isinstance(agent.model, _InterruptibleModel)
        assert isinstance(agent.model._inner, BaseModel)

    def test_plain_toolcallingagent_not_wrapped(self):
        """The proxy is a workspace-layer choice; the bare framework agent is
        untouched (pyagent/ stays pristine)."""
        agent = ToolCallingAgent(tools=[EchoTool()], model=FakeModel(), max_steps=2)
        assert not hasattr(agent.model, "_check_interrupt")

    def test_proxy_interrupt_checkpoints_paused_before_raising(self):
        """Mid-stream abort must persist the PAUSED checkpoint the same way
        the framework's loop-top interrupt does — otherwise the run row stays
        RUNNING ("crash-ambiguous") and reads like the run vanished."""
        agent = make_agent()
        calls = []
        agent._checkpoint_interrupted = lambda: calls.append(1)
        agent.interrupt_switch = True
        with pytest.raises(AgentError, match="interrupted"):
            agent.model.generate([], stop_sequences=[])
        assert calls == [1]


def test_proxy_interrupt_checkpoints_paused_module_level():
    agent = make_agent()
    calls = []
    agent._checkpoint_interrupted = lambda: calls.append(1)
    agent.interrupt_switch = True
    with pytest.raises(AgentError, match="interrupted"):
        agent.model.generate([], stop_sequences=[])
    assert calls == [1]


def test_planning_runs_once_per_session_not_per_turn():
    """Follow-up turns must NOT re-derive the plan — the framework replans at
    step 1 of every run(), which made multi-turn chats restart planning on
    each question. After the first run the switch is off for the instance."""
    agent = WorkspaceAgent(
        name="t",
        description="",
        tools=[EchoTool()],
        model=FakeModel(),
        max_steps=3,
        planning_interval=4,
        strict_completion=False,
    )
    assert agent.planning_interval == 4
    agent.run(task="第一轮", stream=False, reset=True)
    assert agent.planning_interval == 4  # the FIRST run keeps its planning
    agent.run(task="第二轮补充问题", stream=False, reset=False)
    assert agent.planning_interval is None  # follow-up turns skip planning


# ---------------------------------------------------------------------------
# intent gate: announce-style replies must not end the run (M10.3 regression:
# "现在查看 X 的完整内容。" passed the old regex and ended the run as a fake
# success — the exact stall the operator reported).
# ---------------------------------------------------------------------------

from applications.workspace.services.workspace_agent import _final_answer_not_a_plan


class _StoreStub:
    def __init__(self, items):
        self._items = items

    def read(self):
        return self._items


class _AgentStub:
    def __init__(self, store=None):
        if store is not None:
            self._workspace_todo_store = store


def test_gate_bounces_the_reported_stall_sentence():
    with pytest.raises(AssertionError, match="PLAN"):
        _final_answer_not_a_plan(
            "现在查看 security、config、database、exceptions，以及 users router 的完整内容。",
            None, None)


def test_gate_bounces_sequencing_openers():
    for reply in ("接下来实现 routers 层。", "然后运行测试。", "首先检查依赖。"):
        with pytest.raises(AssertionError):
            _final_answer_not_a_plan(reply, None, None)


def test_gate_allows_substantive_answer_despite_opener():
    long_answer = "首先，JWT 由 header、payload、signature 三部分组成。" * 8  # >240 chars
    assert _final_answer_not_a_plan(long_answer, None, None) is True


def test_gate_bounces_while_todo_open_without_result_signal():
    store = _StoreStub([
        {"content": "写 routers", "status": "in_progress"},
        {"content": "写 tests", "status": "pending"},
    ])
    agent = _AgentStub(store)
    with pytest.raises(AssertionError, match="unfinished"):
        _final_answer_not_a_plan("我觉得差不多了。", None, agent)


def test_gate_allows_result_signal_despite_open_items():
    store = _StoreStub([{"content": "写 tests", "status": "pending"}])
    agent = _AgentStub(store)
    assert _final_answer_not_a_plan("任务清单已建立：3 项待办，建议按顺序执行。", None, agent) is True


def test_gate_allows_when_todo_all_completed():
    store = _StoreStub([
        {"content": "写 routers", "status": "completed"},
        {"content": "写 tests", "status": "completed"},
    ])
    agent = _AgentStub(store)
    assert _final_answer_not_a_plan("全部完成：API 与测试均已实现并通过。", None, agent) is True


def test_gate_todo_rule_skipped_without_store():
    agent = _AgentStub(None)
    assert _final_answer_not_a_plan("普通回答，没有成果词也没有待办上下文。", None, agent) is True


def test_gate_bounces_more_enumeration_holes():
    """Regression sweep for openers found missing after the first incident
    ("下一步：" and English "Next:" slipped past v1)."""
    for reply in ("下一步：查看 config 与 database。", "Next: check the config file.",
                  "Let's inspect the remaining routers.", "Then run the full test suite."):
        with pytest.raises(AssertionError):
            _final_answer_not_a_plan(reply, None, None)


def test_gate_gives_model_an_escape_hatch():
    """The bounce message must teach the escape phrasing, otherwise a legit
    short answer that starts with an opener could loop until max_steps."""
    from applications.workspace.services.workspace_agent import _BOUNCE_MESSAGE
    assert "WITHOUT a sequencing opener" in _BOUNCE_MESSAGE


# ---------------------------------------------------------------------------
# Stalls reported after the first fix: the announcement followed a status line
# ("依赖已安装。现在我来检查…"), was a bare noun phrase ("Now schemas…"), or
# was the planning prompt echoed back — all ended the run as a fake success.
# ---------------------------------------------------------------------------

from types import SimpleNamespace

from pyagent.core.monitor import Timing
from pyagent.memory.memory import ActionStep


def test_gate_bounces_the_announcement_after_a_status_line():
    for reply in (
        "依赖已安装。现在我来检查 schemas 文件以确认 `PageResponse`、`PaginatedUsers` 等字段的定义。",
        "Core layers written. Now schemas, repository, service, and API layers.",
        "findstr 在处理 UTF-8 内容时有问题；我改用 read_file。",
        "下一步是编写测试。",
        "我已经读完全部模块。接下来修复 service 层。",
        "I have read all the modules. Next: check the config file.",
        "First, inspect the directory structure.",
    ):
        with pytest.raises(AssertionError):
            _final_answer_not_a_plan(reply, None, None)


def test_gate_bounces_a_planning_prompt_echo():
    reply = (
        "I still need to solve the task I was given:\n```\n请使用 FastAPI 开发…\n```\n\n"
        "Here are the facts I know and my new/updated plan of action to solve the task:"
    )
    with pytest.raises(AssertionError, match="planning prompt"):
        _final_answer_not_a_plan(reply, None, None)


@pytest.mark.parametrize("reply", [
    "已完成用户管理 API：注册、登录、查询、修改、删除与分页，pytest 12 项全部通过。",
    "已完成全部实现，测试通过。\n下一步建议添加 refresh token。",
    "现在可以通过 `uvicorn app.main:app` 启动服务。",
    "All 12 tests passed. Finally, the API is ready to use.",
    "首先，JWT 由 header、payload、signature 三部分组成。",
    "你好！有什么可以帮你的吗？",
])
def test_gate_accepts_real_final_answers(reply):
    assert _final_answer_not_a_plan(reply, None, None) is True


def _bounced_step(text):
    return ActionStep(step_number=1, timing=Timing(start_time=0.0, end_time=0.0),
                      model_output=text, tool_calls=[], error=RuntimeError("bounced"))


def test_gate_escalates_then_stops_bouncing():
    """A stubborn text-only reply must not burn the whole step budget: the
    message escalates, and after several strikes the text is accepted."""
    stall = "现在检查配置。"
    with pytest.raises(AssertionError, match="PLAN"):
        _final_answer_not_a_plan(stall, SimpleNamespace(steps=[]), None)
    with pytest.raises(AssertionError, match="3 times in a row"):
        _final_answer_not_a_plan(stall, SimpleNamespace(steps=[_bounced_step("a")] * 2), None)
    # a tool call between bounces resets the streak
    acting = ActionStep(step_number=2, timing=Timing(start_time=0.0, end_time=0.0),
                        tool_calls=[object()], observations="ok")
    with pytest.raises(AssertionError, match="PLAN"):
        _final_answer_not_a_plan(stall, SimpleNamespace(steps=[_bounced_step("a")] * 3 + [acting]), None)
    assert _final_answer_not_a_plan(stall, SimpleNamespace(steps=[_bounced_step("a")] * 4), None) is True


# ---------------------------------------------------------------------------
# a BARE action as the whole reply: no first-person marker, no sequencing
# adverb — none of the older rules saw it. (Tracked: a worker ended a
# delegation with "读一下 users 路由…，确认缺口。" and the coordinator had to
# delegate the same work again.)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    "读一下 users 路由以及 session、repository 的关键内容，确认缺口。",
    "读一下用户路由，确认缺口。",
    "先看一下测试输出。",
    "运行 pytest，确认全部通过。",
    "修复已完成的部分。检查 app/main.py 的异常处理器注册。",
])
def test_gate_bounces_a_bare_action(reply):
    with pytest.raises(AssertionError, match="PLAN"):
        _final_answer_not_a_plan(reply, None, None)


@pytest.mark.parametrize("reply", [
    "读取分页参数的校验由 schema 完成，offset 不允许为负数。",   # a statement (由/为)
    "创建用户需要提供用户名、邮箱和密码。",                     # a statement about a compound
    "检查结果：59 个测试全部通过，无失败项。",                  # reports a result
    "确认：没有发现 P0/P1 问题。",                              # "没有" is a statement
    "删除用户采用的是软删除，记录保留并在查询时过滤。",          # explanation
])
def test_gate_still_accepts_statements_that_open_with_a_verb(reply):
    assert _final_answer_not_a_plan(reply, None, None) is True


# ---------------------------------------------------------------------------
# multi-agent: a worker stops together with its parent, and runs through the
# workbench's delegation runner when one is installed.
# ---------------------------------------------------------------------------

def test_stop_reaches_a_worker_through_its_parent():
    """停止 on the boss must abort a worker mid-run: both the worker's model
    proxy and its tool gate consult ``interrupt_parent``."""
    boss, worker = make_agent(), make_agent()
    worker.model.generate("x")  # unlinked: the worker decides on its own
    worker.interrupt_parent = boss
    boss.interrupt_switch = True
    with pytest.raises(AgentError, match="interrupted"):
        worker.model.generate("x")  # the proxy aborts before any provider call
    with pytest.raises(AgentError, match="interrupted"):
        worker.execute_tool_call("echo", {"text": "hi"})
    assert worker.interrupt_switch is False  # the worker's own switch is untouched


def test_worker_call_runs_through_the_delegation_runner_when_installed():
    worker = make_agent()
    worker._delegation_runner = lambda agent, task, additional_args=None: f"ran: {task}"
    assert worker(task="do it") == "ran: do it"


def test_worker_call_falls_back_to_the_framework_call():
    """Without a runner (plain framework use) the agent is still a working tool."""
    worker = WorkspaceAgent(name="helper", tools=[EchoTool()], model=FakeModel(),
                            max_steps=3, strict_completion=False)
    assert worker(task="anything") == "你好，正在生成长回答"


def test_a_delegated_task_plans_again_while_chat_followups_do_not():
    agent = WorkspaceAgent(name="t", tools=[EchoTool()], model=FakeModel(), max_steps=6,
                           planning_interval=4, strict_completion=False)
    agent.run(task="第一轮", reset=True)
    agent.run(task="追问", reset=False)
    assert agent.planning_interval is None  # a follow-up continues the session's plan
    agent.run(task="委派的新任务", reset=True)
    assert agent.planning_interval == 4  # a delegated task is a NEW task


def test_an_externally_disabled_planning_stays_disabled():
    """Hosts may switch planning off on the instance (scripted-model tests do);
    the once-per-session rule must only restore what it suppressed itself."""
    agent = WorkspaceAgent(name="t", tools=[EchoTool()], model=FakeModel(), max_steps=3,
                           planning_interval=4, strict_completion=False)
    agent.planning_interval = None
    agent.run(task="a", reset=True)
    agent.run(task="b", reset=False)
    agent.run(task="c", reset=True)
    assert agent.planning_interval is None
