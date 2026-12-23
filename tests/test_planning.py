"""M6.4 acceptance tests: the Planner's generate→validate→bounce loop."""

import json

import pytest

from pyagent.core.errors import WorkflowValidationError
from pyagent.model.models import BaseModel
from pyagent.model.schema import ChatMessage, MessageRole
from pyagent.planning import plan_workflow
from pyagent.workflow import validate_workflow
from pyagent.tool import Tool, ToolRegistry

TASK = "Read calc.py, then run the tests."

VALID_SPEC = {
    "id": "fix-bug",
    "name": "Fix and test",
    "entry": "read",
    "nodes": [
        {"id": "read", "type": "tool", "tool_name": "read_file",
         "arguments": {"path": "calc.py"}, "next": ["test"]},
        {"id": "test", "type": "tool", "tool_name": "shell",
         "arguments": {"command": "python -m pytest -q"}},
    ],
}


class FakeModel(BaseModel):
    def __init__(self, responses):
        super().__init__(model_id="planner-fake")
        self.responses = list(responses)
        self.calls = 0
        self.prompts: list[str] = []

    def generate(self, messages, **kwargs):
        self.calls += 1
        self.prompts.append(str(messages[0].content))
        return ChatMessage(role=MessageRole.ASSISTANT, content=self.responses.pop(0))


@pytest.fixture()
def registry():
    reg = ToolRegistry()

    def make(name, desc):
        def forward(self, value):
            return value
        return type(
            name.title().replace("_", ""),
            (Tool,),
            {
                "name": name,
                "description": desc,
                "inputs": {"value": {"type": "string", "description": "value"}},
                "output_type": "string",
                "forward": forward,
            },
        )

    reg.register(make("read_file", "Reads a file.")())
    reg.register(make("shell", "Runs a command.")())
    return reg


class TestPlanner:
    def test_valid_json_compiles_to_spec(self, registry):
        model = FakeModel([json.dumps(VALID_SPEC)])
        spec = plan_workflow(model, TASK, registry, workflow_id="wf-1")
        assert spec.id == "wf-1"
        assert spec.entry == "read"
        assert [n.id for n in spec.nodes] == ["read", "test"]
        assert validate_workflow(spec, registry=registry) == []

    def test_json_code_fences_are_stripped(self, registry):
        fenced = "```json\n" + json.dumps(VALID_SPEC) + "\n```"
        spec = plan_workflow(FakeModel([fenced]), TASK, registry)
        assert spec.entry == "read"

    def test_broken_json_is_retried_with_error_feedback(self, registry):
        model = FakeModel(["I cannot do that." , json.dumps(VALID_SPEC)])
        spec = plan_workflow(model, TASK, registry, max_retries=2)
        assert spec.entry == "read"
        assert model.calls == 2
        # The exact parse failure was fed back into the second prompt.
        assert "no JSON object found" in model.prompts[1]

    def test_unknown_tool_error_fed_back_then_fixed(self, registry):
        bad = json.dumps({**VALID_SPEC, "nodes": [
            {**VALID_SPEC["nodes"][0], "tool_name": "magic_wand"},
            VALID_SPEC["nodes"][1],
        ]})
        model = FakeModel([bad, json.dumps(VALID_SPEC)])
        spec = plan_workflow(model, TASK, registry, max_retries=2)
        assert spec.entry == "read"
        assert "magic_wand" in model.prompts[1]  # whitelist error fed back

    def test_retry_exhausted_raises(self, registry):
        model = FakeModel(["still broken", "still broken", "still broken"])
        with pytest.raises(WorkflowValidationError, match="after 3 attempts"):
            plan_workflow(model, TASK, registry, max_retries=2)

    def test_node_cap_enforced(self, registry):
        many = {**VALID_SPEC, "nodes": [
            {"id": f"n{i}", "type": "tool", "tool_name": "read_file",
             "arguments": {"path": str(i)}}
            for i in range(5)
        ]}
        many["entry"] = "n0"
        model = FakeModel([json.dumps(many)])
        with pytest.raises(WorkflowValidationError, match="too many nodes"):
            plan_workflow(model, TASK, registry, max_retries=0, max_nodes=3)
