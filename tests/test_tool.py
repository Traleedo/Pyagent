import pytest

from pyagent.core.errors import ToolDefinitionError, ToolExecutionError
from pyagent.tool import Tool


class DummyTool(Tool):
    name = "dummy"
    description = "A dummy tool for tests."
    inputs = {"task": {"type": "string", "description": "What to do."}}
    output_type = "string"

    def forward(self, task: str) -> str:
        return f"done: {task}"


class TestToolValidation:
    def test_valid_tool_passes(self):
        tool = DummyTool()
        assert tool.name == "dummy"

    def test_call_delegates_to_forward(self):
        tool = DummyTool()
        assert tool(task="write tests") == "done: write tests"

    def test_forward_exception_becomes_tool_execution_error(self):
        class ExplodingTool(Tool):
            name = "explode"
            description = "Always fails."
            inputs = {}
            output_type = "string"

            def forward(self):
                raise RuntimeError("boom")

        with pytest.raises(ToolExecutionError):
            ExplodingTool()()

    def test_missing_description_raises(self):
        class NoDescription(Tool):
            name = "no_desc"
            description = None
            inputs = {"x": {"type": "string", "description": "x"}}
            output_type = "string"

            def forward(self, x: str) -> str:
                return x

        with pytest.raises(ToolDefinitionError):
            NoDescription()

    def test_invalid_name_raises(self):
        class BadName(Tool):
            name = "not a valid name!"
            description = "desc"
            inputs = {}
            output_type = "string"

            def forward(self):
                return ""

        with pytest.raises(ToolDefinitionError):
            BadName()

    def test_forward_signature_mismatch_raises(self):
        class Mismatch(Tool):
            name = "mismatch"
            description = "desc"
            inputs = {"a": {"type": "string", "description": "a"}}
            output_type = "string"

            def forward(self, wrong: str) -> str:
                return wrong

        with pytest.raises(ToolDefinitionError):
            Mismatch()

    def test_unauthorized_input_type_raises(self):
        class BadType(Tool):
            name = "bad_type"
            description = "desc"
            inputs = {"a": {"type": "float", "description": "a"}}
            output_type = "string"

            def forward(self, a: str) -> str:
                return a

        with pytest.raises(ToolDefinitionError):
            BadType()
