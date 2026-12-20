import pytest

from pyagent.core.errors import ModelBehaviorError, ModelProviderError
from pyagent.model import ChatMessage, MessageRole
from pyagent.model.models import BaseModel, _validate_response_choices


class FakeTool:
    """Stand-in for a Tool: the model adapter only needs the schema surface."""

    name = "search"
    description = "Search the web."
    inputs = {
        "query": {"type": "string", "description": "The query."},
        "limit": {"type": "integer", "description": "Max results.", "optional": True},
    }


def make_model(**kwargs) -> BaseModel:
    return BaseModel(model_id="test-model", **kwargs)


class TestPrepareCompletionKwargs:
    def test_role_conversions(self):
        model = make_model()
        kwargs = model._prepare_completion_kwargs(
            messages=[
                ChatMessage(role=MessageRole.SYSTEM, content="sys"),
                ChatMessage(role=MessageRole.USER, content="hi"),
                ChatMessage(role=MessageRole.TOOL_CALL, content=None, tool_calls=[
                    {"id": "c1", "type": "function",
                     "function": {"name": "search", "arguments": {"query": "x"}}}
                ]),
                ChatMessage(role=MessageRole.TOOL_RESPONSE, content="result"),
            ],
            model="test-model",
        )
        roles = [m["role"] for m in kwargs["messages"]]
        assert roles == ["system", "user", "assistant", "tool"]
        assert kwargs["messages"][2]["tool_calls"][0]["function"]["name"] == "search"

    def test_custom_role_conversions(self):
        model = make_model()
        kwargs = model._prepare_completion_kwargs(
            messages=[ChatMessage(role=MessageRole.TOOL_RESPONSE, content="r")],
            custom_role_conversions={"tool-response": "user"},
        )
        assert kwargs["messages"][0]["role"] == "user"

    def test_tool_schema_generation(self):
        model = make_model()
        kwargs = model._prepare_completion_kwargs(
            messages=[ChatMessage(role=MessageRole.USER, content="hi")],
            tools_to_call_from=[FakeTool()],
        )
        schema = kwargs["tools"][0]
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["name"] == "search"
        assert fn["parameters"]["properties"]["query"]["type"] == "string"
        assert fn["parameters"]["required"] == ["query"]  # optional param excluded

    def test_stop_sequences_forwarded(self):
        model = make_model()
        kwargs = model._prepare_completion_kwargs(
            messages=[ChatMessage(role=MessageRole.USER, content="hi")],
            stop_sequences=["\nObservation"],
        )
        assert kwargs["stop"] == ["\nObservation"]

    def test_flatten_messages_as_text(self):
        model = make_model(flatten_messages_as_text=True)
        kwargs = model._prepare_completion_kwargs(
            messages=[
                ChatMessage(role=MessageRole.SYSTEM, content="sys"),
                ChatMessage(role=MessageRole.USER, content="hi"),
            ]
        )
        assert "messages" not in kwargs
        assert "sys" in kwargs["prompt"] and "hi" in kwargs["prompt"]


class TestParseToolCalls:
    def test_parses_text_tool_call(self):
        model = make_model()
        msg = ChatMessage(role=MessageRole.ASSISTANT, content='{"name": "search", "arguments": {"query": "q"}}')
        parsed = model.parse_tool_calls(msg)
        assert parsed.tool_calls[0].function.name == "search"
        assert parsed.tool_calls[0].function.arguments == {"query": "q"}  # str parsed to dict

    def test_no_content_no_tool_calls_raises(self):
        model = make_model()
        with pytest.raises(ModelBehaviorError):
            model.parse_tool_calls(ChatMessage(role=MessageRole.ASSISTANT, content=None))


class TestValidateResponseChoices:
    def test_error_dict_raises_provider_error(self):
        class R:
            error = {"message": "boom", "code": 500}
            choices = None

        with pytest.raises(ModelProviderError):
            _validate_response_choices(R())

    def test_no_choices_raises_provider_error(self):
        class R:
            error = None
            choices = None

            def model_dump(self):
                return {}

        with pytest.raises(ModelProviderError):
            _validate_response_choices(R())

    def test_valid_response_passes(self):
        class R:
            error = None
            choices = ["ok"]

        _validate_response_choices(R())  # should not raise
