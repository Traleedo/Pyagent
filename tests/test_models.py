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
        # tool-response travels as a user turn: role "tool" would require a
        # matching tool_call_id that memory does not thread through.
        assert roles == ["system", "user", "assistant", "user"]
        assert kwargs["messages"][2]["tool_calls"][0]["function"]["name"] == "search"
        # native tool-call arguments must be a JSON string for real providers
        assert kwargs["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"query": "x"}'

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


class TestProviderMessageConversion:
    """OpenAI-protocol hardening of _convert_message_to_dict (M2.5).

    Real endpoints 400 on: role "tool" without tool_call_id, list content
    where a string is expected, and non-JSON-string tool-call arguments.
    """

    def test_tool_response_becomes_user_turn_with_string_content(self):
        msg = ChatMessage(
            role=MessageRole.TOOL_RESPONSE,
            content=[{"type": "text", "text": "Observation:\n5"}],
        )
        converted = BaseModel._convert_message_to_dict(msg)
        assert converted["role"] == "user"
        assert converted["content"] == "Observation:\n5"  # string, not blocks

    def test_content_blocks_flattened_to_string(self):
        msg = ChatMessage(
            role=MessageRole.USER,
            content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        )
        converted = BaseModel._convert_message_to_dict(msg)
        assert converted["content"] == "a\nb"

    def test_native_tool_call_arguments_serialized_to_json_string(self):
        msg = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=None,
            tool_calls=[
                {"id": "c1", "type": "function",
                 "function": {"name": "search", "arguments": {"query": "x"}}}
            ],
        )
        converted = BaseModel._convert_message_to_dict(msg)
        call = converted["tool_calls"][0]
        assert call["id"] == "c1"
        assert call["type"] == "function"
        assert call["function"]["arguments"] == '{"query": "x"}'
        assert "description" not in call["function"]  # providers reject null extras

    def test_tool_call_text_message_becomes_assistant(self):
        msg = ChatMessage(role=MessageRole.TOOL_CALL, content="Calling tools: [...]")
        converted = BaseModel._convert_message_to_dict(msg)
        assert converted["role"] == "assistant"
        assert converted["content"] == "Calling tools: [...]"

    def test_custom_role_conversion_takes_precedence(self):
        msg = ChatMessage(role=MessageRole.TOOL_RESPONSE, content="r")
        converted = BaseModel._convert_message_to_dict(
            msg, custom_role_conversions={"tool-response": "tool"}
        )
        assert converted["role"] == "tool"  # escape hatch for callers that thread call ids
