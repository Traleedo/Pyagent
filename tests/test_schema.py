import json

import pytest

from pyagent.core.errors import ModelBehaviorError
from pyagent.core.monitor import TokenUsage
from pyagent.model.schema import ChatMessage, ChatMessageToolCall, MessageRole


class TestTokenUsage:
    def test_total_is_computed(self):
        usage = TokenUsage(input_tokens=3, output_tokens=5)
        assert usage.total_tokens == 8

    def test_dict(self):
        usage = TokenUsage(input_tokens=1, output_tokens=2)
        assert usage.dict() == {
            "input_tokens": 1,
            "output_tokens": 2,
            "cached_tokens": 0,
            "total_tokens": 3,
        }


class TestMessageRole:
    def test_roles(self):
        assert set(MessageRole.roles()) >= {"user", "assistant", "system"}

    def test_from_value(self):
        assert MessageRole("user") is MessageRole.USER


class TestChatMessage:
    def test_role_coercion_from_string(self):
        msg = ChatMessage(role="user", content="hi")
        assert msg.role is MessageRole.USER

    def test_tool_call_coercion_from_dict(self):
        msg = ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search", "arguments": {"q": "pyagent"}},
                }
            ],
        )
        assert isinstance(msg.tool_calls[0], ChatMessageToolCall)
        assert msg.tool_calls[0].function.name == "search"
        assert msg.tool_calls[0].function.arguments == {"q": "pyagent"}

    def test_dict_never_leaks_raw(self):
        msg = ChatMessage(role="user", content="hi", raw=object())
        d = msg.dict()
        assert "raw" not in d
        assert d["role"] == "user"

    def test_dict_json_serializable(self):
        msg = ChatMessage(role="assistant", content="done", token_usage=TokenUsage(1, 2))
        assert json.loads(msg.model_dump_json())["content"] == "done"

    def test_round_trip_from_dict(self):
        msg = ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "a.py"}},
                }
            ],
        )
        restored = ChatMessage.from_dict(msg.dict())
        assert restored.role is MessageRole.ASSISTANT
        assert restored.tool_calls[0].function.name == "read_file"

    def test_invalid_role_string_rejected(self):
        with pytest.raises(ValueError):
            ChatMessage(role="not_a_role", content="x")


class TestGetToolCallFromText:
    def test_parses_action_json(self):
        from pyagent.model.models import get_tool_call_from_text

        call = get_tool_call_from_text('{"name": "search", "arguments": {"q": "hi"}}', "name", "arguments")
        assert call.function.name == "search"
        assert call.function.arguments == {"q": "hi"}

    def test_missing_name_key_raises_model_behavior_error(self):
        from pyagent.model.models import get_tool_call_from_text

        with pytest.raises(ModelBehaviorError):
            get_tool_call_from_text('{"arguments": {}}', "name", "arguments")
