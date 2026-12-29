from __future__ import annotations

import inspect
import json
import logging
import uuid
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

from ..core.errors import ModelBehaviorError, ModelProviderError
from ..core.monitor import TokenUsage
from ..utils import RateLimiter, Retrying, parse_json_blob, parse_json_if_needed
from .schema import (
    ChatMessage,
    ChatMessageStreamDelta,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    ChatMessageToolCallStreamDelta,
    MessageRole,
)

if TYPE_CHECKING:  # model layer must not depend on tool layer at runtime
    from ..tool.tool import Tool

logger = logging.getLogger(__name__)


RETRY_WAIT = 60
RETRY_MAX_ATTEMPTS = 3
RETRY_EXPONENTIAL_BASE = 2
RETRY_JITTER = True
STRUCTURED_GENERATION_PROVIDERS = ["cerebras", "fireworks-ai"]


def _cached_tokens_from_usage(usage) -> int:
    """Extract cached prompt tokens from an OpenAI-compatible usage object.

    OpenAI reports ``prompt_tokens_details.cached_tokens``; DeepSeek reports
    ``prompt_cache_hit_tokens``. Defensive chains: anything missing or None
    means "not reported" -> 0.
    """
    for reader in (
        lambda: usage.prompt_tokens_details.cached_tokens,
        lambda: usage.prompt_cache_hit_tokens,
    ):
        try:
            value = reader()
        except AttributeError:
            continue
        if value:
            return int(value)
    return 0


def is_rate_limit_error(exception: BaseException) -> bool:
    """Check if the exception is a rate limit error."""
    error_str = str(exception).lower()
    if "insufficient_quota" in error_str:
        # More retries cannot restore the account's credits.
        return False
    return (
        "429" in error_str
        or "rate limit" in error_str
        or "too many requests" in error_str
        or "rate_limit" in error_str
    )


#: First wait before retrying a dropped connection / timeout / 5xx (then it
#: doubles). Rate limits keep the long RETRY_WAIT curve.
TRANSIENT_RETRY_WAIT = 2.0


def is_transient_provider_error(exception: BaseException) -> bool:
    """Worth retrying: rate limits, and short blips — a dropped connection, a
    timeout, a 5xx. Not billing, auth or validation errors: a 402 "Insufficient
    Balance" only resolves when the operator tops up.

    Only 429s used to be retried, so ONE dropped connection ended whatever it
    hit — in a tracked session a 25-minute, 62-step delegation (3.9M input
    tokens) died with "Connection error." and was restarted from scratch."""
    if is_rate_limit_error(exception):
        return True
    if type(exception).__name__ in ("APIConnectionError", "APITimeoutError"):
        return True
    status = getattr(exception, "status_code", None)
    return isinstance(status, int) and status >= 500


def retry_wait_for(exception: BaseException) -> float | None:
    """Backoff start for one failed provider call; ``None`` = the caller's
    default exponential curve (rate limits)."""
    return None if is_rate_limit_error(exception) else TRANSIENT_RETRY_WAIT


def get_tool_call_from_text(text: str, tool_name_key: str, tool_arguments_key: str) -> ChatMessageToolCall:
    tool_call_dictionary, _ = parse_json_blob(text)
    try:
        tool_name = tool_call_dictionary[tool_name_key]
    except Exception as e:
        raise ModelBehaviorError(
            f"Tool call needs to have a key '{tool_name_key}'. Got keys: {list(tool_call_dictionary.keys())} instead"
        ) from e
    tool_arguments = tool_call_dictionary.get(tool_arguments_key, None)
    if isinstance(tool_arguments, str):
        tool_arguments = parse_json_if_needed(tool_arguments)
    return ChatMessageToolCall(
        id=str(uuid.uuid4()),
        type="function",
        function=ChatMessageToolCallFunction(name=tool_name, arguments=tool_arguments),
    )


def remove_content_after_stop_sequences(content: str | None, stop_sequences: list[str] | None) -> str | None:
    """Remove content after any stop sequence is encountered.

    Some providers may return ``None`` content (for example when responding purely with tool calls),
    so we skip processing in that case.
    """
    if content is None or not stop_sequences:
        return content

    for stop_seq in stop_sequences:
        split = content.split(stop_seq)
        content = split[0]
    return content


def _validate_response_choices(response: Any) -> None:
    """Raise a useful error when a provider returns an error payload or no choices."""
    error = getattr(response, "error", None)
    if isinstance(error, dict):
        message = error.get("message")
        code = error.get("code")
    else:
        message = getattr(error, "message", None)
        code = getattr(error, "code", None)
    if isinstance(message, str) and message:
        detail = f"{message} (code {code})" if code is not None else message
        raise ModelProviderError(detail)
    if isinstance(error, dict) and error:
        raise ModelProviderError(f"Provider returned error: {error}")

    if not getattr(response, "choices", None):
        details = response.model_dump() if hasattr(response, "model_dump") else response
        raise ModelProviderError(
            f"Unexpected API response: response contained no choices. Response details: {details}"
        )

def agglomerate_stream_deltas(
    stream_deltas: list[ChatMessageStreamDelta], role: MessageRole = MessageRole.ASSISTANT
) -> ChatMessage:
    """
    Agglomerate a list of stream deltas into a single stream delta.
    """
    accumulated_tool_calls: dict[int, ChatMessageToolCallStreamDelta] = {}
    accumulated_content = ""
    total_input_tokens = 0
    total_output_tokens = 0
    total_cached_tokens = 0
    for stream_delta in stream_deltas:
        if stream_delta.token_usage:
            total_input_tokens += stream_delta.token_usage.input_tokens
            total_output_tokens += stream_delta.token_usage.output_tokens
            total_cached_tokens += getattr(stream_delta.token_usage, "cached_tokens", 0) or 0
        if stream_delta.content:
            accumulated_content += stream_delta.content
        if stream_delta.tool_calls:
            for tool_call_delta in stream_delta.tool_calls:  # ?ormally there should be only one call at a time
                # Extend accumulated_tool_calls list to accommodate the new tool call if needed
                if tool_call_delta.index is not None:
                    if tool_call_delta.index not in accumulated_tool_calls:
                        accumulated_tool_calls[tool_call_delta.index] = ChatMessageToolCallStreamDelta(
                            id=tool_call_delta.id,
                            type=tool_call_delta.type,
                            function=ChatMessageToolCallFunction(name="", arguments=""),
                        )
                    # Update the tool call at the specific index
                    tool_call = accumulated_tool_calls[tool_call_delta.index]
                    if tool_call_delta.id:
                        tool_call.id = tool_call_delta.id
                    if tool_call_delta.type:
                        tool_call.type = tool_call_delta.type
                    if tool_call_delta.function:
                        if tool_call_delta.function.name and len(tool_call_delta.function.name) > 0:
                            tool_call.function.name = tool_call_delta.function.name
                        if tool_call_delta.function.arguments:
                            tool_call.function.arguments += tool_call_delta.function.arguments
                else:
                    raise ValueError(f"Tool call index is not provided in tool delta: {tool_call_delta}")

    return ChatMessage(
        role=role,
        content=accumulated_content,
        tool_calls=[
            ChatMessageToolCall(
                function=ChatMessageToolCallFunction(
                    name=tool_call_stream_delta.function.name,
                    arguments=tool_call_stream_delta.function.arguments,
                ),
                id=tool_call_stream_delta.id or "",
                type="function",
            )
            for tool_call_stream_delta in accumulated_tool_calls.values()
            if tool_call_stream_delta.function
        ],
        token_usage=TokenUsage(
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            cached_tokens=total_cached_tokens,
        ),
    )
class BaseModel:
    """
    Base class for all models in the application.

    The runtime talks to models only through this interface: it sends
    framework-owned ``ChatMessage`` objects and receives framework-owned
    ``ChatMessage`` back. Provider-specific payloads never leave the adapter.
    """

    #: Whether the provider supports a native `stop` parameter.
    supports_stop_parameter: bool = True

    def __init__(
        self,
        flatten_messages_as_text: bool = False,
        tool_name_key: str = "name",
        tool_arguments_key: str = "arguments",
        model_id: str | None = None,
        **kwargs,
    ):
        logger.info("Initializing BaseModel")
        self.flatten_messages_as_text = flatten_messages_as_text
        self.tool_name_key = tool_name_key
        self.tool_arguments_key = tool_arguments_key
        self.kwargs = kwargs
        self.model_id: str | None = model_id

    def generate(
        self,
        messages: list[ChatMessage],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> ChatMessage:
        raise NotImplementedError("Subclasses must implement the generate method.")

    def parse_tool_calls(self, message: ChatMessage) -> ChatMessage:
        """Sometimes APIs do not return the tool call as a specific object, so we need to parse it."""
        message.role = MessageRole.ASSISTANT  # Overwrite role if needed
        if not message.tool_calls:
            if message.content is None:
                raise ModelBehaviorError("Message contains no content and no tool calls")
            message.tool_calls = [
                get_tool_call_from_text(message.content, self.tool_name_key, self.tool_arguments_key)
            ]
        if len(message.tool_calls) == 0:
            raise ModelBehaviorError("No tool call was found in the model output")
        for tool_call in message.tool_calls:
            tool_call.function.arguments = parse_json_if_needed(tool_call.function.arguments)
        return message

    # ------------------------------------------------------------------
    # Provider-independent payload preparation. Converts framework types
    # (ChatMessage / Tool) into provider-shaped kwargs. This is where
    # "provider independence" actually happens, so it lives on the base.
    # ------------------------------------------------------------------

    def _prepare_completion_kwargs(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        convert_images_to_image_urls: bool = False,
        custom_role_conversions: dict[str, str] | None = None,
        model: str | None = None,
        flatten_messages_as_text: bool | None = None,
        **kwargs,
    ) -> dict:
        completion_kwargs: dict[str, Any] = {**self.kwargs, **kwargs}
        completion_kwargs["model"] = model if model is not None else self.model_id

        flatten = self.flatten_messages_as_text if flatten_messages_as_text is None else flatten_messages_as_text
        if flatten:
            completion_kwargs["prompt"] = "\n".join(
                m.render_as_markdown() if isinstance(m, ChatMessage) else str(m) for m in messages
            )
        else:
            completion_kwargs["messages"] = [
                self._convert_message_to_dict(m, custom_role_conversions=custom_role_conversions)
                for m in messages
            ]

        if stop_sequences and self.supports_stop_parameter:
            completion_kwargs["stop"] = stop_sequences

        if tools_to_call_from:
            completion_kwargs["tools"] = [self._convert_tool_to_schema(tool) for tool in tools_to_call_from]
            completion_kwargs["tool_choice"] = "auto"

        if response_format:
            completion_kwargs["response_format"] = response_format

        return completion_kwargs

    @staticmethod
    def _convert_message_to_dict(
        message: ChatMessage | dict,
        custom_role_conversions: dict[str, str] | None = None,
    ) -> dict:
        if isinstance(message, dict):
            return message
        if not isinstance(message, ChatMessage):
            raise ModelBehaviorError(f"Unsupported message type for provider conversion: {type(message)}")

        message_dict = message.dict()  # role is a plain string here, raw is dropped

        role = message_dict.get("role")
        role_conversion = custom_role_conversions or {}
        if role in role_conversion:
            message_dict["role"] = role_conversion[role]
        elif role == MessageRole.TOOL_CALL.value:
            message_dict["role"] = "assistant"
        elif role == MessageRole.TOOL_RESPONSE.value:
            # Memory does not thread per-call ids (one step can hold several
            # parallel calls), and role:"tool" REQUIRES a matching tool_call_id
            # per message — so observations travel as user turns. Callers who
            # manage ids themselves can override via custom_role_conversions.
            message_dict["role"] = "user"

        # OpenAI-compatible APIs expect plain string content, not content
        # blocks. (Non-text blocks — images — are not supported yet: M3.)
        content = message_dict.get("content")
        if isinstance(content, list):
            message_dict["content"] = "\n".join(
                block.get("text", "") for block in content if isinstance(block, dict)
            )

        # Native tool calls: arguments must be a JSON *string*, and providers
        # reject unknown/null fields such as description.
        tool_calls = message_dict.get("tool_calls")
        if tool_calls:
            normalized_calls = []
            for call in tool_calls:
                function = dict(call.get("function") or {})
                arguments = function.get("arguments")
                if not isinstance(arguments, str):
                    function["arguments"] = json.dumps(arguments)
                function.pop("description", None)
                normalized_calls.append(
                    {"id": call.get("id"), "type": call.get("type", "function"), "function": function}
                )
            message_dict["tool_calls"] = normalized_calls

        message_dict.pop("token_usage", None)
        return message_dict

    @staticmethod
    def _convert_tool_to_schema(tool: Tool) -> dict:
        """Convert a Tool into an OpenAI-compatible function schema."""
        properties: dict[str, Any] = {}
        required: list[str] = []
        for arg_name, arg_spec in tool.inputs.items():
            properties[arg_name] = {
                "type": arg_spec["type"],
                "description": arg_spec.get("description", ""),
            }
            if not (arg_spec.get("optional") or arg_spec.get("nullable")):
                required.append(arg_name)

        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    def to_dict(self) -> dict:
        """
        Converts the model into a JSON-compatible dictionary.
        """
        model_dictionary = {
            **self.kwargs,
            "model_id": self.model_id,
        }
        for attribute in [
            "custom_role_conversion",
            "temperature",
            "max_tokens",
            "provider",
            "timeout",
            "api_base",
            "torch_dtype",
            "device_map",
            "organization",
            "project",
            "azure_endpoint",
        ]:
            if hasattr(self, attribute):
                model_dictionary[attribute] = getattr(self, attribute)

        if self.flatten_messages_as_text:
            model_dictionary["flatten_messages_as_text"] = True

        dangerous_attributes = ["token", "api_key"]
        for attribute_name in dangerous_attributes:
            if hasattr(self, attribute_name):
                print(
                    f"For security reasons, we do not export the `{attribute_name}` attribute of your model. Please export it manually."
                )
        return model_dictionary

    @classmethod
    def from_dict(cls, model_dictionary: dict[str, Any]) -> "BaseModel":
        model_dictionary = model_dictionary.copy()
        if "flatten_messages_as_text" not in inspect.signature(cls.__init__).parameters:
            # Some subclasses hard-code this option in their constructor.
            model_dictionary.pop("flatten_messages_as_text", None)
        return cls(**model_dictionary)


class VLLMModel(BaseModel):
    """copied from https://github.com/huggingface/smolagents"""

    def __init__(
        self,
        model_id,
        model_kwargs: dict[str, Any] | None = None,
        apply_chat_template_kwargs: dict[str, Any] | None = None,
        **kwargs,
    ):
        import importlib

        def _is_package_available(package_name: str) -> bool:
            return importlib.util.find_spec(package_name) is not None

        if not _is_package_available("vllm"):
            raise ModuleNotFoundError("Please install 'vllm' extra to use VLLMModel: `pip install 'pyagent[vllm]'`")

        from vllm import LLM  # type: ignore

        self.model_kwargs = model_kwargs or {}
        self.apply_chat_template_kwargs = apply_chat_template_kwargs or {}
        super().__init__(**kwargs)
        self.model_id = model_id
        self.model = LLM(model=model_id, **self.model_kwargs)
        assert self.model is not None
        # Reuse the engine's tokenizer: it was loaded with the same revision and settings as the model
        self.tokenizer = self.model.get_tokenizer()
        self._is_vlm = False  # VLLMModel does not support vision models yet.

    def cleanup(self):
        import gc

        import torch
        from vllm.distributed.parallel_state import (  # type: ignore
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        destroy_model_parallel()
        if self.model is not None:
            # taken from https://github.com/vllm-project/vllm/issues/1908#issuecomment-2076870351
            del self.model.llm_engine.model_executor.driver_worker
        gc.collect()
        destroy_distributed_environment()
        torch.cuda.empty_cache()

    def generate(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> ChatMessage:
        from vllm import SamplingParams  # type: ignore
        from vllm.sampling_params import StructuredOutputsParams  # type: ignore

        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            flatten_messages_as_text=(not self._is_vlm),
            stop_sequences=stop_sequences,
            tools_to_call_from=tools_to_call_from,
            **kwargs,
        )
        # Override the OpenAI schema for VLLM compatibility
        structured_outputs = (
            StructuredOutputsParams(json=response_format["json_schema"]["schema"]) if response_format else None
        )

        messages = completion_kwargs.pop("messages", None) or [{"role": "user", "content": completion_kwargs.pop("prompt", "")}]
        prepared_stop_sequences = completion_kwargs.pop("stop", [])
        tools = completion_kwargs.pop("tools", None)
        completion_kwargs.pop("tool_choice", None)

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
            **self.apply_chat_template_kwargs,
        )
        if isinstance(prompt, list):  # Some vLLM tokenizers (Mistral) return token ids despite tokenize=False
            prompt = {"prompt_token_ids": prompt}

        sampling_params = SamplingParams(
            n=kwargs.get("n", 1),
            temperature=kwargs.get("temperature", 0.0),
            max_tokens=kwargs.get("max_tokens", 2048),
            stop=prepared_stop_sequences,
            structured_outputs=structured_outputs,
        )

        out = self.model.generate(
            prompt,
            sampling_params=sampling_params,
            **completion_kwargs,
        )

        output_text = out[0].outputs[0].text
        if stop_sequences is not None and not self.supports_stop_parameter:
            output_text = remove_content_after_stop_sequences(output_text, stop_sequences)
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=output_text,
            raw={"out": output_text, "completion_kwargs": completion_kwargs},
            token_usage=TokenUsage(
                input_tokens=len(out[0].prompt_token_ids),
                output_tokens=len(out[0].outputs[0].token_ids),
            ),
        )


class ApiModel(BaseModel):
    """Base for models accessed through a remote API: owns client creation, rate limiting, retrying."""

    def __init__(
        self,
        model_id: str,
        custom_role_conversions: dict[str, str] | None = None,
        client: Any | None = None,
        requests_per_minute: float | None = None,
        retry: bool = True,
        **kwargs,
    ):
        super().__init__(model_id=model_id, **kwargs)
        self.custom_role_conversions = custom_role_conversions or {}
        self.client = client or self.create_client()
        self.rate_limiter = RateLimiter(requests_per_minute)
        self.retryer = Retrying(
            max_attempts=RETRY_MAX_ATTEMPTS if retry else 1,
            wait_seconds=RETRY_WAIT,
            exponential_base=RETRY_EXPONENTIAL_BASE,
            jitter=RETRY_JITTER,
            retry_predicate=is_transient_provider_error,
            wait_for=retry_wait_for,
            reraise=True,
            before_sleep_logger=(logger, logging.INFO),
            after_logger=(logger, logging.INFO),
        )

    @staticmethod
    def _stream_usage_delta(usage) -> ChatMessageStreamDelta:
        """Build the single stream delta that reports a streamed request's token usage."""
        return ChatMessageStreamDelta(
            content="",
            token_usage=TokenUsage(
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
                cached_tokens=_cached_tokens_from_usage(usage),
            ),
        )

    def create_client(self):
        """Create the API client for the specific service."""
        raise NotImplementedError("Subclasses must implement this method to create a client")

    def _apply_rate_limit(self):
        """Apply rate limiting before making API calls."""
        self.rate_limiter.throttle()


class OpenAIModel(ApiModel):
    def __init__(
        self,
        model_id: str,
        api_base: str | None = None,
        api_key: str | None = None,
        organization: str | None = None,
        project: str | None = None,
        client_kwargs: dict[str, Any] | None = None,
        custom_role_conversions: dict[str, str] | None = None,
        flatten_messages_as_text: bool = False,
        **kwargs,
    ):
        self.client_kwargs = dict(client_kwargs or {})
        for key, value in (
            ("api_key", api_key),
            ("base_url", api_base),
            ("organization", organization),
            ("project", project),
        ):
            if value is not None:
                self.client_kwargs[key] = value
            else:
                self.client_kwargs.setdefault(key, None)
        super().__init__(
            model_id=model_id,
            custom_role_conversions=custom_role_conversions,
            flatten_messages_as_text=flatten_messages_as_text,
            **kwargs,
        )

    def create_client(self):
        try:
            import openai
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "Please install 'openai' extra to use OpenAIModel: `pip install 'pyagent[openai]'`"
            ) from e

        return openai.OpenAI(**self.client_kwargs)

    def generate_stream(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> Generator[ChatMessageStreamDelta]:
        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            model=self.model_id,
            custom_role_conversions=self.custom_role_conversions,
            convert_images_to_image_urls=True,
            **kwargs,
        )
        self._apply_rate_limit()
        usage = None
        for event in self.retryer(
            self.client.chat.completions.create,
            **completion_kwargs,
            stream=True,
            stream_options={"include_usage": True},
        ):
            if event.usage:
                # Usage is a total for the whole request: some providers repeat it on every chunk.
                usage = event.usage
            if event.choices:
                choice = event.choices[0]
                if choice.delta:
                    yield ChatMessageStreamDelta(
                        content=choice.delta.content,
                        tool_calls=[
                            ChatMessageToolCallStreamDelta(
                                index=delta.index,
                                id=delta.id,
                                type=delta.type,
                                function=delta.function,
                            )
                            for delta in choice.delta.tool_calls
                        ]
                        if choice.delta.tool_calls
                        else None,
                    )
                else:
                    if not getattr(choice, "finish_reason", None):
                        raise ModelBehaviorError(f"No content or tool calls in event: {event}")
        if usage is not None:
            yield self._stream_usage_delta(usage)

    def generate(
        self,
        messages: list[ChatMessage | dict],
        stop_sequences: list[str] | None = None,
        response_format: dict[str, str] | None = None,
        tools_to_call_from: list[Tool] | None = None,
        **kwargs,
    ) -> ChatMessage:
        completion_kwargs = self._prepare_completion_kwargs(
            messages=messages,
            stop_sequences=stop_sequences,
            response_format=response_format,
            tools_to_call_from=tools_to_call_from,
            model=self.model_id,
            custom_role_conversions=self.custom_role_conversions,
            convert_images_to_image_urls=True,
            **kwargs,
        )
        self._apply_rate_limit()
        response = self.retryer(self.client.chat.completions.create, **completion_kwargs)
        _validate_response_choices(response)
        content = response.choices[0].message.content
        if stop_sequences is not None and not self.supports_stop_parameter:
            content = remove_content_after_stop_sequences(content, stop_sequences)
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            tool_calls=response.choices[0].message.tool_calls,
            raw=response,
            token_usage=TokenUsage(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
                cached_tokens=_cached_tokens_from_usage(response.usage),
            )
            if getattr(response, "usage", None) is not None
            else None,
        )


OpenAIServerModel = OpenAIModel
