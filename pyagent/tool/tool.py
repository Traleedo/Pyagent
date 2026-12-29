import inspect
import keyword
import logging
import textwrap
from abc import ABC, abstractmethod
from functools import wraps
from typing import Any

from ..core.errors import ToolDefinitionError, ToolExecutionError

logger = logging.getLogger(__name__)

AUTHORIZED_TYPES = [
    "string",
    "boolean",
    "integer",
    "number",
    "image",
    "audio",
    "array",
    "object",
    "any",
    "null",
]

def validate_after_init(cls):
    original_init = cls.__init__

    @wraps(original_init)
    def new_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.validate_arguments()

    cls.__init__ = new_init
    return cls

class BaseTool(ABC):
    name: str

    @abstractmethod
    def __call__(self, *args, **kwargs) -> Any:
        pass


class Tool(BaseTool):
    name: str
    description: str | None = None
    inputs: dict[str, dict[str,str|type|bool]]
    output_type: str
    output_schema:dict[str,Any] | None = None
    #: Executor-level budget for THIS tool, overriding the executor's default
    #: when a call legitimately runs long (a sub-agent delegation is a whole
    #: agent run). ``None`` keeps the executor default.
    execution_timeout: float | None = None

    def __init__(self,*args,**kwargs):
        self.is_initialized = False

    def __init_subclass__(cls,**kwargs):
        super().__init_subclass__(**kwargs)
        validate_after_init(cls)

    def forward(self,*args,**kwargs):
        raise NotImplementedError("Subclasses must implement the forward method.")

    def __call__(self, *args, **kwargs):
        if not self.is_initialized:
            self.set_up()
        # Accepted for smolagents-compat call sites; input sanitization is not implemented yet.
        kwargs.pop("sanitize_inputs_outputs", None)
        logger.debug(f"Calling tool '{self.name}' with args={args} kwargs={kwargs}")
        try:
            outputs = self.forward(*args, **kwargs)
        except Exception as e:
            raise ToolExecutionError(
                f"Error when calling tool '{self.name}': {type(e).__name__}: {e}"
            ) from e
        return outputs

    def set_up(self):
        self.is_initialized = True

    def to_tool_calling_prompt(self) -> str:
        """Compact prompt block describing this tool, used to render system prompts."""
        description = textwrap.dedent(self.description or "").strip()
        args = [
            f"    - {name}: {spec['type']}{' (optional)' if spec.get('optional') or spec.get('nullable') else ''} — {spec.get('description', '')}"
            for name, spec in self.inputs.items()
        ]
        lines = [f"- {self.name}: {description}"]
        if args:
            lines.append("    Takes inputs:")
            lines.extend(args)
        else:
            lines.append("    Takes no inputs.")
        lines.append(f"    Returns an output of type: {self.output_type}")
        return "\n".join(lines)

    def validate_arguments(self):
        required_attributes = {
            "description": str,
            "name": str,
            "inputs": dict,
            "output_type": str,
        }
        # Validate class attributes
        for attr, expected_type in required_attributes.items():
            attr_value = getattr(self, attr, None)
            if attr_value is None:
                raise ToolDefinitionError(f"You must set an attribute {attr}.")
            if not isinstance(attr_value, expected_type):
                raise ToolDefinitionError(
                    f"Attribute {attr} should have type {expected_type.__name__}, got {type(attr_value)} instead."
                )

        # Validate optional output_schema attribute
        output_schema = getattr(self, "output_schema", None)
        if output_schema is not None and not isinstance(output_schema, dict):
            raise ToolDefinitionError(f"Attribute output_schema should have type dict, got {type(output_schema)} instead.")

        def is_valid_name(name: str) -> bool:
            return name.isidentifier() and not keyword.iskeyword(name) if isinstance(name, str) else False

        # - Validate name
        if not is_valid_name(self.name):
            raise ToolDefinitionError(
                f"Invalid Tool name '{self.name}': must be a valid Python identifier and not a reserved keyword"
            )
        # Validate inputs
        for input_name, input_content in self.inputs.items():
            if not isinstance(input_content, dict):
                raise ToolDefinitionError(f"Input '{input_name}' should be a dictionary.")
            if not ("type" in input_content and "description" in input_content):
                raise ToolDefinitionError(
                    f"Input '{input_name}' should have keys 'type' and 'description', has only {list(input_content.keys())}."
                )
            # Get input_types as a list, whether from a string or list
            if isinstance(input_content["type"], str):
                input_types = [input_content["type"]]
            elif isinstance(input_content["type"], list):
                input_types = input_content["type"]
                # Check if all elements are strings
                if not all(isinstance(t, str) for t in input_types):
                    raise ToolDefinitionError(
                        f"Input '{input_name}': when type is a list, all elements must be strings, got {input_content['type']}"
                    )
            else:
                raise ToolDefinitionError(
                    f"Input '{input_name}': type must be a string or list of strings, got {type(input_content['type']).__name__}"
                )
            # Check all types are authorized
            invalid_types = [t for t in input_types if t not in AUTHORIZED_TYPES]
            if invalid_types:
                raise ToolDefinitionError(f"Input '{input_name}': types {invalid_types} must be one of {AUTHORIZED_TYPES}")
        # Validate output type
        if getattr(self, "output_type", None) not in AUTHORIZED_TYPES:
            raise ToolDefinitionError(
                f"Output type {getattr(self, 'output_type', None)} must be one of {AUTHORIZED_TYPES}"
            )

        # Validate forward function signature, except for Tools that use a "generic" signature (PipelineTool, SpaceToolWrapper, LangChainToolWrapper)
        if not (
            hasattr(self, "skip_forward_signature_validation")
            and getattr(self, "skip_forward_signature_validation") is True
        ):
            signature = inspect.signature(self.forward)
            actual_keys = set(key for key in signature.parameters.keys() if key != "self")
            expected_keys = set(self.inputs.keys())
            if actual_keys != expected_keys:
                raise ToolDefinitionError(
                    f"In tool '{self.name}', 'forward' method parameters were {actual_keys}, but expected {expected_keys}. "
                    f"It should take 'self' as its first argument, then its next arguments should match the keys of tool attribute 'inputs'."
                )


