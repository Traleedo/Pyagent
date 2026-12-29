import json
import keyword
import random
import re
import time
from enum import Enum
from logging import Logger
from typing import Any, Callable

from jinja2 import Environment, StrictUndefined
def parse_json_blob(json_blob: str) -> tuple[dict[str, str], str]:
    "Extracts the JSON blob from the input and returns the JSON data and the rest of the input."
    try:
        first_accolade_index = json_blob.find("{")
        last_accolade_index = [a.start() for a in list(re.finditer("}", json_blob))][-1]
        json_str = json_blob[first_accolade_index : last_accolade_index + 1]
        json_data = json.loads(json_str, strict=False)
        return json_data, json_blob[:first_accolade_index]
    except IndexError:
        raise ValueError("The model output does not contain any JSON blob.")
    except json.JSONDecodeError as e:
        place = e.pos
        if json_blob[place - 1 : place + 2] == "},\n":
            raise ValueError(
                "JSON is invalid: you probably tried to provide multiple tool calls in one action. PROVIDE ONLY ONE TOOL CALL."
            )
        raise ValueError(
            f"The JSON blob you used is invalid due to the following error: {e}.\n"
            f"JSON blob was: {json_blob}, decoding failed on that specific part of the blob:\n"
            f"'{json_blob[place - 4 : place + 5]}'."
        )

def parse_json_if_needed(arguments: str | dict) -> str | dict:
    if isinstance(arguments, dict):
        return arguments
    else:
        try:
            return json.loads(arguments)
        except Exception:
            return arguments
        
def make_json_serializable(obj: Any) -> Any:
    """Recursive function to make objects JSON serializable"""
    if obj is None:
        return None
    elif isinstance(obj, (str, int, float, bool)):
        # Try to parse string as JSON if it looks like a JSON object/array
        if isinstance(obj, str):
            try:
                if (obj.startswith("{") and obj.endswith("}")) or (obj.startswith("[") and obj.endswith("]")):
                    parsed = json.loads(obj)
                    return make_json_serializable(parsed)
            except json.JSONDecodeError:
                pass
        return obj
    elif isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, Enum):
        # Enum members must be unwrapped to their value BEFORE the __dict__ branch:
        # vars(member) contains __objclass__, which points back to the enum class
        # whose __dict__ contains the members again -> infinite recursion.
        return make_json_serializable(obj.value)
    elif hasattr(obj, "__dict__"):
        # For custom objects, convert their __dict__ to a serializable format
        return {"_type": obj.__class__.__name__, **{k: make_json_serializable(v) for k, v in obj.__dict__.items()}}
    else:
        # For any other type, convert to string
        return str(obj)
    
class RateLimiter:
    """Simple rate limiter to control the number of requests per minute."""
    def __init__(self, requests_per_minute: float | None = None):
        self._enabled = requests_per_minute is not None
        self._interval = 60.0 / requests_per_minute if self._enabled else 0.0
        self._last_call = 0.0

    def throttle(self):
        """Pause execution to respect the rate limit, if enabled."""
        if not self._enabled:
            return
        now = time.time()
        elapsed = now - self._last_call
        if elapsed < self._interval:
            time.sleep(self._interval - elapsed)
        self._last_call = time.time()


class Retrying:
    """Simple retrying controller. Inspired from library [tenacity](https://github.com/jd/tenacity/)."""

    def __init__(
        self,
        max_attempts: int = 1,
        wait_seconds: float = 0.0,
        exponential_base: float = 2.0,
        jitter: bool = True,
        retry_predicate: Callable[[BaseException], bool] | None = None,
        wait_for: Callable[[BaseException], float | None] | None = None,
        reraise: bool = False,
        before_sleep_logger: tuple[Logger, int] | None = None,
        after_logger: tuple[Logger, int] | None = None,
    ):
        self.max_attempts = max_attempts
        self.wait_seconds = wait_seconds
        self.exponential_base = exponential_base
        self.jitter = jitter
        self.retry_predicate = retry_predicate
        self.wait_for = wait_for
        self.reraise = reraise
        self.before_sleep_logger = before_sleep_logger
        self.after_logger = after_logger

    def __call__(self, fn, *args: Any, **kwargs: Any) -> Any:
        start_time = time.time()
        delay = self.wait_seconds

        for attempt_number in range(1, self.max_attempts + 1):
            try:
                result = fn(*args, **kwargs)

                # Log after successful call if we had retries
                if self.after_logger and attempt_number > 1:
                    logger, log_level = self.after_logger
                    seconds = time.time() - start_time
                    fn_name = getattr(fn, "__name__", repr(fn))
                    logger.log(
                        log_level,
                        f"Finished call to '{fn_name}' after {seconds:.3f}(s), this was attempt n°{attempt_number}/{self.max_attempts}.",
                    )

                return result

            except BaseException as e:
                # Check if we should retry
                should_retry = self.retry_predicate(e) if self.retry_predicate else False

                # If this is the last attempt or we shouldn't retry, raise
                if not should_retry or attempt_number >= self.max_attempts:
                    if self.reraise:
                        raise
                    raise

                # Log after failed attempt
                if self.after_logger:
                    logger, log_level = self.after_logger
                    seconds = time.time() - start_time
                    fn_name = getattr(fn, "__name__", repr(fn))
                    logger.log(
                        log_level,
                        f"Finished call to '{fn_name}' after {seconds:.3f}(s), this was attempt n°{attempt_number}/{self.max_attempts}.",
                    )

                # Exponential backoff with jitter
                # https://cookbook.openai.com/examples/how_to_handle_rate_limits#example-3-manual-backoff-implementation
                # A per-error start (``wait_for``) keeps short blips on a short
                # curve while rate limits keep the long default one.
                base = self.wait_for(e) if self.wait_for is not None else None
                if base is not None:
                    delay = base * (self.exponential_base ** (attempt_number - 1))
                else:
                    delay *= self.exponential_base * (1 + self.jitter * random.random())

                # Log before sleeping
                if self.before_sleep_logger:
                    logger, log_level = self.before_sleep_logger
                    fn_name = getattr(fn, "__name__", repr(fn))
                    logger.log(
                        log_level,
                        f"Retrying {fn_name} in {delay} seconds as it raised {e.__class__.__name__}: {e}.",
                    )

                # Sleep before next attempt
                if delay > 0:
                    time.sleep(delay)

def sanitize_for_rich(value) -> str:
    
    if value is None:
        s = ""
    elif isinstance(value, str):
        s = value
    elif isinstance(value, (bytes, bytearray, memoryview)):
        s = bytes(value).decode("utf-8", errors="replace")
    else:
        s = str(value)

    out: list[str] = []
    for ch in s:
        code = ord(ch)
        if ch in ("\n", "\t", "\r"):
            out.append(ch)
        elif code < 32 or code == 127:
            out.append(f"\\x{code:02x}")
        else:
            out.append(ch)
    return "".join(out)


def is_valid_name(name: str) -> bool:
    return name.isidentifier() and not keyword.iskeyword(name) if isinstance(name, str) else False


#: Shared jinja environment for prompts AND workflow-argument templates.
#: Custom filters beyond jinja's built-ins are registered here so the Planner
#: only ever emits expressions the engine can actually evaluate.
_JINJA_ENV = Environment(undefined=StrictUndefined)
_JINJA_ENV.filters["splitlines"] = lambda value: str(value).splitlines()


def populate_template(template: str, variables: dict[str, Any]) -> str:
    """Render a jinja template with strict variables (moved from runtime in M3:
    both the runtime and the context engine render prompt templates)."""
    try:
        return _JINJA_ENV.from_string(template).render(**variables)
    except Exception as e:
        raise Exception(f"Error during jinja template rendering: {type(e).__name__}: {e}")


def render_state_template(template: str, state: dict) -> str:
    """Render a workflow-argument template against workflow state.

    Model-authored templates use dot paths (``outputs.list-root``), but jinja
    parses hyphens as subtraction (``list - root``) → UndefinedError. Convert
    dot paths to bracket syntax (``outputs["list-root"]``) before rendering.
    """
    converted = re.sub(
        r"\b(outputs|inputs)\.([A-Za-z0-9_\-]+)",
        r'\1["\2"]',
        template,
    )
    return populate_template(converted, state)

def _get_json_schema_type(python_type) -> dict:
    """Map a Python type to its JSON-schema type equivalent (for tool argument validation)."""
    python_type_str = str(python_type)
    if python_type_str in ("<class 'str'>", "<enum 'str'>"):
        json_schema_type = "string"
    elif "list" in python_type_str or "tuple" in python_type_str:
        json_schema_type = "array"
    elif "dict" in python_type_str:
        json_schema_type = "object"
    elif "bool" in python_type_str:
        json_schema_type = "boolean"
    elif "int" in python_type_str:
        json_schema_type = "integer"
    elif "float" in python_type_str:
        json_schema_type = "number"
    elif "Image" in python_type_str:
        json_schema_type = "image"
    else:
        json_schema_type = "any"
    return {"type": json_schema_type}
