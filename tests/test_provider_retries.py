"""Provider-call retries: which failures are worth another attempt, and how
long to wait.

Only 429s used to be retried, so ONE dropped connection ended whatever it hit
— in a tracked session a 25-minute, 62-step delegation (3.9M input tokens)
died with "Connection error." and was restarted from scratch.
"""

import pytest

from pyagent.model.models import (
    TRANSIENT_RETRY_WAIT,
    is_transient_provider_error,
    retry_wait_for,
)
from pyagent.utils import Retrying


class APIConnectionError(Exception):
    pass


class APIStatusError(Exception):
    def __init__(self, status):
        super().__init__(f"Error code: {status} - server error")
        self.status_code = status


@pytest.mark.parametrize("error", [
    RuntimeError("Error code: 429 - Too Many Requests"),
    APIConnectionError("Connection error."),
    APIStatusError(500),
    APIStatusError(503),
])
def test_rate_limits_and_short_blips_are_retried(error):
    assert is_transient_provider_error(error)


@pytest.mark.parametrize("error", [
    RuntimeError("Error code: 402 - Insufficient Balance"),          # only a top-up fixes this
    RuntimeError("Error code: 401 - invalid api key"),
    RuntimeError("Error code: 400 - Invalid 'tools[15].function.name'"),
    RuntimeError("insufficient_quota"),
    ValueError("not a provider error"),
])
def test_billing_auth_and_validation_errors_fail_fast(error):
    assert not is_transient_provider_error(error)


def test_rate_limits_keep_the_long_curve_and_blips_get_a_short_one():
    assert retry_wait_for(RuntimeError("Error code: 429 - rate limit")) is None
    assert retry_wait_for(APIConnectionError("Connection error.")) == TRANSIENT_RETRY_WAIT


def test_retrying_waits_briefly_between_connection_attempts(monkeypatch):
    sleeps = []
    monkeypatch.setattr("pyagent.utils.time.sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr("pyagent.utils.random.random", lambda: 0.0)  # no jitter: exact numbers
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise APIConnectionError("Connection error.")
        return "ok"

    retryer = Retrying(max_attempts=3, wait_seconds=60, retry_predicate=is_transient_provider_error,
                       wait_for=retry_wait_for)
    assert retryer(flaky) == "ok"
    assert sleeps == [TRANSIENT_RETRY_WAIT, TRANSIENT_RETRY_WAIT * 2]   # seconds, not minutes


def test_gives_up_after_max_attempts_and_reraises_the_cause(monkeypatch):
    monkeypatch.setattr("pyagent.utils.time.sleep", lambda seconds: None)
    attempts = []

    def always_down():
        attempts.append(1)
        raise APIConnectionError("Connection error.")

    retryer = Retrying(max_attempts=3, wait_seconds=60, retry_predicate=is_transient_provider_error,
                       wait_for=retry_wait_for, reraise=True)
    with pytest.raises(APIConnectionError, match="Connection error"):
        retryer(always_down)
    assert len(attempts) == 3


def test_non_retryable_errors_are_not_retried_at_all():
    attempts = []

    def billing():
        attempts.append(1)
        raise RuntimeError("Error code: 402 - Insufficient Balance")

    retryer = Retrying(max_attempts=3, wait_seconds=60, retry_predicate=is_transient_provider_error)
    with pytest.raises(RuntimeError, match="402"):
        retryer(billing)
    assert len(attempts) == 1


def test_default_retrying_behaviour_is_unchanged():
    """Callers that pass no ``wait_for`` keep the exponential jittered curve."""
    import pyagent.utils as utils

    sleeps = []
    real_sleep, real_random = utils.time.sleep, utils.random.random
    utils.time.sleep = lambda seconds: sleeps.append(seconds)
    utils.random.random = lambda: 0.0
    try:
        calls = []

        def rate_limited():
            calls.append(1)
            if len(calls) < 2:
                raise RuntimeError("Error code: 429 - Too Many Requests")
            return "ok"

        retryer = Retrying(max_attempts=3, wait_seconds=60, retry_predicate=is_transient_provider_error)
        assert retryer(rate_limited) == "ok"
    finally:
        utils.time.sleep, utils.random.random = real_sleep, real_random
    assert sleeps == [120.0]  # 60 * base 2 * (1 + no jitter): the old curve
