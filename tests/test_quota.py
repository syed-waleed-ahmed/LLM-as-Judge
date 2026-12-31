"""Call budgets and the quota-enforcing provider wrapper."""

from __future__ import annotations

import threading

import pytest

from llm_judge.config import Settings
from llm_judge.exceptions import ProviderError
from llm_judge.judge import Judge
from llm_judge.providers import CallBudget, MockProvider, QuotaExceededError, QuotaProvider


def test_budget_counts_refunds_and_resets():
    now = [0.0]
    budget = CallBudget(2, name="daily budget", window_seconds=60, clock=lambda: now[0])
    assert budget.try_consume() and budget.try_consume()
    assert not budget.try_consume() and budget.remaining == 0 and budget.used == 2
    budget.refund()
    assert budget.remaining == 1
    now[0] = 61.0  # a new window
    assert budget.used == 0 and budget.remaining == 2


def test_quota_provider_enforces_every_budget_all_or_nothing():
    session, daily = CallBudget(5, name="session budget"), CallBudget(1, name="daily budget")
    provider = QuotaProvider(MockProvider(), [session, daily])
    assert provider.name == "mock" and provider.model == "mock-heuristic-v1"
    assert provider.health().ok  # optional extras are delegated

    judge = Judge(provider=provider, settings=Settings(_env_file=None))
    judge.evaluate_pointwise("Explain DNS", "DNS maps names to addresses.")
    with pytest.raises(QuotaExceededError, match="daily budget of 1") as exc:
        judge.evaluate_pointwise("Explain DNS", "DNS maps names to addresses.")
    assert exc.value.retryable is False
    assert session.used == 1  # the refused call was refunded to the session budget


def test_retries_and_bias_runs_are_charged():
    budget = CallBudget(10)
    settings = Settings(_env_file=None, mitigate_position_bias=True)
    Judge(provider=QuotaProvider(MockProvider(), [budget]), settings=settings).evaluate(
        "t", "a detailed answer", "short", "Helpfulness"
    )
    assert budget.used == 2


@pytest.mark.parametrize(
    ("error", "used"),
    [
        # Refused with "try again in 5s": it never ran, and Groq doesn't count it either.
        (ProviderError("429", retryable=True, retry_after=5.0), 0),
        # A timeout or a server error may have been processed, so it stays charged.
        (ProviderError("timed out", retryable=True), 1),
        (ProviderError("bad request", retryable=False), 1),
    ],
)
def test_only_a_rate_limited_request_is_given_back(error, used):
    class Failing:
        model = "m"

        def complete_json(self, messages):
            raise error

    session, daily = CallBudget(5), CallBudget(5)
    provider = QuotaProvider(Failing(), [session, daily])
    with pytest.raises(ProviderError):
        provider.complete_json([{"role": "user", "content": "x"}])
    assert (session.used, daily.used) == (used, used)


def test_a_call_given_back_after_its_window_is_not_taken_off_the_next():
    now = [0.0]
    budget = CallBudget(2, name="daily budget", window_seconds=60, clock=lambda: now[0])

    class SlowToRefuse:
        model = "m"

        def complete_json(self, messages):
            now[0] = 61.0  # the answer comes in the next window, in which another worker called
            other = threading.Thread(target=budget.try_consume)
            other.start()
            other.join(timeout=10)
            raise ProviderError("429", retryable=True, retry_after=1.0)

    with pytest.raises(ProviderError):
        QuotaProvider(SlowToRefuse(), [budget]).complete_json([{"role": "user", "content": "x"}])
    assert budget.used == 1 and budget.remaining == 1  # the other worker's call still counts
