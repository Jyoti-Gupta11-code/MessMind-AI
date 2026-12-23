"""Per-investigation limits, reservation, and usage accounting."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
import json
from time import monotonic
from typing import ClassVar

from structured_report import ReportError


class BudgetError(ReportError):
    """A limit stopped the current investigation."""


@dataclass(frozen=True)
class Limits:
    API_CAP: ClassVar[int] = 2
    tool_calls: int = 4
    api_calls: int = 2
    tokens: int = 24000
    cost_microusd: int = 8000
    seconds: int = 20

    def __post_init__(self):
        for value, maximum, name in (
            (self.tool_calls, 5, "tool calls"), (self.api_calls, self.API_CAP, "API calls"),
            (self.tokens, 32000, "tokens"), (self.cost_microusd, 10000, "cost"),
            (self.seconds, 60, "seconds"),
        ):
            if type(value) is not int or not 0 <= value <= maximum:
                raise ReportError(f"Investigation limit for {name} must be an integer from 0 to {maximum}.")


class Budget:
    def __init__(self, limits):
        self.limits = limits
        self.deadline = monotonic() + limits.seconds
        self.api_calls = 0
        self.tool_calls = 0
        self.tokens = 0
        self.cost_microusd = 0

    def remaining_seconds(self):
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise BudgetError("Investigation time budget exhausted.")
        return remaining

    def claim_tool(self):
        self.remaining_seconds()
        if self.tool_calls >= self.limits.tool_calls:
            raise BudgetError("Investigation tool-call budget exhausted.")
        self.tool_calls += 1

    def check_api_capacity(self):
        self.remaining_seconds()
        if self.api_calls >= self.limits.api_calls:
            raise BudgetError("Investigation API request budget exhausted.")

    @staticmethod
    def cost(input_tokens, output_tokens, prices):
        amount = input_tokens * Decimal(str(prices[0])) + output_tokens * Decimal(str(prices[1]))
        return int(amount.to_integral_value(rounding=ROUND_CEILING))

    def reserve_live(self, payload, prices):
        self.check_api_capacity()
        if prices is None:
            raise ReportError("Verified model pricing is required for a live investigation budget.")
        # Budget against serialized bytes plus room for provider-side prompt framing.
        input_ceiling = len(json.dumps(payload, ensure_ascii=True).encode("utf-8")) + 512
        output_ceiling = payload["max_completion_tokens"]
        tokens = input_ceiling + output_ceiling
        cost = self.cost(input_ceiling, output_ceiling, prices)
        if self.tokens + tokens > self.limits.tokens:
            raise BudgetError("Investigation token budget exhausted before the request.")
        if self.cost_microusd + cost > self.limits.cost_microusd:
            raise BudgetError("Investigation estimated cost budget exhausted before the request.")
        self.api_calls += 1
        self.tokens += tokens
        self.cost_microusd += cost
        return tokens, cost

    def account_live(self, reservation, usage, prices):
        counts = tuple(getattr(usage, field, None)
                       for field in ("prompt_tokens", "completion_tokens", "total_tokens"))
        if all(type(count) is int and count >= 0 for count in counts):
            self.tokens += max(counts[0] + counts[1], counts[2]) - reservation[0]
            self.cost_microusd += self.cost(counts[0], counts[1], prices) - reservation[1]
        if self.tokens > self.limits.tokens or self.cost_microusd > self.limits.cost_microusd:
            raise BudgetError("Reported API usage exceeded the investigation budget. Stopping.")
        self.remaining_seconds()

    def claim_mock(self):
        self.check_api_capacity()
        self.api_calls += 1
