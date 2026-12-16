"""Deterministic helpers for this product, built stage by stage by the coding agent from the mold.

Each helper is a pure function registered in HELPERS with a one-line doc. The runtime model calls them
for every calculation instead of doing arithmetic itself. A helper is registered only after it passed
the examiner's checks (which the builder never sees). This file starts empty on purpose.
"""

from __future__ import annotations

from typing import Any, Callable

HELPERS: dict[str, dict[str, Any]] = {}


def helper(doc: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        HELPERS[fn.__name__] = {"fn": fn, "doc": doc}
        return fn
    return wrap

import datetime  # noqa: E402,F401
import math  # noqa: E402,F401


# --- stage: generate_idempotency_key ---
@helper("Returns a composite idempotency key string formatted for payment or refund requests.")
def generate_idempotency_key(prefix: str, entity_id: str, action: str) -> str:
    if not isinstance(prefix, str) or not isinstance(entity_id, str) or not isinstance(action, str):
        raise TypeError("All arguments must be strings")
    return f"{prefix}-{entity_id}-{action}"


# --- stage: calculate_refund_amount ---
@helper("Returns the allowable refund amount in cents, clamped between 0 and total charged cents.")
def calculate_refund_amount(charged_cents: int, refund_requested_cents: int) -> int:
    return max(0, min(charged_cents, refund_requested_cents))
