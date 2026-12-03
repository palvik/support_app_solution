"""Bounding one request: a model-call budget and a cooperative deadline.

A timeout limits ONE call to the provider. A request makes several model calls, each of which
the SDK may retry, and calls tools in between, so a request's worst case is far longer than one
timeout. Two bounds make it finite:

- a model-call budget (LangChain's ModelCallLimitMiddleware, configured in agent.py), and
- a deadline for the whole request, checked before every model call (below).

The deadline is cooperative: it never interrupts a call already in flight, because Python cannot
safely stop one. So a request can overrun its deadline by at most one model call: with the SDK's
two retries, up to three times settings.model_timeout_seconds.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage

DEADLINE_MESSAGE = 'Request deadline exceeded before the next model call.'


@dataclass
class RequestContext:
    """Per-request values the service passes to the agent. Not part of the conversation state,
    so a run resumed after an approval gets a fresh deadline, not the one from hours ago."""

    deadline_at: float | None = None  # in the units of the middleware's clock
    run: Any = None  # the request's RunRecord (app/recording.py), or None when not recording


class RequestDeadlineMiddleware(AgentMiddleware):
    """Before each model call: if the request's deadline has passed, end the run instead."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        super().__init__()
        self.clock = clock

    @hook_config(can_jump_to=['end'])
    def before_model(self, state, runtime) -> dict | None:
        deadline = getattr(runtime.context, 'deadline_at', None)
        if deadline is not None and self.clock() >= deadline:
            return {'jump_to': 'end', 'messages': [AIMessage(content=DEADLINE_MESSAGE)]}
        return None
