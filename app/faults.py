"""Fault injection: make a tool fail on purpose, so demos, tests and evaluation cases can show
what the application does when a dependency fails.

Nothing turns a fault on except code that calls `inject()`. The running API never does.
Faults are process-wide, which is fine for a demo or a test, and one more reason they stay out of
the server.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Literal

FaultKind = Literal['timeout', 'unavailable', 'timeout_after_write']
"""timeout: the call fails before doing anything (transient: a retry may work).
unavailable: the dependency refuses the call (permanent: a retry will not help).
timeout_after_write: the change IS made, then the confirmation never arrives (uncertain)."""

_planned: dict[str, list[FaultKind]] = {}
_lock = Lock()


class ToolUnavailableError(Exception):
    """A dependency refused the call. Retrying the same call will not help."""


@contextmanager
def inject(tool_name: str, kind: FaultKind, times: int = 1) -> Iterator[None]:
    """Make the next `times` calls of `tool_name` fail with `kind`. Use `times=1000` for 'always'."""
    with _lock:
        _planned[tool_name] = [kind] * times
    try:
        yield
    finally:
        with _lock:
            _planned.pop(tool_name, None)


def next_fault(tool_name: str) -> FaultKind | None:
    """Called by a tool at the start of each call: the fault planned for this call, if any."""
    with _lock:
        planned = _planned.get(tool_name)
        return planned.pop(0) if planned else None


def raise_if_planned(tool_name: str) -> None:
    """For read-only tools: fail now if a fault is planned for this call."""
    fault = next_fault(tool_name)
    if fault == 'timeout':
        raise TimeoutError(f'{tool_name} did not answer in time')
    if fault == 'unavailable':
        raise ToolUnavailableError(f'{tool_name} refused the call')
