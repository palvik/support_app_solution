"""Run records: what happened during one request, written as one JSON object per line.

A log line says that something happened. A run record keeps the whole story of one request, in
order: what the model was sent, what it answered, which tools ran with which arguments, what they
returned, what validation decided, what the client received, how long each step took and what it
cost. Debugging and evaluation both read these records.

What a record never holds: API keys, personal data the PII middleware redacted, or any
reconstruction of the model's hidden reasoning. It stores what the application observed.

How it works: the service creates a RunRecord for each request and passes it to the agent inside
RequestContext. RecordingMiddleware (installed in agent.py) adds a step for every model call and
every tool attempt. When the turn ends, the service completes the record and hands it to a sink.
With no RunRecord in the context, the middleware does nothing.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

SCHEMA_VERSION = 1


def message_view(message: BaseMessage) -> dict:
    """A message as plain JSON: who said what, and which tool calls it carries."""
    view: dict[str, Any] = {'role': message.type, 'text': message.text}
    if isinstance(message, AIMessage) and message.tool_calls:
        view['tool_calls'] = [{'name': c['name'], 'args': c['args'], 'id': c['id']} for c in message.tool_calls]
    if isinstance(message, ToolMessage):
        view |= {'tool': message.name, 'tool_call_id': message.tool_call_id, 'status': message.status}
    return view


def tokens_of(message: AIMessage) -> dict | None:
    """Token counts the provider reported. None when it reported none: missing is not zero."""
    usage = message.usage_metadata
    if not usage:
        return None
    return {'input': usage.get('input_tokens'), 'output': usage.get('output_tokens'),
            'reasoning': (usage.get('output_token_details') or {}).get('reasoning')}


@dataclass
class RunRecord:
    """One request: a chat message or a decision on a paused action."""

    run_id: str
    thread_id: str
    kind: str  # 'chat' or 'decision'
    app: dict  # versions and configuration that shaped this run
    model_requested: str
    labels: dict = field(default_factory=dict)  # for example the evaluation case and batch
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec='milliseconds'))
    steps: list[dict] = field(default_factory=list)
    _start: float = field(default_factory=time.perf_counter, repr=False)
    _seen: int | None = field(default=None, repr=False)  # messages already shown in earlier steps
    _lock: Lock = field(default_factory=Lock, repr=False)

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000, 1)

    def add_step(self, step: dict) -> None:
        with self._lock:  # tools can run in parallel within one request
            step['n'] = len(self.steps) + 1
            self.steps.append(step)

    def new_input(self, messages: list[BaseMessage]) -> list[dict]:
        """The messages a model call sees for the first time in this run. The first call of a run
        shows the current turn (from the user's message on); later calls show what was added since."""
        if self._seen is None:
            start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
        else:
            start = self._seen
        self._seen = len(messages)
        return [message_view(m) for m in messages[start:]]

    def complete(self, *, input_message: str | None, report=None, error: str | None = None) -> dict:
        """The finished record, as plain JSON."""
        model_steps = [s for s in self.steps if s['kind'] == 'model']
        token_list = [s['tokens'] for s in model_steps]
        tokens = None
        if token_list and all(t is not None for t in token_list):
            tokens = {key: sum((t[key] or 0) for t in token_list) for key in ('input', 'output', 'reasoning')}
        served = next((s['model_served'] for s in model_steps if s.get('model_served')), None)
        record = {
            'schema_version': SCHEMA_VERSION,
            'run_id': self.run_id, 'thread_id': self.thread_id, 'kind': self.kind,
            'labels': self.labels, 'started_at': self.started_at, 'duration_ms': self.elapsed_ms(),
            'app': self.app, 'model': {'requested': self.model_requested, 'served': served},
            'input': {'message': input_message},
            'steps': self.steps,
            'model_calls': len(model_steps),
            'tokens': tokens,  # None if any call's usage is unknown: a partial sum would mislead
            'validation': None, 'stop_reason': None, 'response': None, 'error': error,
        }
        if report is not None:
            record |= {
                'validation': {
                    'answer': report.answer.model_dump() if report.answer else None,
                    'problems': report.problems,
                    'evidence': {'retrieved': sorted(report.evidence.retrieved),
                                 'facts': report.evidence.facts, 'writes': report.evidence.writes,
                                 'failures': report.evidence.failures} if report.evidence else None,
                },
                'stop_reason': report.stop_reason,
                'response': report.response.model_dump(),
            }
        return record


class RecordingMiddleware(AgentMiddleware):
    """Adds a step to the request's RunRecord for every model call and every tool attempt.

    Listed after the retry and error middleware in agent.py, so it sits innermost: it sees each
    retried attempt of a tool, and each model call, as it actually ran."""

    @staticmethod
    def _run(runtime) -> RunRecord | None:
        return getattr(getattr(runtime, 'context', None), 'run', None)

    def wrap_model_call(self, request, handler):
        run = self._run(request.runtime)
        if run is None:
            return handler(request)
        step = {'kind': 'model', 'started_ms': run.elapsed_ms(), 'messages_in': len(request.messages),
                'new_input': run.new_input(request.messages)}
        start = time.perf_counter()
        try:
            response = handler(request)
        except Exception as exc:
            step |= {'duration_ms': _ms(start), 'error': f'{type(exc).__name__}: {exc}'[:300]}
            run.add_step(step)
            raise
        ai = next((m for m in response.result if isinstance(m, AIMessage)), None)
        step |= {
            'duration_ms': _ms(start),
            'output': message_view(ai) if ai else None,
            'model_served': ai.response_metadata.get('model_name') if ai else None,
            'tokens': tokens_of(ai) if ai else None,
            'error': None,
        }
        run.add_step(step)
        return response

    def wrap_tool_call(self, request, handler):
        run = self._run(request.runtime)
        if run is None:
            return handler(request)
        call = request.tool_call
        step = {'kind': 'tool', 'started_ms': run.elapsed_ms(), 'tool': call['name'], 'args': call['args'],
                'tool_call_id': call['id']}
        start = time.perf_counter()
        try:
            result = handler(request)
        except Exception as exc:
            step |= {'duration_ms': _ms(start), 'status': 'exception',
                     'error': f'{type(exc).__name__}: {exc}'[:300]}
            run.add_step(step)
            raise
        if isinstance(result, ToolMessage):
            step |= {'duration_ms': _ms(start), 'status': result.status, 'output': result.text,
                     'artifact': result.artifact, 'error': None}
        else:  # a Command from another middleware: record that it happened
            step |= {'duration_ms': _ms(start), 'status': 'command', 'output': None, 'error': None}
        run.add_step(step)
        return result


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


class JsonlRunSink:
    """Appends each finished run record as one line of JSON to `<folder>/runs-<date>.jsonl`."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._lock = Lock()

    def __call__(self, record: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f'runs-{record["started_at"][:10]}.jsonl'
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, path.open('a', encoding='utf-8') as file:
            file.write(line + '\n')


RunSink = Callable[[dict], None]
