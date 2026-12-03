"""A model test double, not a replacement for the graph or its middleware.

Module 8: every turn ends with a SupportAnswer tool call, so scripts end with `final(...)`.
A script that ends in plain text is a model that ignored the answer format:
the service replaces such a reply with its fallback, and some tests do that on purpose.
"""
from itertools import count

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

_ids = count(1)  # tool-call IDs stay unique across every script in a test session


class ScriptedChatModel(GenericFakeChatModel):
    """Replays fixed replies and counts how often it was called."""

    calls: int = 0

    def bind_tools(self, tools, **kwargs):
        # create_agent calls this to tell the model which tools exist. GenericFakeChatModel inherits
        # BaseChatModel's version, which raises NotImplementedError. The script already contains its
        # tool calls, so there is nothing to bind.
        return self

    def _generate(self, *args, **kwargs):
        self.calls += 1
        try:
            return super()._generate(*args, **kwargs)
        except StopIteration:
            # The run asked for more replies than the script has. Say so plainly, instead of the
            # framework's long "generator raised StopIteration" traceback.
            raise AssertionError(f'The scripted model ran out of replies after {self.calls - 1} calls: '
                                 'nothing stopped the run.') from None


def tool_call(name: str, call_id: str | None = None, **args) -> dict:
    return {'name': name, 'args': args, 'id': call_id or f'{name}-{next(_ids)}', 'type': 'tool_call'}


def calls(*tool_calls: dict) -> AIMessage:
    """A model reply that requests these tool calls."""
    return AIMessage(content='', tool_calls=list(tool_calls))


def final(message='Scripted final response', outcome='answered', cited=()) -> AIMessage:
    """The structured answer that ends a turn."""
    return calls(tool_call('SupportAnswer', message=message, outcome=outcome, cited_sources=list(cited)))


def search(query='refund policy') -> AIMessage:
    return calls(tool_call('search_policy', query=query))


def ticket_call(ticket_id='T-901', note='Confirmed outage', call_id='write-1'):
    return tool_call('update_ticket', call_id=call_id, ticket_id=ticket_id, note=note)


def write_then_answer(*write_calls):
    return ScriptedChatModel(messages=iter([
        calls(*(write_calls or [ticket_call()])),
        final(),
    ]))
