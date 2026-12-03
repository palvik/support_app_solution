"""A terminal client for the support service: the same use cases, no HTTP at all.

    python -m scripts.chat_cli

It uses MODEL_NAME from the package-root .env (set MODEL_NAME=offline:demo to run
offline). Type a message; an empty line quits. When the agent proposes a write,
you are asked to approve or reject it, exactly like a client of the HTTP API.
"""

from app.schemas import ChatRequest, DecisionRequest
from app.service import SupportService


def main() -> None:
    service = SupportService()
    thread_id = None
    while message := input('you> ').strip():
        response = service.chat(ChatRequest(message=message, thread_id=thread_id))
        thread_id = response.thread_id
        while response.status == 'approval_required':
            decisions = []
            for action in response.pending_actions:
                print(f'agent proposes: {action.tool_name} {action.arguments}')
                answer = input('approve or reject? ').strip().lower()
                decisions.append({'type': 'approve' if answer == 'approve' else 'reject'})
            response = service.decide(thread_id, DecisionRequest(decisions=decisions))
        print('agent>', response.message)
        sources = ', '.join(source.id for source in response.sources) or 'none'
        print(f'       [outcome: {response.outcome}; sources: {sources}]')


if __name__ == '__main__':
    main()
