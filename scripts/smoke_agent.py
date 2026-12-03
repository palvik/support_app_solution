"""Run the agent once, outside Jupyter and outside HTTP. Run from this project folder:

    python -m scripts.smoke_agent

It uses MODEL_NAME from the package-root .env. With a real model this needs a key
and costs a little; with MODEL_NAME=offline:demo it runs offline.

It prints the model's raw structured answer, as the agent returns it. Clients never see this
object: they get the service's response (see scripts.chat_cli).
"""

from app.agent import build_support_agent
from app.settings import get_settings


def main() -> None:
    settings = get_settings()
    print('Model:', settings.model_name)
    agent = build_support_agent(settings)
    result = agent.invoke(
        {'messages': [{'role': 'user', 'content': 'C-1002 says their renewal failed. What happens next?'}]},
        config={'configurable': {'thread_id': 'smoke-1'}},
        version='v2',
    )
    answer = result.value.get('structured_response')
    print(answer.model_dump_json(indent=2) if answer else f'No structured answer: {result.value["messages"][-1].text}')


if __name__ == '__main__':
    main()
