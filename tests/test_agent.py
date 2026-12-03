"""Checkpoint 01: the agent is a component that runs outside Jupyter."""

from app.agent import build_support_agent, create_model
from app.offline_model import OfflineDemoModel
from app.settings import Settings
from app.tools import READ_ONLY_TOOLS, WRITE_TOOLS
from tests.scripted_model import ScriptedChatModel, final


def test_agent_runs_with_a_scripted_model():
    agent = build_support_agent(model=ScriptedChatModel(messages=iter([final('hello', outcome='clarify')])))
    result = agent.invoke({'messages': [{'role': 'user', 'content': 'hi'}]},
                          config={'configurable': {'thread_id': 'test-only'}}, version='v2')
    assert result.value['structured_response'].message == 'hello'
    assert result.interrupts == ()


def test_configuration_selects_the_offline_model_without_a_key():
    model = create_model(Settings(_env_file=None, model_name='offline:demo', openai_api_key=None))
    assert isinstance(model, OfflineDemoModel)


def test_tool_classification_is_complete():
    names = [tool.name for tool in READ_ONLY_TOOLS + WRITE_TOOLS]
    assert len(names) == len(set(names)) == 5
