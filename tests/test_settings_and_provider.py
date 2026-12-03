"""Configuration, secrets and provider failures."""

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
from pydantic import SecretStr, ValidationError

from app.agent import create_model, provider_error
from app.errors import ConfigurationError, ProviderUnavailableError
from app.service import SupportService
from app.settings import Settings, find_env_file


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """These tests describe configuration, so the developer's own shell must not leak in."""
    for name in ('MODEL_NAME', 'OPENAI_API_KEY', 'MODEL_TIMEOUT_SECONDS', 'REASONING_EFFORT', 'APP_NAME'):
        monkeypatch.delenv(name, raising=False)


def write_env(tmp_path, text):
    path = tmp_path / '.env'
    path.write_text(text, encoding='utf-8')
    return path


def test_key_is_a_secret_and_is_passed_explicitly(tmp_path, monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    settings = Settings(_env_file=write_env(tmp_path, 'OPENAI_API_KEY=classroom-placeholder\n'))
    assert isinstance(settings.openai_api_key, SecretStr)
    assert 'classroom-placeholder' not in repr(settings) and 'classroom-placeholder' not in str(settings)
    seen = {}
    monkeypatch.setattr('app.agent.init_chat_model', lambda name, **kwargs: seen.update(kwargs) or object())
    create_model(settings)
    assert seen['api_key'] == 'classroom-placeholder'
    assert seen['timeout'] == 60.0 and seen['max_retries'] == 2


def test_timeout_must_be_a_positive_finite_number():
    for value in ('thirty', '-5', '0', 'inf'):  # a wrong type, then numbers that are not valid timeouts
        with pytest.raises(ValidationError):
            Settings(_env_file=None, model_timeout_seconds=value)
    assert Settings(_env_file=None, model_timeout_seconds='2.5').model_timeout_seconds == 2.5


def test_environment_variable_overrides_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_NAME', 'offline:demo')
    settings = Settings(_env_file=write_env(tmp_path, 'MODEL_NAME=openai:gpt-5-mini\n'))
    assert settings.model_name == 'offline:demo'


def test_missing_key_is_a_configuration_error(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    with pytest.raises(ConfigurationError, match='OPENAI_API_KEY'):
        create_model(Settings(_env_file=None, openai_api_key=None))


def test_unsupported_provider_is_a_configuration_error():
    with pytest.raises(ConfigurationError):
        create_model(Settings(_env_file=None, model_name='anthropic:some-model'))


def test_real_client_is_built_without_a_network_call(tmp_path, monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        monkeypatch.delenv(name, raising=False)
    model = create_model(Settings(_env_file=write_env(tmp_path, 'OPENAI_API_KEY=classroom-placeholder\n')))
    assert type(model).__name__ == 'ChatOpenAI'
    assert model.request_timeout == 60.0


# def test_env_file_location_does_not_depend_on_the_terminal(tmp_path, monkeypatch):
#     before = find_env_file()
#     monkeypatch.chdir(tmp_path)
#     assert find_env_file() == before
#     assert (before.parent / '.module8-root').exists()


def status_error(code):
    request = httpx.Request('POST', 'https://provider.invalid')
    return APIStatusError('private provider text', response=httpx.Response(code, request=request), body={})


def quota_error():
    request = httpx.Request('POST', 'https://provider.invalid')
    body = {'message': 'You exceeded your current quota', 'type': 'insufficient_quota', 'code': 'insufficient_quota'}
    return RateLimitError('no credit', response=httpx.Response(429, request=request), body=body)


@pytest.mark.parametrize('exc, expected', [
    (APIConnectionError(request=httpx.Request('POST', 'https://provider.invalid')), ProviderUnavailableError),
    (APITimeoutError(request=httpx.Request('POST', 'https://provider.invalid')), ProviderUnavailableError),
    (status_error(429), ProviderUnavailableError),
    (quota_error(), ConfigurationError),
    (status_error(503), ProviderUnavailableError),
    (status_error(401), ConfigurationError),
    (status_error(404), ConfigurationError),
    (status_error(400), type(None)),
    (ValueError('a bug'), type(None)),
])
def test_provider_errors_are_classified(exc, expected):
    assert isinstance(provider_error(exc), expected)


def test_service_translates_provider_failures_and_reraises_bugs():
    class BrokenAgent:
        def __init__(self, exc):
            self.exc = exc

        def invoke(self, *args, **kwargs):
            raise self.exc

    with pytest.raises(ProviderUnavailableError):
        SupportService(BrokenAgent(status_error(503)))._invoke({}, 'any')
    with pytest.raises(ValueError):
        SupportService(BrokenAgent(ValueError('a bug')))._invoke({}, 'any')


@pytest.mark.parametrize('field, value', [('max_model_calls', 0), ('request_deadline_seconds', -1),
                                          ('request_deadline_seconds', float('inf')), ('tool_retry_delay_seconds', -0.1)])
def test_request_bounds_must_be_sensible(field, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})
