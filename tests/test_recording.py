"""Run records: one complete record per request, also when the request fails."""

import json

import pytest

import app.tools as tools_module
from app import faults
from app.agent import build_support_agent
from app.recording import JsonlRunSink
from app.schemas import ChatRequest, DecisionRequest
from app.service import SupportService
from app.settings import Settings
from tests.scripted_model import ScriptedChatModel, calls, final, search, ticket_call, tool_call


def recording_service(*replies):
    records = []
    settings = Settings(_env_file=None, model_name='offline:demo', tool_retry_delay_seconds=0)
    service = SupportService(build_support_agent(settings, model=ScriptedChatModel(messages=iter(replies))),
                             settings=settings, run_sink=records.append)
    return service, records


def test_one_request_writes_one_record_with_every_step_in_order():
    service, records = recording_service(search('annual plan refund'),
                                         final('Annual refunds need a review.', cited=['refunds#annual-plans']))
    response = service.chat(ChatRequest(message='What about annual refunds?'))
    [record] = records
    assert record['run_id'] == response.run_id
    assert record['kind'] == 'chat' and record['input'] == {'message': 'What about annual refunds?'}
    assert [s['kind'] for s in record['steps']] == ['model', 'tool', 'model']
    first_model, tool, last_model = record['steps']
    assert first_model['new_input'] == [{'role': 'human', 'text': 'What about annual refunds?'}]
    assert tool['tool'] == 'search_policy' and tool['args'] == {'query': 'annual plan refund'}
    assert tool['artifact'][0]['id'] == 'refunds#annual-plans'  # what was retrieved, with rank and score
    assert last_model['new_input'][-1]['role'] == 'tool'  # the model saw the search result next
    assert record['validation']['problems'] == []
    assert record['validation']['evidence']['retrieved'] == [a['id'] for a in sorted(tool['artifact'], key=lambda a: a['id'])]
    assert record['response']['outcome'] == 'answered'
    assert record['app']['prompt_version'] == 'support-v2'


def test_unknown_token_counts_stay_unknown():
    service, records = recording_service(final('Which plan?', outcome='clarify'))
    service.chat(ChatRequest(message='Refund?'))
    assert records[0]['steps'][0]['tokens'] is None
    assert records[0]['tokens'] is None  # never 0: nobody measured them


def test_reported_token_counts_are_summed():
    reply = final('Which plan?', outcome='clarify')
    reply.usage_metadata = {'input_tokens': 800, 'output_tokens': 40, 'total_tokens': 840,
                            'output_token_details': {'reasoning': 16}}
    service, records = recording_service(reply)
    service.chat(ChatRequest(message='Refund?'))
    assert records[0]['tokens'] == {'input': 800, 'output': 40, 'reasoning': 16}


def test_each_retried_tool_attempt_is_its_own_step():
    service, records = recording_service(calls(tool_call('check_service_status', service='billing')),
                                         final('Billing is operational.'))
    with faults.inject('check_service_status', 'timeout', times=1):
        service.chat(ChatRequest(message='Is billing working?'))
    tool_steps = [s for s in records[0]['steps'] if s['kind'] == 'tool']
    assert [s['status'] for s in tool_steps] == ['exception', 'success']
    assert tool_steps[0]['error'].startswith('TimeoutError')


def test_personal_data_is_recorded_as_redacted():
    service, records = recording_service(final('Which account?', outcome='clarify'))
    service.chat(ChatRequest(message='My email is maya@example.com, help'))
    text = json.dumps(records[0])
    assert 'maya@example.com' not in text
    assert '[REDACTED_EMAIL]' in records[0]['input']['message']


def test_a_failed_request_is_recorded_too(monkeypatch):
    def broken(tool_name):
        raise ValueError('a bug in our code')

    monkeypatch.setattr(tools_module, 'raise_if_planned', broken)
    service, records = recording_service(calls(tool_call('check_service_status', service='billing')), final())
    with pytest.raises(ValueError):
        service.chat(ChatRequest(message='Is billing working?'))
    [record] = records
    assert record['error'] == 'ValueError: a bug in our code'
    assert record['response'] is None
    assert record['steps'][-1]['status'] == 'exception'


def test_a_decision_is_a_separate_run_on_the_same_thread():
    service, records = recording_service(calls(ticket_call()), final('Updated.'))
    pending = service.chat(ChatRequest(message='Update ticket T-901'))
    done = service.decide(pending.thread_id, DecisionRequest(decisions=[{'type': 'approve'}]))
    first, second = records
    assert (first['kind'], second['kind']) == ('chat', 'decision')
    assert first['thread_id'] == second['thread_id'] and first['run_id'] != second['run_id']
    assert first['response']['status'] == 'approval_required'
    assert json.loads(second['input']['message']) == [{'type': 'approve'}]
    assert [s['tool'] for s in second['steps'] if s['kind'] == 'tool'] == ['update_ticket']
    assert done.run_id == second['run_id']


def test_without_a_sink_nothing_is_recorded_and_no_run_id_is_issued():
    settings = Settings(_env_file=None, model_name='offline:demo')
    service = SupportService(build_support_agent(settings), settings=settings, run_sink=None)
    assert service.chat(ChatRequest(message='hello')).run_id is None


def test_the_jsonl_sink_appends_one_line_per_run(tmp_path):
    sink = JsonlRunSink(tmp_path)
    sink({'run_id': 'a', 'started_at': '2026-10-30T10:00:00.000+00:00'})
    sink({'run_id': 'b', 'started_at': '2026-10-30T10:00:01.000+00:00'})
    lines = (tmp_path / 'runs-2026-10-30.jsonl').read_text(encoding='utf-8').splitlines()
    assert [json.loads(line)['run_id'] for line in lines] == ['a', 'b']


def test_the_server_records_runs_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv('RECORD_RUNS', 'true')
    settings = Settings(_env_file=None, model_name='offline:demo', runs_dir=tmp_path)
    service = SupportService(build_support_agent(settings), settings=settings)
    response = service.chat(ChatRequest(message='What is the refund policy for monthly plans?'))
    [line] = next(tmp_path.glob('runs-*.jsonl')).read_text(encoding='utf-8').splitlines()
    assert json.loads(line)['run_id'] == response.run_id


def test_show_run_tells_the_story_of_a_record():
    from scripts.show_run import show
    service, records = recording_service(search('annual plan refund'),
                                         final('Annual refunds need a review.', cited=['refunds#annual-plans']))
    service.chat(ChatRequest(message='What about annual refunds?'))
    text = show(records[0])
    for expected in ('INPUT', 'MODEL', 'TOOL   search_policy', 'retrieved: refunds#annual-plans',
                     'VALIDATION  problems: none', 'RESPONSE  completed · answered'):
        assert expected in text


def test_show_run_finds_a_run_among_evaluation_files(tmp_path):
    from scripts.show_run import find_records
    (tmp_path / 'runs.jsonl').write_text('{"schema_version": 1, "run_id": "abc", "steps": []}\n', encoding='utf-8')
    (tmp_path / 'results.jsonl').write_text('{"schema_version": 1, "run_id": "abc", "checks": []}\n', encoding='utf-8')
    assert [r['run_id'] for r in find_records([tmp_path])] == ['abc']


def test_revalidate_reports_answers_a_rule_change_accepts_and_rejects(tmp_path, capsys):
    from scripts.revalidate import main

    def record(run_id, cited, problems):
        return {'run_id': run_id, 'validation': {
            'answer': {'message': 'Pro costs $390 a year.', 'outcome': 'answered', 'cited_sources': cited},
            'problems': problems, 'evidence': {'retrieved': ['plans#plans'], 'facts': [], 'writes': [], 'failures': []}}}
    runs = [record('aaaa1111', ['[plans#plans]'], ["cites sources that were not retrieved in this turn: ['[plans#plans]']"]),
            record('bbbb2222', ['plans#plans', 'refunds#annual-plans'], []),  # accepted then by a looser rule
            {'run_id': 'cccc3333', 'validation': {'answer': None, 'problems': ['no structured answer (call_limit)']}}]
    (tmp_path / 'runs.jsonl').write_text('\n'.join(json.dumps(r) for r in runs), encoding='utf-8')
    assert main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert '2 stored answers checked' in out  # the stopped run had no answer to check
    assert 'Rejected then, accepted now: 1' in out and 'aaaa1111' in out
    assert 'Accepted then, rejected now: 1' in out and 'bbbb2222' in out
