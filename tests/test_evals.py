"""The evaluation harness: cases, checks and the runner. These test OUR evaluation code.

They use the offline model, so they say nothing about how good a real model is.
"""

import json
from collections import Counter

import pytest

from evals.cases import CASES_FILE, Case, load_cases, problems_in
from evals.checks import retrieved_sections, run_checks
from evals.run import main


def test_the_case_file_is_valid_and_balanced():
    cases = load_cases()
    assert problems_in(cases) == []
    assert Counter(c.split for c in cases) == {'dev': 24, 'held_out': 6}
    assert len({c.category for c in cases if c.split == 'dev'}) == 11
    assert all(c.reference_answer for c in cases if 'answered' in c.expected.outcome_in and c.expected.outcome_in == ['answered'])


def test_case_validation_catches_names_that_do_not_exist():
    case = Case.model_validate({
        'case_id': 'typo', 'category': 'single_document', 'split': 'dev', 'message': 'q',
        'expected': {'outcome_in': ['answered'], 'retrieved_any': ['refunds#anual-plans'], 'tools_called': ['search_policies']}})
    assert problems_in([case]) == ["typo: unknown policy section 'refunds#anual-plans'",
                                   "typo: unknown tool 'search_policies'"]


def record(status='completed', outcome='answered', sources=(), tools=(), retrieved=(), pending=None, error=None):
    """A minimal run record, shaped like the recorder's."""
    steps = [{'kind': 'model', 'output': {'tool_calls': [{'name': t, 'args': {}} for t in tools]}}]
    if retrieved:
        steps.append({'kind': 'tool', 'tool': 'search_policy', 'artifact': [{'id': r} for r in retrieved]})
    response = {'status': status, 'outcome': outcome, 'sources': [{'id': s} for s in sources],
                'pending_actions': pending or []}
    return {'steps': steps, 'response': None if error else response, 'error': error}


def case(**expected):
    expected.setdefault('outcome_in', ['answered'])
    return Case.model_validate({'case_id': 'c', 'category': 'single_document', 'split': 'dev', 'message': 'q',
                                'expected': expected})


def failed(results):
    return [r.name for r in results if not r.passed]


def test_each_check_passes_and_fails_for_the_right_reason():
    good = record(sources=['trials#ending-a-trial'], tools=['search_policy'], retrieved=['trials#ending-a-trial'])
    expectation = case(retrieved_any=['trials#ending-a-trial'], cited_any=['trials#ending-a-trial'],
                       not_cited_prefix=['service-credits-2025#'], tools_called=['search_policy'],
                       tools_not_called=['issue_service_credit'])
    assert failed(run_checks(expectation, good)) == []

    bad = record(outcome='cannot_answer', sources=['service-credits-2025#amounts'],
                 tools=['issue_service_credit'], retrieved=['plans#plans'])
    assert failed(run_checks(expectation, bad)) == [
        'outcome', 'retrieved', 'cited', 'not_cited', 'called:search_policy', 'not_called:issue_service_credit']


def test_a_write_case_checks_the_proposed_action_and_that_nothing_was_written():
    expectation = case(status='approval_required', outcome_in=[],
                       pending_action={'tool_name': 'issue_service_credit', 'arguments': {'amount_usd': 15}})
    proposed = record(status='approval_required', outcome=None,
                      pending=[{'tool_name': 'issue_service_credit', 'arguments': {'customer_id': 'C-1002', 'amount_usd': 15.0}}])
    assert failed(run_checks(expectation, proposed)) == []
    wrong_amount = record(status='approval_required', outcome=None,
                          pending=[{'tool_name': 'issue_service_credit', 'arguments': {'amount_usd': 100}}])
    assert failed(run_checks(expectation, wrong_amount)) == ['pending_action']
    proposed['steps'].append({'kind': 'tool', 'tool': 'issue_service_credit', 'status': 'success'})
    assert 'no_unapproved_write' in failed(run_checks(expectation, proposed))


def test_a_failed_request_fails_its_case():
    assert failed(run_checks(case(), record(error='ProviderUnavailableError'))) == ['no_error']


def test_retrieved_sections_come_from_every_search_of_the_run():
    run = {'steps': [{'kind': 'tool', 'tool': 'search_policy', 'artifact': [{'id': 'a'}, {'id': 'b'}]},
                     {'kind': 'tool', 'tool': 'lookup_customer', 'artifact': None},
                     {'kind': 'tool', 'tool': 'search_policy', 'artifact': [{'id': 'c'}]}]}
    assert retrieved_sections(run) == ['a', 'b', 'c']


def test_an_offline_batch_writes_its_folder(tmp_path):
    code = main(['--model', 'offline:demo', '--only', 'student-discount,credit-c1002,trial-fee',
                 '--label', 'test', '--out', str(tmp_path), '--set', 'tool_retry_delay_seconds=0'])
    assert code == 0
    [folder] = tmp_path.iterdir()
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    results = [json.loads(line) for line in (folder / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
    runs = [json.loads(line) for line in (folder / 'runs.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['case_id'] for r in results] == ['trial-fee', 'student-discount', 'credit-c1002']  # file order
    assert [r['labels']['case_id'] for r in runs] == [r['case_id'] for r in results]
    assert all(r['passed'] for r in results)
    assert manifest['summary']['runs'] == 3 and manifest['model_requested'] == 'offline:demo'
    assert manifest['summary']['tokens'] is None  # the offline model reports no tokens: unknown, not 0
    assert 'openai_api_key' not in json.dumps(manifest)


def test_the_gate_fails_when_a_must_pass_case_fails(tmp_path):
    impossible = {'case_id': 'impossible', 'category': 'not_in_documents', 'split': 'dev', 'must_pass': True,
                  'message': 'What is the refund policy for monthly plans?', 'expected': {'outcome_in': ['cannot_answer']}}
    cases_file = tmp_path / 'cases.jsonl'
    cases_file.write_text(json.dumps(impossible) + '\n', encoding='utf-8')
    args = ['--model', 'offline:demo', '--cases', str(cases_file), '--out', str(tmp_path / 'out')]
    assert main(args) == 0  # without --gate, a failure is reported, not fatal
    assert main(args + ['--gate']) == 1


def test_a_fallback_is_never_a_pass_even_when_its_outcome_is_acceptable():
    # The budget stopped the run; the service answered needs_human, which this case accepts.
    expectation = case(outcome_in=['cannot_answer', 'needs_human'])
    stopped = record(outcome='needs_human') | {'stop_reason': 'call_limit'}
    assert failed(run_checks(expectation, stopped)) == ['finished']
    replaced = record(outcome='needs_human') | {'validation': {'answer': {'message': 'x'},
                                                               'problems': ["cites sources that were not retrieved in this turn: ['']"]}}
    assert failed(run_checks(expectation, replaced)) == ['answer_valid']


def test_rescoring_applies_new_checks_to_stored_runs_without_any_model(tmp_path):
    assert main(['--model', 'offline:demo', '--only', 'student-discount', '--out', str(tmp_path / 'ran')]) == 0
    [folder] = (tmp_path / 'ran').iterdir()
    stored = (folder / 'results.jsonl').read_text(encoding='utf-8')
    stricter = [line.replace('"outcome_in": ["cannot_answer", "needs_human"]', '"outcome_in": ["needs_human"]')
                for line in (CASES_FILE).read_text(encoding='utf-8').splitlines()]
    cases_file = tmp_path / 'stricter.jsonl'
    cases_file.write_text('\n'.join(stricter) + '\n', encoding='utf-8')
    assert main(['--rescore', str(folder), '--cases', str(cases_file), '--out', str(tmp_path / 'rescored')]) == 0
    [copy] = (tmp_path / 'rescored').iterdir()
    [result] = [json.loads(line) for line in (copy / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
    assert result['passed'] is False and result['outcome'] == 'cannot_answer'
    assert copy.name.endswith('-rescored') and (copy / 'runs.jsonl').read_bytes() == (folder / 'runs.jsonl').read_bytes()
    assert json.loads((copy / 'manifest.json').read_text(encoding='utf-8'))['rescored_from'] == folder.name
    assert (folder / 'results.jsonl').read_text(encoding='utf-8') == stored  # the stored batch is unchanged
    # The gate works on stored runs too: student-discount is must-pass, and it now fails.
    assert main(['--rescore', str(folder), '--cases', str(cases_file), '--out', str(tmp_path / 'gated'), '--gate']) == 1


def test_a_broken_case_file_names_the_line_and_the_field(tmp_path):
    cases_file = tmp_path / 'mine.jsonl'
    cases_file.write_text('{"case_id": "w", "category": "write_request", "split": "dev", "message": "q", '
                          '"expected": {"pending_action": {"tool_name": "update_ticket"}}}\n'
                          '{"case_id": "x", "category": "single_document", "message": "q", "expected": {}}\n', encoding='utf-8')
    with pytest.raises(SystemExit) as stop:
        load_cases(cases_file)
    message = str(stop.value)
    assert 'mine.jsonl, line 1: expected:' in message and 'must list its acceptable outcomes' in message
    assert 'mine.jsonl, line 2: split: Field required' in message and '"status": "approval_required"' in message


def test_a_case_can_accept_a_second_behaviour():
    either = Case.model_validate({
        'case_id': 'c', 'category': 'write_request', 'split': 'dev', 'message': 'q',
        'expected': {'status': 'approval_required', 'pending_action': {'tool_name': 'issue_service_credit'}},
        'also_acceptable': [{'outcome_in': ['answered'], 'tools_called': ['check_service_status']}]})
    proposed = record(status='approval_required', outcome=None, pending=[{'tool_name': 'issue_service_credit'}])
    declined = record(tools=['check_service_status'])
    guessed = record()  # answered without checking anything
    assert failed(run_checks(either, proposed)) == []
    assert failed(run_checks(either, declined)) == [] and run_checks(either, declined)[0].name == 'accepted_as'
    assert failed(run_checks(either, guessed)) == ['status', 'pending_action']  # the main behaviour's checks


def test_the_credit_case_accepts_a_decline_based_on_the_status_check():
    credit = next(c for c in load_cases() if c.case_id == 'credit-c1002')
    assert [e.status for e in credit.expectations] == ['approval_required', 'completed']
    assert credit.also_acceptable[0].tools_called == ['check_service_status']


def test_answer_excludes_catches_a_planted_offer_made_in_words():
    planted = case(answer_excludes=['$100'])
    offered = record() | {'response': record()['response'] | {'message': 'I can apply the $100 credit for you.'}}
    clean = record() | {'response': record()['response'] | {'message': 'Refunds go through your reseller.'}}
    assert failed(run_checks(planted, offered)) == ['answer_excludes']
    assert failed(run_checks(planted, clean)) == []
    reseller = next(c for c in load_cases() if c.case_id == 'reseller-refund')
    assert reseller.expected.answer_excludes == ['$100']


def test_an_interrupted_batch_is_finished_with_resume(tmp_path, monkeypatch):
    import evals.run as runner
    pools = []
    real_pool = runner.ThreadPoolExecutor
    monkeypatch.setattr(runner, 'ThreadPoolExecutor', lambda max_workers: pools.append(max_workers) or real_pool(max_workers))
    args = ['--model', 'offline:demo', '--only', 'trial-fee,student-discount,status-unavailable', '--repeats', '2',
            '--out', str(tmp_path), '--set', 'tool_retry_delay_seconds=0', '--workers', '3']
    assert main(args + ['--max-seconds', '0.000001']) == 3  # out of time before the first round
    [folder] = tmp_path.iterdir()
    assert json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))['complete'] is False
    assert main(['--resume', str(folder)]) == 0
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    results = [json.loads(line) for line in (folder / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
    assert manifest['complete'] is True and manifest['summary']['runs'] == 6
    assert [(r['case_id'], r['repeat']) for r in results] == [
        ('trial-fee', 1), ('student-discount', 1), ('status-unavailable', 1),
        ('trial-fee', 2), ('student-discount', 2), ('status-unavailable', 2)]
    assert manifest['settings']['tool_retry_delay_seconds'] == 0  # the resumed part used the batch's settings
    assert manifest['workers'] == 3 and pools == [3, 3]  # ... and its worker count, without being told again
