"""Session 2's evaluation tools: retrieval measurement, batch comparison and the LLM judge.

These test OUR measuring code with small hand-made batches and a fake judge: no model is called.
"""

import json

from app.retrieval import get_index, light_stem
from evals.batches import Batch, find_batch, load_batch
from evals.cases import load_cases
from evals.compare import cases_in, how_it_ran, recheck, summary_row
from evals.judge import (CRITERIA, JudgeVerdict, agreement_rows, consistency_rows, evidence_of, gradable,
                         grade_one, judge_messages)
from evals.retrieval import batch_rows, first_relevant_rank, message_rows

CASES = {c.case_id: c for c in load_cases()}


def test_light_stemming_strips_plurals_only():
    assert [light_stem(w) for w in ('credits', 'outages', 'policies', 'amount')] == ['credit', 'outage', 'policy', 'amount']
    assert [light_stem(w) for w in ('status', 'access', 'analysis', 'has')] == ['status', 'access', 'analysis', 'has']


def test_stemming_lets_a_singular_query_find_a_plural_heading():
    query, amounts = 'how much credit for an outage', 'service-credits#amounts'
    assert amounts not in [h.chunk.id for h in get_index().search(query, k=3)]
    assert amounts in [h.chunk.id for h in get_index(stemming=True).search(query, k=3)]
    assert get_index(stemming=True) is not get_index()  # each setting has its own index


def test_hit_at_k_for_each_case_message():
    rows = {r['case']: r for r in message_rows([CASES['trial-fee'], CASES['credit-amount']], get_index())}
    assert rows['trial-fee']['first relevant rank'] == 1 and rows['trial-fee']['hit@1'] == 'yes'
    assert rows['credit-amount']['first relevant rank'] is None and rows['credit-amount']['hit@5'] == ''
    assert first_relevant_rank(get_index(), 'credit amounts for outages', {'service-credits#amounts'}) == 1


def run(run_id, case_id, *, queries=(), found=(), repeat=1, outcome='answered', message='ok', stop=None, cited=()):
    """A minimal run record: one search per query, returning the ids in `found` for each."""
    steps = [{'kind': 'tool', 'tool': 'search_policy', 'args': {'query': q}, 'status': 'success',
              'output': f'results for {q}', 'artifact': [{'id': i} for i in found]} for q in queries]
    return {'run_id': run_id, 'labels': {'case_id': case_id, 'repeat': repeat}, 'steps': steps,
            'response': {'status': 'completed', 'outcome': outcome, 'message': message, 'sources': [{'id': i} for i in cited]},
            'stop_reason': stop, 'validation': None, 'model_calls': 1, 'tokens': None,
            'model': {'served': None}, 'error': None}


def batch(runs, results=(), label='test'):
    return Batch(folder=None, manifest={'batch': label, 'label': label}, results=list(results),
                 _runs={r['run_id']: r for r in runs})


def test_retrieval_in_a_batch_counts_runs_and_searches_and_can_replay_them():
    amounts = 'service-credits#amounts'
    b = batch([run('1', 'credit-amount', queries=['how much credit for an outage', 'credit outage']),
               run('2', 'credit-amount', queries=['credit amounts for outages'], found=[amounts])])
    [row] = batch_rows(b, [CASES['credit-amount']], replay=(get_index(stemming=True), 3))
    assert row['runs that found it'] == '1/2' and row['searches that found it'] == '1/3'
    assert row['replayed: runs'] == '2/2'  # with stemming, run 1's first query finds the section too


def test_compare_rechecks_every_batch_with_the_current_cases():
    b = batch([run('1', 'trial-fee', queries=['trial fee'], found=['trials#ending-a-trial'], cited=['trials#ending-a-trial']),
               run('2', 'warranty-marketplace', outcome='cannot_answer'),
               run('3', 'warranty-marketplace', outcome='needs_human', stop='call_limit')],
              results=[{'run_id': i, 'duration_s': d, 'passed': True} for i, d in (('1', 2.0), ('2', 4.0), ('3', 9.0))])
    results = recheck(b, CASES)
    assert [r['passed'] for r in results] == [True, True, False]  # run 3 was stopped: never a pass
    row = summary_row(b, results)
    assert row['passed'] == '2/3' and row['must-pass runs'] == '1/2' and row['stopped by a limit'] == 1
    assert row['median s'] == 4.0 and row['cost $'] is None  # no token counts: no cost, not zero
    # A batch recorded before a setting existed ran with its default: that is not a difference.
    old = Batch(b.folder, {'label': 'old', 'settings': {'search_k': 3}}, [], {})
    new = Batch(b.folder, {'label': 'new', 'settings': {'search_k': 3, 'search_stemming': False}}, [], {})
    stemmed = Batch(b.folder, {'label': 'stemmed', 'settings': {'search_k': 3, 'search_stemming': True}}, [], {})
    assert [r['differs from the baseline in'] for r in how_it_ran([old, new, stemmed])] == ['-', 'nothing', 'search_stemming=True']
    newer_app = Batch(b.folder, {'label': 'newer', 'app_version': '1.1', 'settings': {'search_k': 3}}, [], {})
    assert how_it_ran([old, newer_app])[1]['differs from the baseline in'] == 'app=1.1'  # other code: say so
    held_out = cases_in('held_out')
    assert len(held_out) == 6 and {c.split for c in held_out.values()} == {'held_out'}  # --split held_out
    assert len(cases_in('dev')) + len(held_out) == len(cases_in())


def test_a_batch_is_found_by_its_label(tmp_path):
    for name, label in (('20261101-000000-base', 'base'), ('20261102-000000-base-rescored', 'base-rescored')):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'manifest.json').write_text(json.dumps({'batch': name, 'label': label}))
    assert find_batch('base', [tmp_path]).name == '20261101-000000-base'  # exact label first
    assert find_batch('rescored', [tmp_path]).name == '20261102-000000-base-rescored'
    assert load_batch(tmp_path / '20261101-000000-base').label == 'base'
    (tmp_path / '20261104-000000-base-renamed').mkdir()  # a renamed folder keeps its old label inside
    (tmp_path / '20261104-000000-base-renamed' / 'manifest.json').write_text(json.dumps({'label': 'base'}))
    assert find_batch('base', [tmp_path]).name == '20261101-000000-base'  # the folder named after the label wins
    (tmp_path / '20261103-000000-judge-base').mkdir()
    (tmp_path / '20261103-000000-judge-base' / 'manifest.json').write_text(json.dumps({'kind': 'judge', 'label': 'judge-base'}))
    assert find_batch('rescored', [tmp_path]).name.endswith('rescored')  # a judge batch never answers a run lookup
    assert find_batch('base', [tmp_path], kind='judge').name == '20261103-000000-judge-base'


def test_the_judge_grades_answered_runs_against_the_reference_and_the_evidence():
    b = batch([run('1', 'trial-fee', queries=['trial fee'], message='No fee during the trial.'),
               run('2', 'trial-fee', outcome='clarify'),
               run('3', 'warranty-marketplace', outcome='answered')])  # no reference answer: not gradable
    assert [r['run_id'] for r in gradable(b, CASES)] == ['1']
    system, human = judge_messages(CASES['trial-fee'], b.runs['1'])
    assert 'correct: pass if' in system.content and CASES['trial-fee'].reference_answer in human.content
    assert 'next step that the reference answer states must appear' in system.content  # judge-v2 by default
    assert 'Leaving out a condition' in judge_messages(CASES['trial-fee'], b.runs['1'], 'judge-v1')[0].content
    assert "search_policy(query='trial fee')" in evidence_of(b.runs['1'])

    fake = lambda messages: (JudgeVerdict.model_validate({c: {'reason': 'r', 'verdict': 'pass'} for c in CRITERIA}),
                             {'input': 1000, 'output': 100, 'reasoning': 0}, 'gpt-5-mini-2025-08-07')
    row = grade_one(fake, CASES['trial-fee'], b.runs['1'], 1, 'j')
    assert row['verdicts']['correct']['verdict'] == 'pass' and row['cost_usd'] > 0 and row['error'] is None
    broken = grade_one(lambda m: 1 / 0, CASES['trial-fee'], b.runs['1'], 1, 'j')
    assert broken['verdicts'] is None and broken['error'].startswith('ZeroDivisionError')


def test_agreement_and_consistency_of_the_judge():
    def verdict(run_id, judge_repeat, correct, grounded='pass'):
        return {'run_id': run_id, 'judge_repeat': judge_repeat,
                'verdicts': {'correct': {'verdict': correct}, 'grounded': {'verdict': grounded}}}
    verdicts = [verdict('a', 1, 'pass'), verdict('b', 1, 'pass'), verdict('c', 1, 'fail'),
                verdict('a', 2, 'pass'), verdict('b', 2, 'fail'), verdict('c', 2, 'fail')]
    labels = [{'run_id': r, 'criterion': 'correct', 'verdict': v} for r, v in (('a', 'pass'), ('b', 'fail'), ('c', 'pass'))]
    [correct, grounded] = agreement_rows(verdicts, labels)
    assert correct == {'criterion': 'correct', 'answers': 3, 'agree': '1/3',
                       'judge pass, people fail': 1, 'judge fail, people pass': 1}
    assert grounded['answers'] == 0  # nobody labelled grounded
    assert consistency_rows(verdicts)[0]['same verdict every time'] == '2/3'
