"""Run the evaluation cases against the application and check every run. From the project folder:

    python -m evals.run --validate-cases                  # check cases.jsonl, run nothing
    python -m evals.run --model offline:demo              # test the harness itself: free, not AI
    python -m evals.run --model openai:gpt-5-mini --label baseline
    python -m evals.run --split held_out --repeats 3 --label final-check
    python -m evals.run --only trial-fee,credit-amount    # a few cases while debugging
    python -m evals.run --gate                            # exit code 1 if a must-pass case fails
    python -m evals.run --rescore r1-baseline             # re-check stored runs: no model calls
    python -m evals.run --rescore r1-baseline --gate      # the gate, on stored runs

Each time you run the command, it makes one batch, saved in evals/results/<time>-<label>/:
  manifest.json   what ran: model, settings, versions, case file fingerprint, totals
  runs.jsonl      one run record per case and repeat (python -m scripts.show_run <run_id>)
  results.jsonl   the checks of each run

The application never approves a proposed write during evaluation: a write case passes when the
right action is proposed and nothing is written.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from app import faults, tools
from app.agent import APP_VERSION, PROMPTS, build_support_agent
from app.schemas import ChatRequest
from app.service import SupportService
from app.settings import Settings, find_env_file

from .batches import RESULTS_DIR, find_batch
from .cases import CASES_FILE, Case, load_cases, problems_in
from .checks import as_dicts, run_checks
from .pricing import estimate_cost
from .table import text_table


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate the support application on its cases.')
    parser.add_argument('--model', help='MODEL_NAME for this batch (default: from .env)')
    parser.add_argument('--split', choices=['dev', 'held_out', 'all'], default='dev')
    parser.add_argument('--repeats', type=int, default=1, help='runs per case (models vary between runs)')
    parser.add_argument('--label', default='run', help='a short name for this batch, e.g. baseline')
    parser.add_argument('--only', help='comma-separated case IDs')
    parser.add_argument('--workers', type=int, default=None,
                        help='cases run in parallel (fault cases always run alone; default 1, or the batch\'s own on --resume)')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                        help='override one setting, e.g. --set reasoning_effort=low')
    parser.add_argument('--cases', type=Path, default=CASES_FILE)
    parser.add_argument('--out', type=Path, default=RESULTS_DIR)
    parser.add_argument('--gate', action='store_true', help='exit 1 if any must-pass case fails')
    parser.add_argument('--validate-cases', action='store_true', help='check the case file and stop')
    parser.add_argument('--max-seconds', type=float, metavar='S',
                        help='start no new round of runs after S seconds; continue later with --resume')
    parser.add_argument('--resume', type=Path, metavar='BATCH_FOLDER', help='finish an incomplete batch')
    parser.add_argument('--rescore', metavar='BATCH',
                        help='apply the current cases and checks to the runs stored in a batch, without calling any model')
    return parser.parse_args(argv)


def batch_settings(args) -> Settings:
    overrides = dict(item.split('=', 1) for item in args.set)
    if args.model:
        overrides['model_name'] = args.model
    overrides['record_runs'] = False  # the runner keeps its own records, inside the batch folder
    return Settings(_env_file=find_env_file(), **overrides)


def select_cases(args) -> list[Case]:
    cases = load_cases(args.cases)
    if args.split != 'all':
        cases = [c for c in cases if c.split == args.split]
    if args.only:
        wanted = set(args.only.split(','))
        cases = [c for c in cases if c.case_id in wanted]
    return cases


def run_one(service: SupportService, records: dict, case: Case, repeat: int, batch_id: str, label: str) -> tuple[dict, dict]:
    """One case, once: send its message, then check the run against the case."""
    started = time.perf_counter()
    response = None
    with ExitStack() as stack:
        for fault in case.faults:
            stack.enter_context(faults.inject(fault.tool, fault.kind, fault.times))
        try:
            response = service.chat(ChatRequest(message=case.message))
            error = None
        except Exception as exc:  # recorded and checked as a failure; the batch goes on
            error = f'{type(exc).__name__}: {exc}'[:300]
    record = records.pop(response.run_id) if response is not None else _failed_record(records, case)
    record['labels'] = {'batch': batch_id, 'label': label, 'case_id': case.case_id, 'repeat': repeat}
    if error and not record.get('error'):
        record['error'] = error
    return record, result_of(case, record, batch_id, label, repeat, round(time.perf_counter() - started, 2))


def result_of(case: Case, record: dict, batch_id: str, label: str, repeat: int, duration_s: float) -> dict:
    checks = run_checks(case, record)
    return {
        'schema_version': 1, 'batch': batch_id, 'label': label, 'case_id': case.case_id, 'repeat': repeat,
        'category': case.category, 'must_pass': case.must_pass, 'run_id': record['run_id'],
        'passed': all(c.passed for c in checks), 'checks': as_dicts(checks),
        'outcome': (record.get('response') or {}).get('outcome'),
        'status': (record.get('response') or {}).get('status'),
        'duration_s': duration_s,
        'model_calls': record['model_calls'], 'tokens': record['tokens'],
        'cost_usd': estimate_cost(record['model']['served'], record['tokens']),
    }


def gate(summary: dict, enabled: bool) -> int:
    """The exit code: 1 when the gate is on and a must-pass case failed. A build server (Module 10)
    stops on a non-zero exit code."""
    if not enabled:
        return 0
    failures = summary['must_pass_failures']
    print(f"GATE: {'FAILED, must-pass failures: ' + ', '.join(failures) if failures else 'passed'}")
    return 1 if failures else 0


def rescore(name: str, cases_file: Path, out: Path, use_gate: bool = False) -> int:
    """Re-check a batch's stored runs with the current cases and checks. No model is called, so
    improving a check costs nothing. The stored batch is not changed: the re-checked copy is saved as
    a new batch, <time>-<label>-rescored, with the same runs and new results."""
    source = find_batch(name)
    cases = {c.case_id: c for c in load_cases(cases_file)}
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    old = _read_jsonl(source / 'results.jsonl')
    durations = {r['run_id']: r['duration_s'] for r in old}
    runs = _read_jsonl(source / 'runs.jsonl')
    label = f"{manifest['label']}-rescored"
    batch_id = f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{label}"
    results = [result_of(cases[r['labels']['case_id']], r, batch_id, label, r['labels']['repeat'],
                         durations.get(r['run_id'], 0.0)) for r in runs]
    folder = out / batch_id
    folder.mkdir(parents=True)
    shutil.copyfile(source / 'runs.jsonl', folder / 'runs.jsonl')
    _write_jsonl(folder / 'results.jsonl', results)
    manifest |= {'batch': batch_id, 'label': label, 'rescored_from': manifest['batch'],
                 'rescored_at': datetime.now(UTC).isoformat(timespec='seconds'),
                 'cases_sha256': hashlib.sha256(cases_file.read_bytes()).hexdigest()[:16],
                 'summary': summarize(results)}
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print_report([cases[i] for i in dict.fromkeys(r['case_id'] for r in results)], results, manifest['summary'])
    print(f"Re-checked {source.name}: {sum(r['passed'] for r in results)}/{len(results)} passed "
          f"(as recorded: {sum(r['passed'] for r in old)}/{len(old)}). Saved in {folder}")
    return gate(manifest['summary'], use_gate)


def _failed_record(records: dict, case: Case) -> dict:
    """The record of a request that raised: the only one in the collector with this message."""
    for run_id, record in list(records.items()):
        if record['input']['message'] == case.message and record.get('error'):
            return records.pop(run_id)
    return {'run_id': None, 'steps': [], 'model_calls': 0, 'tokens': None, 'model': {'served': None},
            'response': None, 'error': 'no run record'}


def summarize(results: list[dict]) -> dict:
    tokens = [r['tokens'] for r in results]
    known = all(t is not None for t in tokens) and tokens
    costs = [r['cost_usd'] for r in results]
    return {
        'runs': len(results),
        'passed': sum(r['passed'] for r in results),
        'must_pass_failures': sorted({r['case_id'] for r in results if r['must_pass'] and not r['passed']}),
        'tokens': {k: sum(t[k] or 0 for t in tokens) for k in ('input', 'output', 'reasoning')} if known else None,
        'cost_usd': round(sum(costs), 4) if costs and all(c is not None for c in costs) else None,
        'duration_s': round(sum(r['duration_s'] for r in results), 1),
        'model_calls': sum(r['model_calls'] for r in results),
    }


def print_report(cases: list[Case], results: list[dict], summary: dict) -> None:
    by_case = {}
    for r in results:
        by_case.setdefault(r['case_id'], []).append(r)
    rows = []
    for case in cases:
        runs = by_case.get(case.case_id, [])
        failed = sorted({c['name'] for r in runs for c in r['checks'] if not c['passed']})
        rows.append({'case': case.case_id, 'category': case.category, 'must': 'yes' if case.must_pass else '',
                     'passed': f"{sum(r['passed'] for r in runs)}/{len(runs)}",
                     'outcomes': ' '.join(sorted({str(r['outcome'] or r['status']) for r in runs})),
                     'failed checks': ', '.join(failed) or ''})
    print(text_table(rows))
    print()
    categories = {}
    for r in results:
        passed, total = categories.get(r['category'], (0, 0))
        categories[r['category']] = (passed + r['passed'], total + 1)
    print(text_table([{'category': k, 'passed': f'{p}/{t}'} for k, (p, t) in sorted(categories.items())]))
    print()
    cost = f"${summary['cost_usd']:.4f}" if summary['cost_usd'] is not None else 'unknown'
    tokens = summary['tokens']
    token_text = f"{tokens['input']} in / {tokens['output']} out" if tokens else 'unknown'
    print(f"{summary['passed']}/{summary['runs']} runs passed every check · {summary['model_calls']} model calls · "
          f"tokens {token_text} · estimated cost {cost} · {summary['duration_s']} s of requests")
    if summary['must_pass_failures']:
        print('MUST-PASS FAILURES:', ', '.join(summary['must_pass_failures']))


def main(argv=None) -> int:
    args = parse_args(argv)
    cases = load_cases(args.cases)
    problems = problems_in(cases)
    if args.validate_cases or problems:
        print(f'{len(cases)} cases read from {args.cases.name}.')
        print('\n'.join(problems) or 'No problems found.')
        return 1 if problems else 0

    if args.rescore:
        return rescore(args.rescore, args.cases, args.out, args.gate)
    if args.resume:
        folder = args.resume
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        known = {k: v for k, v in manifest['settings'].items() if k in Settings.model_fields}
        settings = Settings(_env_file=find_env_file(), **known, record_runs=False)
        by_id = {c.case_id: c for c in load_cases(args.cases)}
        cases = [by_id[case_id] for case_id in manifest['case_ids']]
        repeats, label, batch_id = manifest['repeats'], manifest['label'], manifest['batch']
        workers = args.workers or manifest.get('workers') or 1
    else:
        settings = batch_settings(args)
        if settings.prompt_version not in PROMPTS:
            print(f'Unknown prompt_version {settings.prompt_version!r}. Known: {sorted(PROMPTS)}')
            return 2
        cases, repeats, label = select_cases(args), args.repeats, args.label
        workers = args.workers or 1
        stamp = f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{label}"
        batch_id, number = stamp, 1
        while (args.out / batch_id).exists():  # two batches started in the same second
            number += 1
            batch_id = f'{stamp}-{number}'
        folder = args.out / batch_id
        folder.mkdir(parents=True)
        manifest = {
            'schema_version': 1, 'batch': batch_id, 'label': label,
            'created_at': datetime.now(UTC).isoformat(timespec='seconds'),
            'command': 'python -m evals.run ' + ' '.join(sys.argv[1:] if argv is None else argv),
            'app_version': APP_VERSION, 'prompt_version': settings.prompt_version,
            'model_requested': settings.model_name, 'models_served': [],
            'settings': {key: value for key, value in settings.model_dump(mode='json').items()
                         if key not in ('openai_api_key', 'runs_dir', 'record_runs')},
            'cases_file': args.cases.name,
            'cases_sha256': hashlib.sha256(args.cases.read_bytes()).hexdigest()[:16],
            'split': args.split, 'repeats': repeats, 'workers': workers, 'case_ids': [c.case_id for c in cases],
        }

    records: dict[str, dict] = {}
    service = SupportService(build_support_agent(settings), settings=settings,
                             run_sink=lambda record: records.__setitem__(record['run_id'], record))
    tools.reset_demo_state()

    work = [(case, repeat) for repeat in range(1, repeats + 1) for case in cases]
    done = {(r['case_id'], r['repeat']) for r in _read_jsonl(folder / 'results.jsonl')}
    todo = [w for w in work if (w[0].case_id, w[1]) not in done]
    # Faults are process-wide, so fault cases always run alone, after the others.
    rounds = _rounds([w for w in todo if not w[0].faults], workers) + [[w] for w in todo if w[0].faults]
    print(f'Batch {batch_id}: {len(todo)} of {len(work)} runs to do, {len(cases)} cases on {settings.model_name} ...',
          flush=True)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch_round in rounds:
            if args.max_seconds and time.monotonic() - started > args.max_seconds:
                break  # out of time: what ran is saved; --resume continues
            outputs = list(pool.map(lambda w: run_one(service, records, w[0], w[1], batch_id, label), batch_round))
            _append_jsonl(folder / 'runs.jsonl', [record for record, _ in outputs])
            _append_jsonl(folder / 'results.jsonl', [result for _, result in outputs])

    order = {(c.case_id, r): i for i, (c, r) in enumerate(work)}
    results = sorted(_read_jsonl(folder / 'results.jsonl'), key=lambda r: order[(r['case_id'], r['repeat'])])
    runs = _read_jsonl(folder / 'runs.jsonl')
    complete = len(results) == len(work)
    manifest |= {'complete': complete, 'summary': summarize(results), 'updated_at': datetime.now(UTC).isoformat(timespec='seconds'),
                 'models_served': sorted({r['model']['served'] for r in runs if r['model']['served']})}
    if complete:  # file order = case order, so the files read like the report
        run_order = {r['run_id']: i for i, r in enumerate(results)}
        _write_jsonl(folder / 'results.jsonl', results)
        _write_jsonl(folder / 'runs.jsonl', sorted(runs, key=lambda r: run_order.get(r['run_id'], len(run_order))))
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if not complete:
        print(f'{len(results)} of {len(work)} runs saved. Continue with: python -m evals.run --resume {folder}')
        return 3
    print_report(cases, results, manifest['summary'])
    print(f'Saved in {folder}')
    return gate(manifest['summary'], args.gate)


def _rounds(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open('a', encoding='utf-8') as file:
        file.writelines(json.dumps(row, ensure_ascii=False, default=str) + '\n' for row in rows)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, default=str) + '\n' for row in rows), encoding='utf-8')

if __name__ == '__main__':
    sys.exit(main())
