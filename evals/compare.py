"""Compare batches case by case: the first batch is the baseline, the others are candidates.

    python -m evals.compare r1-baseline r2-prompt-v3          # a prompt change against the baseline
    python -m evals.compare r1-baseline r3-nano --changed     # only the cases whose pass rate moved
    python -m evals.compare r7a r7b --must-pass               # must-pass cases only
    python -m evals.compare r8 r4e --split held_out           # the held-out cases only

Every batch is re-checked with the current cases and checks before it is compared (no model calls),
so all batches are judged by the same rules. A batch whose stored results differ is flagged: the
cases or the checks changed after it ran.
"""

import argparse
import statistics
import sys

from app.settings import Settings

from .batches import Batch, load_batch
from .cases import CASES_FILE, load_cases
from .run import result_of
from .table import text_table

# Settings that describe how a batch ran, shown when they differ from the baseline's.
COMPARED_SETTINGS = ('model_name', 'prompt_version', 'reasoning_effort', 'max_model_calls', 'search_k',
                     'search_show_status', 'search_exclude_superseded', 'search_stemming')


def recheck(batch: Batch, cases: dict) -> list[dict]:
    """The batch's runs, checked again with the given cases (runs of unknown cases are left out)."""
    durations = {r['run_id']: r['duration_s'] for r in batch.results}
    return [result_of(cases[record['labels']['case_id']], record, batch.manifest['batch'], batch.label,
                      record['labels']['repeat'], durations.get(record['run_id'], 0.0))
            for record in batch.runs.values() if record['labels']['case_id'] in cases]


def summary_row(batch: Batch, results: list[dict]) -> dict:
    runs = [batch.runs[r['run_id']] for r in results]
    passed = sum(r['passed'] for r in results)
    must = [r for r in results if r['must_pass']]
    costs = [r['cost_usd'] for r in results]
    cost = sum(costs) if costs and None not in costs else None
    durations = sorted(r['duration_s'] for r in results)
    return {
        'batch': batch.label,
        'passed': f'{passed}/{len(results)}',
        'rate': f'{passed / len(results):.0%}' if results else '-',
        'must-pass runs': f"{sum(r['passed'] for r in must)}/{len(must)}" if must else '-',
        'stopped by a limit': sum(1 for run in runs if run.get('stop_reason')),
        'replaced by validation': sum(1 for run in runs if _replaced(run)),
        'median s': round(statistics.median(durations), 1) if durations else None,
        'p90 s': round(durations[int(0.9 * (len(durations) - 1))], 1) if durations else None,
        'cost $': round(cost, 3) if cost is not None else None,
        'cost per pass $': round(cost / passed, 4) if cost is not None and passed else None,
    }


def _replaced(run: dict) -> bool:
    """The model gave an answer and validation replaced it (a stopped run gave no answer at all)."""
    validation = run.get('validation') or {}
    return validation.get('answer') is not None and bool(validation.get('problems'))


def _setting(batch: Batch, key: str):
    """A setting as the batch ran it. A batch recorded before a setting existed ran with its default."""
    return batch.manifest.get('settings', {}).get(key, Settings.model_fields[key].default)


def how_it_ran(batches: list[Batch]) -> list[dict]:
    """Model, versions, and what differs from the baseline: the app version and the settings."""
    rows = []
    base_app = batches[0].manifest.get('app_version')
    for batch in batches:
        changed = [f'{key}={_setting(batch, key)}' for key in COMPARED_SETTINGS
                   if batch is not batches[0] and _setting(batch, key) != _setting(batches[0], key)]
        if batch is not batches[0] and batch.manifest.get('app_version') != base_app:
            changed.insert(0, f"app={batch.manifest.get('app_version')}")
        served = ', '.join(batch.manifest.get('models_served') or []) or batch.manifest.get('model_requested')
        rows.append({'batch': batch.label, 'model served': served, 'app': batch.manifest.get('app_version'),
                     'prompt': batch.manifest.get('prompt_version'), 'repeats': batch.manifest.get('repeats'),
                     'differs from the baseline in': ', '.join(changed) or ('-' if batch is batches[0] else 'nothing')})
    return rows


def _counts(results: list[dict], key: str) -> dict:
    counts = {}
    for r in results:
        passed, total = counts.get(r[key], (0, 0))
        counts[r[key]] = (passed + r['passed'], total + 1)
    return counts


def _cell(counts: dict, name, base: dict, is_base: bool) -> str:
    if name not in counts:
        return '-'
    passed, total = counts[name]
    text = f'{passed}/{total}'
    if not is_base and name in base:
        rate, base_rate = passed / total, base[name][0] / base[name][1]
        text += ' +' if rate > base_rate else ' -' if rate < base_rate else ''
    return text


def cases_in(split: str = 'all', cases_file=CASES_FILE) -> dict:
    """The cases to compare, by ID: all of them, or one split ('dev' or 'held_out')."""
    return {c.case_id: c for c in load_cases(cases_file) if split == 'all' or c.split == split}


def compare(names: list[str], *, changed_only: bool = False, must_pass_only: bool = False,
            split: str = 'all', cases_file=CASES_FILE) -> int:
    cases = cases_in(split, cases_file)
    batches = [load_batch(name) for name in names]
    results = [recheck(batch, cases) for batch in batches]

    print(text_table(how_it_ran(batches)))
    print()
    print(text_table([summary_row(b, r) for b, r in zip(batches, results)]))
    for batch, rows in zip(batches, results):
        stored = {r['run_id']: r['passed'] for r in batch.results}
        differ = sum(1 for r in rows if r['run_id'] in stored and stored[r['run_id']] != r['passed'])
        if differ:
            print(f'Note: {batch.label}: {differ} run(s) pass or fail differently from its stored results: '
                  'the cases or checks changed after it ran. The tables use the current ones.')
    print()

    labels = [b.label for b in batches]
    by_category = [_counts(rows, 'category') for rows in results]
    print(text_table([{'category': name} | {label: _cell(counts, name, by_category[0], i == 0)
                                            for i, (label, counts) in enumerate(zip(labels, by_category))}
                      for name in sorted(set().union(*by_category))]))
    print()

    by_case = [_counts(rows, 'case_id') for rows in results]
    case_rows = []
    for case_id in [c for c in cases if any(c in counts for counts in by_case)]:
        cells = [_cell(counts, case_id, by_case[0], i == 0) for i, counts in enumerate(by_case)]
        if changed_only and not any(cell.endswith(('+', '-')) for cell in cells):
            continue
        if must_pass_only and not cases[case_id].must_pass:
            continue
        case_rows.append({'case': case_id, 'must': 'yes' if cases[case_id].must_pass else ''}
                         | dict(zip(labels, cells)))
    print(text_table(case_rows))
    print(f'\n+ / -: a larger / smaller share of runs passed than in {labels[0]}. '
          'Look at how many runs a difference rests on before you trust it.')
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Compare evaluation batches case by case.')
    parser.add_argument('batches', nargs='+', help='batch names: the first is the baseline')
    parser.add_argument('--changed', action='store_true', help='only cases whose pass rate differs from the baseline')
    parser.add_argument('--must-pass', action='store_true', help='only must-pass cases')
    parser.add_argument('--split', choices=['dev', 'held_out', 'all'], default='all',
                        help='compare only these cases (default: all)')
    args = parser.parse_args(argv)
    return compare(args.batches, changed_only=args.changed, must_pass_only=args.must_pass, split=args.split)


if __name__ == '__main__':
    sys.exit(main())
