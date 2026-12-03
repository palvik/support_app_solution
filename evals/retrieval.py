"""Measure retrieval on its own: did search return a section the answer needs? No model is called.

    python -m evals.retrieval                                   # each case's own message: hit@1, hit@3, hit@5
    python -m evals.retrieval r1-baseline                       # ... and the searches the agent wrote in a batch
    python -m evals.retrieval r1-baseline --set search_stemming=true   # replay those searches on a changed index

A case's relevant sections are its expected.retrieved_any: the sections a correct answer needs.
hit@k: at least one relevant section is among the first k results of a search.

The user's message is not what the agent searches for: the agent writes its own queries, often
several. So retrieval is measured twice: for the message (cheap, but not what happened) and for the
queries in a recorded batch (what happened). Replaying those queries on a changed index estimates
a retrieval change before any model runs; only a new batch shows what the agent then does.
"""

import argparse
import sys

from app.retrieval import PolicyIndex, get_index
from app.settings import Settings

from .batches import Batch, load_batch
from .cases import Case, load_cases
from .table import text_table

KS = (1, 3, 5)


def index_for(settings: Settings) -> PolicyIndex:
    return get_index(include_superseded=not settings.search_exclude_superseded, stemming=settings.search_stemming)


def first_relevant_rank(index: PolicyIndex, query: str, relevant: set[str], depth: int = 10) -> int | None:
    """The rank of the first relevant section among the first `depth` results, or None."""
    return next((hit.rank for hit in index.search(query, k=depth) if hit.chunk.id in relevant), None)


def message_rows(cases: list[Case], index: PolicyIndex) -> list[dict]:
    rows = []
    for case in cases:
        relevant = case.expected.retrieved_any
        rank = first_relevant_rank(index, case.message, set(relevant))
        rows.append({'case': case.case_id, 'relevant section': relevant[0] + (f' (+{len(relevant) - 1})' if len(relevant) > 1 else ''),
                     'first relevant rank': rank} | {f'hit@{k}': 'yes' if rank and rank <= k else '' for k in KS})
    return rows


def searches(record: dict) -> list[dict]:
    """The search steps of one run: the agent's query and what it got back."""
    return [step for step in record['steps'] if step['kind'] == 'tool' and step['tool'] == 'search_policy']


def batch_rows(batch: Batch, cases: list[Case], replay: tuple[PolicyIndex, int] | None = None) -> list[dict]:
    """Per case: in how many runs, and in how many searches, a relevant section came back.
    With replay=(index, k), the same queries are also searched again on that index."""
    rows = []
    for case in cases:
        relevant = set(case.expected.retrieved_any)
        runs = [r for r in batch.runs.values() if r['labels']['case_id'] == case.case_id]
        if not runs:
            continue
        found = [[any(hit['id'] in relevant for hit in step.get('artifact') or []) for step in searches(r)]
                 for r in runs]
        row = {'case': case.case_id, 'runs': len(runs),
               'runs that found it': f'{sum(any(f) for f in found)}/{len(runs)}',
               'searches that found it': f'{sum(map(sum, found))}/{sum(map(len, found))}'}
        if replay:
            index, k = replay
            again = [[any(hit.chunk.id in relevant for hit in index.search(step['args'].get('query', ''), k=k))
                      for step in searches(r)] for r in runs]
            row |= {'replayed: runs': f'{sum(any(f) for f in again)}/{len(runs)}',
                    'replayed: searches': f'{sum(map(sum, again))}/{sum(map(len, again))}'}
        rows.append(row)
    return rows


def describe(settings: Settings) -> str:
    return (f"k={settings.search_k}, stemming {'on' if settings.search_stemming else 'off'}, "
            f"superseded documents {'excluded' if settings.search_exclude_superseded else 'included'}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Measure retrieval on its own (no model calls).')
    parser.add_argument('batch', nargs='?', help='a batch whose recorded searches to measure, e.g. r1-baseline')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                        help='change the index, e.g. --set search_stemming=true or --set search_k=5')
    parser.add_argument('--split', choices=['dev', 'held_out', 'all'], default='all')
    args = parser.parse_args(argv)
    settings = Settings(**dict(item.split('=', 1) for item in args.set))
    index = index_for(settings)
    cases = [c for c in load_cases() if c.expected.retrieved_any and (args.split == 'all' or c.split == args.split)]

    rows = message_rows(cases, index)
    print(f"Each case's own message as the query ({describe(settings)}):\n")
    print(text_table(rows))
    print('\n' + ' · '.join(f"hit@{k} {sum(r[f'hit@{k}'] == 'yes' for r in rows)}/{len(rows)}" for k in KS)
          + f'   (the app returns the first {settings.search_k})')

    if args.batch:
        batch = load_batch(args.batch)
        replay = (index, settings.search_k) if args.set else None
        print(f'\nThe searches the agent wrote in {batch.label}, as recorded'
              + (f'; replayed with {describe(settings)}' if replay else '') + ':\n')
        print(text_table(batch_rows(batch, cases, replay)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
