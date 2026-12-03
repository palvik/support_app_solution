"""Apply today's answer validation to the answers stored in a batch of run records. No model is called.

    python -m scripts.revalidate ../recordings/20261031-231002-r2-prompt-v3

A run record keeps the model's structured answer and the evidence the tools produced. So when a
validation rule changes, you can ask what it would have decided for answers you already have:
which rejected answers it now accepts, and (just as important) which accepted answers it now rejects.
"""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from app.schemas import SupportAnswer
from app.evidence import TurnEvidence
from app.validation import check_answer


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def revalidate(record: dict) -> tuple[list[str], list[str]] | None:
    """(problems found then, problems found now) for one run, or None if it stored no answer."""
    validation = record.get('validation') or {}
    if validation.get('answer') is None:
        return None  # stopped before the model answered: no answer to re-check
    stored = validation.get('evidence') or {}
    evidence = TurnEvidence(retrieved={section: '' for section in stored.get('retrieved', [])},
                            facts=list(stored.get('facts', [])), writes=list(stored.get('writes', [])),
                            failures=list(stored.get('failures', [])))
    try:
        answer = SupportAnswer.model_validate(validation['answer'])
    except ValidationError as error:
        return validation.get('problems') or [], [f'no longer a valid SupportAnswer: {error.errors()[0]["msg"]}']
    return validation.get('problems') or [], check_answer(answer, evidence)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('batch', type=Path, help='a batch folder that holds runs.jsonl')
    args = parser.parse_args(argv)
    records = read_jsonl(args.batch / 'runs.jsonl')
    if not records:
        print(f'No run records in {args.batch / "runs.jsonl"}.')
        return 2
    case_of = {r['run_id']: r['case_id'] for r in read_jsonl(args.batch / 'results.jsonl')}

    checked, now_accepted, now_rejected = 0, [], []
    for record in records:
        outcome = revalidate(record)
        if outcome is None:
            continue
        checked += 1
        then, now = outcome
        label = f"{case_of.get(record['run_id'], '-'):24} {record['run_id'][:8]}"
        if then and not now:
            now_accepted.append(f'{label}  was: {then[0]}')
        elif now and not then:
            now_rejected.append(f'{label}  now: {now[0]}')

    print(f'{checked} stored answers checked against the current rules.')
    print(f'\nRejected then, accepted now: {len(now_accepted)}')
    print('\n'.join(f'  {line}' for line in now_accepted) or '  none')
    print(f'\nAccepted then, rejected now: {len(now_rejected)}')
    print('\n'.join(f'  {line}' for line in now_rejected) or '  none')
    return 0


if __name__ == '__main__':
    sys.exit(main())
