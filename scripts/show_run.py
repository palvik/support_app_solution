"""Print one run record as a readable story, step by step. Run from this project folder:

    python -m scripts.show_run <run_id>          # the first characters are enough
    python -m scripts.show_run <run_id> --full   # every message and tool output in full
    python -m scripts.show_run --last            # the most recent run

It searches runs/ and evals/results/ for the record. Read it in the debugging order:
input -> retrieved context -> model output -> validation -> response.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def find_records(folders: list[Path]) -> list[dict]:
    records = []
    for folder in folders:
        for path in sorted(folder.rglob('*.jsonl')):
            for line in path.read_text(encoding='utf-8').splitlines():
                if line.strip().startswith('{'):
                    item = json.loads(line)
                    if 'steps' in item and 'run_id' in item:  # a run record, not an evaluation result
                        records.append(item)
    return records


def short(text, limit: int, full: bool) -> str:
    text = ' '.join(str(text).split())
    return text if full or len(text) <= limit else text[:limit - 1] + '…'


def describe_call(call: dict, full: bool) -> str:
    args = ', '.join(f'{k}={short(json.dumps(v, ensure_ascii=False), 60, full)}' for k, v in call['args'].items())
    return f"{call['name']}({args})"


def show(record: dict, full: bool = False) -> str:
    out = []
    model = record['model']
    labels = ' · '.join(f'{k} {v}' for k, v in record.get('labels', {}).items())
    out.append(f"RUN {record['run_id']}  ({record['kind']}, thread {record['thread_id'][:8]})" + (f'  [{labels}]' if labels else ''))
    out.append(f"    {record['started_at']}  ·  {record['duration_ms'] / 1000:.1f} s  ·  "
               f"{model['served'] or model['requested']}  ·  prompt {record['app']['prompt_version']}  ·  "
               f"{record['model_calls']} model calls  ·  tokens {_tokens(record['tokens'])}")
    out.append(f"INPUT  {short(record['input']['message'], 200, full)!r}")
    for step in record['steps']:
        at = f"{step['n']:>2}  {step['started_ms'] / 1000:5.1f}s"
        if step['kind'] == 'model':
            new = [m for m in step['new_input'] if m['role'] not in ('human', 'ai')]
            seen = '; '.join(f"{m.get('tool', m['role'])}: {short(m['text'], 80, full)}" for m in new)
            out.append(f"{at}  MODEL  ({step['duration_ms'] / 1000:.1f}s, tokens {_tokens(step.get('tokens'))})"
                       + (f"\n             saw: {seen}" if seen else ''))
            if step.get('error'):
                out.append(f'             ERROR {step["error"]}')
                continue
            output = step['output'] or {}
            for call in output.get('tool_calls', []):
                out.append(f'             -> {describe_call(call, full)}')
            if output.get('text'):
                out.append(f"             -> says: {short(output['text'], 160, full)!r}")
        else:
            out.append(f"{at}  TOOL   {describe_call({'name': step['tool'], 'args': step['args']}, full)}"
                       f"  [{step['status']}, {step['duration_ms']:.0f} ms]")
            if step.get('error'):
                out.append(f"             ERROR {step['error']}")
            elif step.get('artifact'):
                hits = ', '.join(f"{a['id']} ({a['score']})" for a in step['artifact'])
                out.append(f'             retrieved: {hits}')
            elif step.get('output'):
                out.append(f"             returned: {short(step['output'], 160, full)!r}")
    validation = record.get('validation')
    if validation:
        evidence = validation['evidence'] or {}
        out.append(f"VALIDATION  problems: {validation['problems'] or 'none'}")
        out.append(f"            evidence: retrieved {evidence.get('retrieved')}, facts {evidence.get('facts')}, "
                   f"writes {evidence.get('writes')}, failures {evidence.get('failures')}")
        if record.get('stop_reason'):
            out.append(f"            stopped: {record['stop_reason']}")
    response = record.get('response')
    if response:
        detail = (f"{response['outcome']}, sources {[s['id'] for s in response['sources']]}"
                  if response['status'] == 'completed'
                  else f"pending {[a['tool_name'] for a in response['pending_actions']]}")
        out.append(f"RESPONSE  {response['status']} · {detail}")
        if response.get('message'):
            out.append(f"          {short(response['message'], 300, full)!r}")
    if record.get('error'):
        out.append(f"ERROR  {record['error']}")
    return '\n'.join(out)


def _tokens(tokens: dict | None) -> str:
    if not tokens:
        return 'unknown'
    return f"{tokens['input']} in / {tokens['output']} out" + (f" ({tokens['reasoning']} reasoning)" if tokens.get('reasoning') else '')


def main() -> None:
    parser = argparse.ArgumentParser(description='Print one run record.')
    parser.add_argument('run_id', nargs='?', help='the run ID, or its first characters')
    parser.add_argument('--last', action='store_true', help='show the most recent run')
    parser.add_argument('--full', action='store_true', help='do not shorten texts')
    parser.add_argument('--folder', action='append', type=Path, help='where to look (default: runs/ and evals/results/)')
    args = parser.parse_args()
    folders = args.folder or [PROJECT / 'runs', PROJECT / 'evals' / 'results']
    records = find_records([f for f in folders if f.exists()])
    if args.last and records:
        matches = [max(records, key=lambda r: r['started_at'])]
    else:
        matches = [r for r in records if args.run_id and r['run_id'].startswith(args.run_id)]
    if len(matches) != 1:
        sys.exit(f'{len(matches)} runs match. Give more characters of the run ID, or use --last.')
    print(show(matches[0], full=args.full))


if __name__ == '__main__':
    main()
