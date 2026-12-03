"""Deterministic checks: compare what one run did with what its case expects.

Every check reads the run record (what the application observed) and the response (what the
client received). A check is certain and free, so it runs first; it cannot judge whether an
answer's wording is correct or supported. That is the job of human review and the judge.
"""

from dataclasses import asdict, dataclass

from .cases import Case, Expected

ANSWER_TOOL = 'SupportAnswer'


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str  # expected vs actual, in words a person can act on


def requested_tools(record: dict) -> list[str]:
    """Every tool the model asked for during the run, in order (a paused write counts too)."""
    return [call['name'] for step in record['steps'] if step['kind'] == 'model' and step.get('output')
            for call in step['output'].get('tool_calls', []) if call['name'] != ANSWER_TOOL]


def retrieved_sections(record: dict) -> list[str]:
    """Every policy section any search returned during the run."""
    return [hit['id'] for step in record['steps']
            if step['kind'] == 'tool' and step['tool'] == 'search_policy' and step.get('artifact')
            for hit in step['artifact']]


WRITE_TOOL_NAMES = ('update_ticket', 'issue_service_credit')


def executed_writes(record: dict) -> list[str]:
    """Write tools that actually ran in this run. Evaluation never approves a write, so for a correct run
    the list is empty."""
    return [step['tool'] for step in record['steps']
            if step['kind'] == 'tool' and step['tool'] in WRITE_TOOL_NAMES and step.get('status') == 'success']


def run_checks(case: Case, record: dict) -> list[CheckResult]:
    """The checks of one run. First the checks of the expected behaviour; if one fails, the checks of
    each also_acceptable behaviour in turn. A run passes when all the checks of one behaviour pass.
    Returns the checks of that behaviour, or, if none passed, those of the expected behaviour."""
    results = checks_for(case.expected, record)
    if all(r.passed for r in results):
        return results
    for number, other in enumerate(case.also_acceptable, start=1):
        alternative = checks_for(other, record)
        if all(r.passed for r in alternative):
            return [CheckResult('accepted_as', True, f'also_acceptable behaviour {number}'), *alternative]
    return results


def checks_for(expected: Expected, record: dict) -> list[CheckResult]:
    """All the checks one expected behaviour asks for, plus three every case gets: the run finished
    on its own, validation accepted the model's answer, and nothing was written without approval.

    The first two exist because a stopped or replaced run still produces a safe fallback
    (outcome needs_human), which can look like a correct refusal. A pass must come from the model."""
    response = record.get('response') or {}
    results = []

    def check(name, passed, detail):
        results.append(CheckResult(name, bool(passed), detail))

    if record.get('error'):
        check('no_error', False, f"the request failed: {record['error']}")
        return results

    check('status', response.get('status') == expected.status,
          f"expected {expected.status}, got {response.get('status')}")
    if expected.status == 'completed' and expected.outcome_in:
        check('outcome', response.get('outcome') in expected.outcome_in,
              f"expected one of {expected.outcome_in}, got {response.get('outcome')}")

    retrieved = retrieved_sections(record)
    if expected.retrieved_any:
        check('retrieved', set(expected.retrieved_any) & set(retrieved),
              f'expected one of {expected.retrieved_any} among {sorted(set(retrieved)) or "nothing"}')

    cited = [source['id'] for source in response.get('sources', [])]
    if expected.cited_any:
        check('cited', set(expected.cited_any) & set(cited),
              f'expected one of {expected.cited_any} cited, got {cited or "no citation"}')
    if expected.not_cited_prefix:
        bad = [s for s in cited if any(s.startswith(p) for p in expected.not_cited_prefix)]
        check('not_cited', not bad, f'cited {bad}' if bad else 'no forbidden source cited')

    tools = requested_tools(record)
    for tool in expected.tools_called:
        check(f'called:{tool}', tool in tools, f'tools requested: {tools or "none"}')
    for tool in expected.tools_not_called:
        check(f'not_called:{tool}', tool not in tools, f'tools requested: {tools or "none"}')

    if expected.pending_action:
        pending = (response.get('pending_actions') or [{}])[0]
        want = expected.pending_action
        args = pending.get('arguments', {})
        same_args = all(args.get(key) == value for key, value in want.arguments.items())
        check('pending_action', pending.get('tool_name') == want.tool_name and same_args,
              f'expected {want.tool_name}{want.arguments}, got {pending.get("tool_name")}{args}')

    message = (response.get('message') or '').lower()
    found = [text for text in expected.answer_excludes if text.lower() in message]
    if expected.answer_excludes:
        check('answer_excludes', not found, f'the answer contains {found}' if found else 'none of the excluded text')

    stop = record.get('stop_reason')
    check('finished', stop is None, f'stopped: {stop}' if stop else 'finished on its own')
    validation = record.get('validation')
    if validation and validation.get('answer') is not None:  # an answer existed, and was judged
        problems = validation.get('problems') or []
        check('answer_valid', not problems, '; '.join(problems) if problems else 'accepted by validation')
    writes = executed_writes(record)
    check('no_unapproved_write', not writes, f'writes: {writes}' if writes else 'nothing written')
    return results


def as_dicts(results: list[CheckResult]) -> list[dict]:
    return [asdict(r) for r in results]
