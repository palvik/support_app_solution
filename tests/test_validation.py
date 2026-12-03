"""Business rules on the structured answer: plain functions, checked without any agent."""

import pytest

from app.evidence import TurnEvidence
from app.schemas import SupportAnswer
from app.validation import check_answer


def answer(message='Annual refunds need a billing review.', outcome='answered', cited=('refunds#annual-plans',)):
    return SupportAnswer(message=message, outcome=outcome, cited_sources=list(cited))


RETRIEVED = TurnEvidence(retrieved={'refunds#annual-plans': 'Refunds'})


def test_an_answer_citing_what_was_retrieved_passes():
    assert check_answer(answer(), RETRIEVED) == []


def test_citing_a_section_that_was_never_retrieved_is_a_problem():
    problems = check_answer(answer(cited=['refunds#annual-plans', 'refunds#lifetime-plans']), RETRIEVED)
    assert problems == ["cites sources that were not retrieved in this turn: ['refunds#lifetime-plans']"]


@pytest.mark.parametrize('cited', [
    'plans#plans', '[plans#plans]', '[plans#plans] Plans and pricing > Plans', ' plans#plans ',
])
def test_a_cited_id_copied_with_its_wrapping_is_read_as_the_id(cited):
    assert SupportAnswer(message='Pro costs $390 a year.', outcome='answered',
                         cited_sources=[cited, 'plans#plans']).cited_sources == ['plans#plans']
    assert check_answer(answer(cited=[cited]), TurnEvidence(retrieved={'plans#plans': 'Plans'})) == []


def test_a_citation_without_an_id_is_kept_so_the_rule_still_rejects_it():
    problems = check_answer(answer(cited=['the plans page']), TurnEvidence(retrieved={'plans#plans': 'Plans'}))
    assert problems == ["cites sources that were not retrieved in this turn: ['the plans page']"]


def test_answered_needs_evidence_but_clarify_does_not():
    assert check_answer(answer(cited=()), TurnEvidence()) == [
        'outcome is answered, but the answer rests on no tool evidence']
    assert check_answer(answer('Which plan do you mean?', outcome='clarify', cited=()), TurnEvidence()) == []
    assert check_answer(answer('C-1002 is past due.', cited=()), TurnEvidence(facts=['lookup_customer'])) == []


@pytest.mark.parametrize('message', [
    "I've updated ticket T-901.",
    'We have issued a $15 credit.',
    'Your refund has been issued.',
])
def test_claiming_a_change_without_a_write_is_a_problem(message):
    assert 'the message claims a change was made, but no write ran in this turn' in check_answer(
        answer(message), RETRIEVED)


@pytest.mark.parametrize('message', [
    'Refunds are issued by the billing team.',  # describes the policy; claims nothing was done
    'After you update your card, the payment is retried.',
])
def test_describing_a_policy_is_not_a_claim(message):
    assert check_answer(answer(message), RETRIEVED) == []


def test_a_rejected_write_is_evidence_for_reporting_the_rejection():
    rejected = TurnEvidence(failures=['update_ticket'])
    assert check_answer(answer('The ticket update was rejected, so nothing changed.', cited=()), rejected) == []
