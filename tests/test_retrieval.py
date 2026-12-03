"""The policy library and its BM25 search: deterministic, no model involved."""

import re

from app.retrieval import PolicyIndex, get_index, load_chunks, parse_document
from app.tools import search_policy


def test_every_policy_document_parses_into_sections_with_stable_ids():
    chunks = load_chunks()
    assert len(chunks) >= 30
    assert all(re.fullmatch(r'[a-z0-9-]+#[a-z0-9-]+', c.id) for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert {c.status for c in chunks} == {'current', 'superseded'}


def test_a_section_is_one_chunk_with_its_document_metadata():
    text = '---\nid: demo\ntitle: Demo policy\nstatus: current\n---\n\n## First rule\nLine one.\nLine two.\n\n## Second\nMore.\n'
    first, second = parse_document(text)
    assert (first.id, first.title, first.section, first.text) == ('demo#first-rule', 'Demo policy', 'First rule',
                                                                 'Line one. Line two.')
    assert second.id == 'demo#second'


def test_search_ranks_the_matching_section_first():
    hits = get_index().search('Can I get a refund on my annual plan after 20 days?', k=3)
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].chunk.id == 'refunds#annual-plans'
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_no_shared_word_means_no_result():
    assert get_index().search('zxqv') == []
    assert get_index().search('Is that allowed?') == []  # 'allowed' appears in no policy
    assert get_index().search('', k=3) == []


def test_ties_are_broken_by_id_so_results_are_reproducible():
    text = ('---\nid: twin\ntitle: Twin\n---\n\n## Beta\nsame words here\n\n## Alpha\nsame words here\n\n'
            '## Other\nsomething unrelated entirely\n')
    hits = PolicyIndex(parse_document(text)).search('same words', k=2)
    assert hits[0].score == hits[1].score
    assert [h.chunk.id for h in hits] == ['twin#alpha', 'twin#beta']


def test_the_tool_shows_ids_to_the_model_and_keeps_ranks_for_the_application():
    message = search_policy.invoke({'name': 'search_policy', 'args': {'query': 'annual plan refund'},
                                    'id': 'call-1', 'type': 'tool_call'})
    assert '[refunds#annual-plans]' in message.content
    assert message.artifact[0] == {'id': 'refunds#annual-plans', 'title': 'Refunds',
                                   'score': message.artifact[0]['score'], 'rank': 1}
    assert 'score' not in message.content  # the model sees text and ids, not scores


def search(tool, query):
    return tool.invoke({'name': 'search_policy', 'args': {'query': query}, 'id': 'call-1', 'type': 'tool_call'})


def test_the_search_tool_can_show_each_sections_status():
    from app.tools import make_search_policy
    plain = search(make_search_policy(), 'service credit amounts up to $50 without approval')
    shown = search(make_search_policy(show_status=True), 'service credit amounts up to $50 without approval')
    assert 'SUPERSEDED' not in plain.content
    assert '[service-credits-2025#amounts] Service credits (2025 version) > Amounts (SUPERSEDED: no longer in force)' in shown.content
    assert '(current, in force since 2026-07-01)' in shown.content


def test_the_search_tool_can_leave_superseded_documents_out():
    from app.tools import make_search_policy
    result = search(make_search_policy(k=10, exclude_superseded=True), 'service credit amounts approval outage')
    assert result.artifact and not any(hit['id'].startswith('service-credits-2025') for hit in result.artifact)


def test_the_agent_builds_its_search_tool_from_settings():
    from app.agent import build_support_agent
    from app.settings import Settings
    from tests.scripted_model import ScriptedChatModel, final, search as search_reply
    settings = Settings(_env_file=None, model_name='offline:demo', search_k=5)
    agent = build_support_agent(settings, model=ScriptedChatModel(messages=iter([search_reply('annual plan cancellation trial payment'), final(outcome='clarify')])))
    result = agent.invoke({'messages': [{'role': 'user', 'content': 'refund?'}]},
                          config={'configurable': {'thread_id': 't'}}, version='v2')
    [tool_message] = [m for m in result.value['messages'] if m.type == 'tool' and m.name == 'search_policy']
    assert len(tool_message.artifact) == 5
