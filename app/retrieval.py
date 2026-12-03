"""Policy retrieval: load the policy library, split it into sections, search it with BM25.

Each `##` section of a policy document is one chunk with a stable ID, `<document id>#<section slug>`
(for example `refunds#annual-plans`). Answers cite these IDs, validation checks them, and evaluation
compares them with the sources a case expects.

BM25 is a lexical ranking: it scores a chunk by the query words it contains, giving more weight to
rarer words. It needs no model download, so retrieval works offline.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

POLICY_DIR = Path(__file__).resolve().parents[1] / 'data' / 'policies'

# The same small tokenizer as Module 4's hybrid-search demo: lowercase words, minus common words.
STOP_WORDS = frozenset("""
a an and are as at be been but by can could do does for from how i if in is it its itself
my me of on or our should that the their these they this those to was we were what when where
which who why will with would you your
""".split())


@dataclass(frozen=True)
class Chunk:
    """One section of one policy document: the unit we search, cite and evaluate."""

    id: str
    doc_id: str
    title: str
    section: str
    text: str
    status: str  # 'current' or 'superseded'
    effective: str


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    rank: int


def light_stem(token: str) -> str:
    """Strip a plural ending, so that 'credits' matches 'credit' and 'outages' matches 'outage'.

    Deliberately tiny (candidate fix D, session 2). Real stemmers, such as Porter or Snowball, also
    handle -ing, -ed and many exceptions. Words ending in -ss, -us or -is keep their s."""
    if len(token) > 4 and token.endswith('ies'):
        return token[:-3] + 'y'
    if len(token) > 3 and token.endswith('s') and not token.endswith(('ss', 'us', 'is')):
        return token[:-1]
    return token


def tokenize(text: str, stemming: bool = False) -> list[str]:
    tokens = [token for token in re.findall(r'\b\w+\b', text.lower()) if token not in STOP_WORDS]
    return [light_stem(token) for token in tokens] if stemming else tokens


def _slug(heading: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', heading.lower()).strip('-')


def parse_document(text: str) -> list[Chunk]:
    """Split one markdown policy document (front matter + `##` sections) into chunks."""
    _, front, body = text.split('---', 2)
    meta = dict(line.split(':', 1) for line in front.strip().splitlines())
    meta = {key.strip(): value.strip() for key, value in meta.items()}
    chunks = []
    for block in re.split(r'^## ', body, flags=re.MULTILINE)[1:]:
        heading, _, section_text = block.partition('\n')
        chunks.append(Chunk(
            id=f"{meta['id']}#{_slug(heading)}",
            doc_id=meta['id'],
            title=meta['title'],
            section=heading.strip(),
            text=' '.join(section_text.split()),
            status=meta.get('status', 'current'),
            effective=meta.get('effective', ''),
        ))
    return chunks


def load_chunks(folder: Path = POLICY_DIR) -> list[Chunk]:
    chunks = [chunk for path in sorted(folder.glob('*.md'))
              for chunk in parse_document(path.read_text(encoding='utf-8'))]
    ids = [chunk.id for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError('Two policy sections share an ID: give them different headings.')
    return chunks


class PolicyIndex:
    """BM25 over the policy chunks. The title and heading are indexed with the text, so a chunk
    can be found by what its document is about, not only by its own sentences."""

    def __init__(self, chunks: list[Chunk], stemming: bool = False):
        self.chunks = chunks
        self.stemming = stemming  # the same tokenizer must read the chunks and the query
        self._tokens = [tokenize(f'{c.title} {c.section} {c.text}', stemming) for c in chunks]
        self._token_sets = [set(tokens) for tokens in self._tokens]
        self._bm25 = BM25Okapi(self._tokens)

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        """The k best chunks for the query. A chunk sharing no word with the query is never
        returned: an empty result is an honest answer, not a failure."""
        terms = tokenize(query, self.stemming)
        if not terms or k <= 0:
            return []
        scores = self._bm25.get_scores(terms)
        query_terms = set(terms)
        candidates = [(float(scores[i]), chunk.id, chunk) for i, chunk in enumerate(self.chunks)
                      if query_terms & self._token_sets[i]]
        candidates.sort(key=lambda item: (-item[0], item[1]))  # ties broken by ID, reproducibly
        return [SearchHit(chunk=chunk, score=score, rank=rank)
                for rank, (score, _, chunk) in enumerate(candidates[:k], start=1)]


@lru_cache
def get_index(include_superseded: bool = True, stemming: bool = False) -> PolicyIndex:
    """The index is built once per process (per option) from the files in data/policies."""
    chunks = load_chunks()
    if not include_superseded:
        chunks = [chunk for chunk in chunks if chunk.status != 'superseded']
    return PolicyIndex(chunks, stemming=stemming)
