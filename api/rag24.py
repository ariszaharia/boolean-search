"""
MS MARCO V2.1 (TREC 2024 RAG topics, splits rag24-dev and rag24-test) for the runners: the engine on the index in
shards, the segments' texts, and engine ids <-> V2.1 docids. Built by api/msmarco_v21.py (outside the repository, in
MSMARCO_V21); topics and judgments in data/rag24 (api/prep_rag24.py).

The engine numbers the segments 0, 1, 2, ... in the order of the tar. Runs are written with the V2.1 docids
(msmarco_v2.1_doc_<file>_<offset>#<segment>_<offset>), which is what the judgments use.
"""
import hashlib
import os
import sys

import engine
from common import RAG24_SPLITS
from msmarco_v21 import DATA, TextStore

INDEX = os.environ.get('MSMARCO_V21_INDEX', os.path.join(DATA, 'index'))
TEXTS = os.path.join(DATA, 'texts')
MANIFEST = os.path.join(DATA, 'manifest.json')


def is_rag24(split):
    return split in RAG24_SPLITS


def activate():
    """Points every engine call at the V2.1 index. Refuses an unfinished build (no manifest) unless
    MSMARCO_V21_INDEX names an index on purpose (tests on part of it)."""
    if not os.path.isdir(INDEX):
        sys.exit(f'Missing {INDEX}. Run python api/msmarco_v21.py prepare first.')
    if 'MSMARCO_V21_INDEX' not in os.environ and not os.path.isfile(MANIFEST):
        sys.exit(f'{DATA} has no manifest.json: the build has not finished (python api/msmarco_v21.py prepare).')
    engine.use_corpus(INDEX)


def corpus_fingerprint():
    """What identifies the corpus in a run record: the build's manifest (segments, files, settings)."""
    if not os.path.isfile(MANIFEST):
        return {'corpus': 'MS MARCO V2.1 segmented (unfinished build)', 'corpus_sha256': None}
    with open(MANIFEST, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return {'corpus': 'MS MARCO V2.1 segmented, title + segment (api/msmarco_v21.py)', 'corpus_sha256': digest}


_store = None


def store():
    global _store
    if _store is None:
        _store = TextStore(TEXTS)
    return _store


def docid(engine_id):
    return store().get(int(engine_id))['docid']


class Documents:
    """{engine id: text} for the agent, read on demand (the 113.5 million texts are not loaded): title and segment,
    the text the engine indexes."""

    def __contains__(self, doc):
        return str(doc).isdigit() and int(doc) < len(store()) and self._get(doc) is not None

    def __getitem__(self, doc):
        record = self._get(doc)
        if record is None:
            raise KeyError(doc)
        return f'{record["title"]} {record["segment"]}'.strip()

    @staticmethod
    def _get(doc):
        try:
            return store().get(int(doc))
        except (IndexError, ValueError):
            return None


def convert_run(path):
    """Rewrites a run file written with engine ids (query_id, rank, id, score) with V2.1 docids instead."""
    with open(path, encoding='utf-8') as f:
        rows = [line.rstrip('\n').split('\t') for line in f if line.strip()]
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for qid, rank, doc, score in rows:
            f.write(f'{qid}\t{rank}\t{docid(doc)}\t{score}\n')
