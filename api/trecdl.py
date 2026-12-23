"""
MS MARCO v1 passages with the TREC Deep Learning 2019 and 2020 topics (splits dl19, dl20) for the runners: the engine
on the index in shards, the passages' texts. Built by api/msmarco_v1.py (outside the repository, in MSMARCO_V1);
topics and judgments in data/trecdl (api/prep_trecdl.py). The same functions as api/rag24.py, so the runners treat
both web collections alike; the engine's ids are the pids, so runs need no conversion.
"""
import hashlib
import os
import sys

import engine
from common import TRECDL_SPLITS
from msmarco_v1 import DATA, INDEX, MANIFEST, Passages


def is_trecdl(split):
    return split in TRECDL_SPLITS


def activate():
    """Points every engine call at the v1 index; refuses an unfinished build (no manifest)."""
    if not os.path.isfile(MANIFEST):
        sys.exit(f'{DATA} has no manifest.json: run python api/msmarco_v1.py prepare first.')
    engine.use_corpus(INDEX)


def corpus_fingerprint():
    with open(MANIFEST, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return {'corpus': 'MS MARCO v1 passages (api/msmarco_v1.py)', 'corpus_sha256': digest}


_passages = None


def store():
    global _passages
    if _passages is None:
        _passages = Passages(DATA)
    return _passages


def docid(engine_id):
    return str(engine_id)


class Documents:
    """{pid: passage text} for the agent, read on demand."""

    def __contains__(self, doc):
        return str(doc).isdigit() and int(doc) < len(store())

    def __getitem__(self, doc):
        if doc not in self:
            raise KeyError(doc)
        return store().get(int(doc))


def convert_run(path):
    """Nothing to convert: the engine's ids are the pids the judgments use."""
