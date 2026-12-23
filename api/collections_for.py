"""
Which web collection a split runs on: api/rag24.py (MS MARCO V2.1, rag24-dev, rag24-test), api/trecdl.py (MS MARCO v1,
dl19, dl20), or None for SciFact (the engine's default corpus, data/scifact.tsv). Both modules offer the same functions:
activate(), convert_run(path), corpus_fingerprint(), docid(engine_id), Documents().
"""
import rag24
import trecdl

WEB_SPLITS = ('rag24-dev', 'rag24-test', 'dl19', 'dl20')


def web_collection(split):
    if rag24.is_rag24(split):
        return rag24
    if trecdl.is_trecdl(split):
        return trecdl
    return None
