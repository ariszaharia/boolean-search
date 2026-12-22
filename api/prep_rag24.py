"""
Topics and judgments of the TREC 2024 RAG track (MS MARCO V2.1 segmented) in the project's formats, in data/rag24/:

    topics_test.tsv  qrels_test.tsv   the 86 topics of Clarke & Smucker (arXiv 2607.11362): the topics with manual
                                      (NIST) judgments, without the 3 whose NIST judgments have no relevant segment
                                      (89 - 3 = 86, the paper's count; the paper gives no list). Judgments: UMBRELA,
                                      as in the paper ("we ... use UMBRELA judgments in all cases").
    topics_dev.tsv   qrels_dev.tsv    the other 215 topics, with their UMBRELA judgments: for developing prompts,
                                      never for the confirmatory tests.
Topics:  query_id <TAB> text.   Qrels:  query_id <TAB> docid <TAB> grade (0-3), as data/scifact_qrels_*.tsv.

Source files (downloaded 2026-12-22 from castorini/eval at commit 5b819c1a, the commit Anserini 2.3.0 reads):
topics.rag24.test.txt, qrels.rag24.test.txt (NIST), qrels.rag24.test-umbrela-all.txt (UMBRELA), in
<MSMARCO_V21>/topics (api/msmarco_v21.py).

    python api/prep_rag24.py
"""
import os

from common import ROOT
from msmarco_v21 import TOPICS

OUT = os.path.join(ROOT, 'data', 'rag24')


def read_qrels(path):
    qrels = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                qrels.setdefault(parts[0], {})[parts[2]] = int(parts[3])
    return qrels


def main():
    with open(os.path.join(TOPICS, 'topics.rag24.test.txt'), encoding='utf-8') as f:
        topics = [line.rstrip('\r\n').split('\t', 1) for line in f if line.strip()]
    nist = read_qrels(os.path.join(TOPICS, 'qrels.rag24.test.txt'))
    umbrela = read_qrels(os.path.join(TOPICS, 'qrels.rag24.test-umbrela-all.txt'))
    test_ids = {q for q, docs in nist.items() if any(g > 0 for g in docs.values())}
    assert len(nist) == 89 and len(test_ids) == 86, (len(nist), len(test_ids))
    assert len(topics) == 301 and all(q in umbrela for q, _ in topics)

    os.makedirs(OUT, exist_ok=True)
    for split, keep in (('test', lambda q: q in test_ids), ('dev', lambda q: q not in test_ids)):
        chosen = [(q, text) for q, text in topics if keep(q)]
        with open(os.path.join(OUT, f'topics_{split}.tsv'), 'w', encoding='utf-8', newline='\n') as f:
            for q, text in chosen:
                f.write(f'{q}\t{" ".join(text.split())}\n')
        n = 0
        with open(os.path.join(OUT, f'qrels_{split}.tsv'), 'w', encoding='utf-8', newline='\n') as f:
            for q, _ in chosen:
                for docid, grade in sorted(umbrela[q].items()):
                    f.write(f'{q}\t{docid}\t{grade}\n')
                    n += 1
        print(f'{split}: {len(chosen)} topics, {n} judgments')


if __name__ == '__main__':
    main()
