"""
Topics and judgments of the TREC Deep Learning passage tasks of 2019 and 2020 (MS MARCO v1 passages, 8,841,823
passages) in the project's formats, in data/trecdl/:

    topics_dl19.tsv  qrels_dl19.tsv   43 topics (all of the 2019 test topics that were judged)
    topics_dl20.tsv  qrels_dl20.tsv   54 topics (the judged ones of the 200 released in 2020)
Topics:  query_id <TAB> text.   Qrels:  query_id <TAB> passage id <TAB> grade (0-3; NIST assessors). For binary
measures the track counts grade 2 and 3 as relevant.

Source files (downloaded 2026-12-22 from castorini/eval at commit 5b819c1a, the commit Anserini 2.3.0 reads):
topics.dl19-passage.txt, topics.dl20.txt, qrels.dl19-passage.txt, qrels.dl20-passage.txt, in
msmarco_data/trecdl next to the repository. The passages: msmarco_data/collection.tsv (collectionandqueries.tar.gz
of the MS MARCO passage ranking dataset).

    python api/prep_trecdl.py
"""
import os

from common import ROOT

SOURCE = os.environ.get('TRECDL', os.path.join(ROOT, '..', 'msmarco_data', 'trecdl'))
OUT = os.path.join(ROOT, 'data', 'trecdl')
FILES = {'dl19': ('topics.dl19-passage.txt', 'qrels.dl19-passage.txt', 43),
         'dl20': ('topics.dl20.txt', 'qrels.dl20-passage.txt', 54)}


def main():
    os.makedirs(OUT, exist_ok=True)
    for split, (topics_name, qrels_name, expected) in FILES.items():
        qrels = {}
        with open(os.path.join(SOURCE, qrels_name), encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if len(parts) == 4:
                    qrels.setdefault(parts[0], {})[parts[2]] = int(parts[3])
        with open(os.path.join(SOURCE, topics_name), encoding='utf-8') as f:
            topics = [line.rstrip('\r\n').split('\t', 1) for line in f if line.strip()]
        judged = [(q, text) for q, text in topics if q in qrels]
        assert len(judged) == len(qrels) == expected, (split, len(judged), len(qrels))
        with open(os.path.join(OUT, f'topics_{split}.tsv'), 'w', encoding='utf-8', newline='\n') as f:
            for q, text in judged:
                f.write(f'{q}\t{" ".join(text.split())}\n')
        n = 0
        with open(os.path.join(OUT, f'qrels_{split}.tsv'), 'w', encoding='utf-8', newline='\n') as f:
            for q, _ in judged:
                for doc, grade in sorted(qrels[q].items(), key=lambda x: int(x[0])):
                    f.write(f'{q}\t{doc}\t{grade}\n')
                    n += 1
        print(f'{split}: {len(judged)} topics, {n} judgments')


if __name__ == '__main__':
    main()
