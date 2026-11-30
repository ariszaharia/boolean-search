"""
Writes the SciFact relevance judgments: data/scifact_qrels_<split>.tsv, one per line,
query_id <TAB> doc_id <TAB> score. The official BEIR splits: "train" is our dev set (prompt and relaxation
tuning), "test" is held out.

Run from the project folder:   venv\\Scripts\\python.exe api/prep_qrels.py
"""
import os

from datasets import load_dataset

from common import ROOT

DATA = os.path.join(ROOT, 'data')


def main():
    os.makedirs(DATA, exist_ok=True)
    for split in ('train', 'test'):
        rows = load_dataset("BeIR/scifact-qrels", split=split)
        path = os.path.join(DATA, f'scifact_qrels_{split}.tsv')
        with open(path, 'w', encoding='utf-8') as f:
            for row in rows:
                f.write(f"{row['query-id']}\t{row['corpus-id']}\t{row['score']}\n")
        n_queries = len({str(row['query-id']) for row in rows})
        print(f"{split}: {len(rows)} judgments for {n_queries} queries -> {path}")


if __name__ == '__main__':
    main()
