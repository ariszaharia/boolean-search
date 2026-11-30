"""
Writes the SciFact claims: data/scifact_queries_<split>.tsv, one per line, query_id <TAB> text, ids increasing.
A query belongs to a split if that split's qrels judge it (the same splits as api/prep_qrels.py). Greek letters
are written as their names, exactly as in the corpus (api/greek.py).

Run from the project folder:   venv\\Scripts\\python.exe api/prep_queries.py
"""
import os

from datasets import load_dataset

from common import ROOT
from greek import greek_to_names

DATA = os.path.join(ROOT, 'data')


def main():
    os.makedirs(DATA, exist_ok=True)
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    text_of = {str(q['_id']): greek_to_names(q['text'].replace('\t', ' ').replace('\n', ' ')) for q in queries}

    for split in ('train', 'test'):
        ids = {str(row['query-id']) for row in load_dataset("BeIR/scifact-qrels", split=split)}
        missing = sorted(ids - set(text_of))
        if missing:
            raise SystemExit(f"{split}: {len(missing)} judged queries have no text, e.g. {missing[:5]}")

        path = os.path.join(DATA, f'scifact_queries_{split}.tsv')
        with open(path, 'w', encoding='utf-8') as f:
            for query_id in sorted(ids, key=int):
                f.write(f"{query_id}\t{text_of[query_id]}\n")
        print(f"{split}: {len(ids)} queries -> {path}")


if __name__ == '__main__':
    main()
