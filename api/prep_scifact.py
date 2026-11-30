"""
Writes the SciFact corpus as data/scifact.tsv: one document per line, doc_id <TAB> title and abstract.
Documents are in increasing numeric id order (the C++ engine needs it), and Greek letters are written as their
names (TNF-α -> TNF-alpha, see api/greek.py).

Run from the project folder:   venv\\Scripts\\python.exe api/prep_scifact.py
"""
import os

from datasets import load_dataset

from common import CORPUS
from greek import greek_to_names

EXPECTED_DOCUMENTS = 5183


def one_line(text):
    return text.replace('\t', ' ').replace('\n', ' ')


def main():
    os.makedirs(os.path.dirname(CORPUS), exist_ok=True)
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    docs = sorted(corpus, key=lambda d: int(d['_id']))

    with open(CORPUS, 'w', encoding='utf-8') as f:
        for doc in docs:
            text = greek_to_names(one_line(f"{doc['title']} {doc['text']}"))
            f.write(f"{doc['_id']}\t{text}\n")

    print(f"Exported {len(docs)} documents to {CORPUS}")
    if len(docs) != EXPECTED_DOCUMENTS:
        print(f"WARNING: SciFact should have {EXPECTED_DOCUMENTS} documents.")


if __name__ == '__main__':
    main()
