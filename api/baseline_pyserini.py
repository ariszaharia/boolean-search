"""
Pyserini side of the engine comparison of Phase 0 (thresholds: results/pyserini_thresholds.md), done on 2026-10-15.

What it does
  1. Builds a Lucene index from data/scifact.tsv with stemming OFF and stopwords KEPT
     (the prebuilt BEIR index is stemmed, so it cannot be compared with the exact-match engine).
  2. Loads the SciFact test queries and turns each into a list of lowercase words.
  3. Runs BM25 (k1 = 1.2, b = 0.75) and keeps the top 100 documents per query.

Writes
  results/queries_words.tsv    query_id <TAB> words      (the C++ engine reads this file too)
  results/pyserini_top100.tsv  query_id <TAB> rank <TAB> doc_id <TAB> score

Run from the project folder:   python api/baseline_pyserini.py
Needs Java 21, `pip install pyserini`. The shared helpers it uses now live in api/common.py; the names below are
kept so that the scripts that built the targeted set (api/targeted*.py) still import them from here.
"""
import os
import sys

from common import B, CORPUS, K, K1, RESULTS, WORK, build_lucene_index, words_of
from common import ROOT  # noqa: F401  (imported from here by api/targeted.py)

INDEX_DIR = os.path.join(WORK, 'lucene_index')   # unstemmed, stopwords kept
OUT_QUERIES = os.path.join(RESULTS, 'queries_words.tsv')
OUT_RUN = os.path.join(RESULTS, 'pyserini_top100.tsv')


def load_queries():
    """SciFact test queries as {query_id: text}. Expected: 300."""
    try:
        from pyserini.search import get_topics
        topics = get_topics('beir-v1.0.0-scifact-test')
        return {str(qid): t['title'] for qid, t in topics.items()}
    except Exception as e:  # noqa: BLE001
        print(f'Could not load the topics from Pyserini ({e}). Trying Hugging Face instead.')
    from datasets import load_dataset
    queries = load_dataset('BeIR/scifact', 'queries', split='queries')
    qrels = load_dataset('BeIR/scifact-qrels', split='test')
    test_ids = {str(r['query-id']) for r in qrels}
    return {str(q['_id']): q['text'] for q in queries if str(q['_id']) in test_ids}


def main():
    if not os.path.isfile(CORPUS):
        sys.exit(f'Missing {CORPUS}. Run python api/prep_scifact.py first.')
    os.makedirs(RESULTS, exist_ok=True)
    build_lucene_index(INDEX_DIR, ['-stemmer', 'none', '-keepStopwords'])

    from pyserini.analysis import Analyzer, get_lucene_analyzer
    from pyserini.search.lucene import LuceneSearcher

    analyzer = get_lucene_analyzer(stemming=False, stopwords=False)
    # Safety check: refuse to continue if the analyzer stems or removes stopwords,
    # because the comparison would then be meaningless.
    sample = "The T-cell's responses of 3.14 cells"
    tokens = Analyzer(analyzer).analyze(sample)
    print(f'Query analyzer turns  {sample!r}  into  {tokens}')
    if 'the' not in tokens or 'responses' not in tokens:
        sys.exit('The analyzer removes stopwords or stems words. Stopping.')

    searcher = LuceneSearcher(INDEX_DIR)
    searcher.set_analyzer(analyzer)
    searcher.set_bm25(K1, B)
    queries = load_queries()
    print(f'Loaded {len(queries)} queries (expected 300)')

    n_written = 0
    with open(OUT_QUERIES, 'w', encoding='utf-8') as fq, open(OUT_RUN, 'w', encoding='utf-8') as fr:
        for qid in sorted(queries, key=lambda x: int(x) if x.isdigit() else x):
            words = words_of(queries[qid])
            if not words:
                continue
            fq.write(f"{qid}\t{' '.join(words)}\n")
            for rank, hit in enumerate(searcher.search(' '.join(words), k=K), start=1):
                fr.write(f'{qid}\t{rank}\t{hit.docid}\t{hit.score:.9g}\n')
            n_written += 1
    print(f'Ran {n_written} queries.\nWrote {OUT_QUERIES}\nWrote {OUT_RUN}')
    print('Next:  compile cpp/src/search_cli.cpp, run it, then python api/compare_runs.py')


if __name__ == '__main__':
    main()
