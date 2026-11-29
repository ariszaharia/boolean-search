"""
Runs the systems without an LLM on one split and writes their run files.

  B1      BM25 with Pyserini's default analyzer (Porter stemming, English stopwords removed)
  B2      BM25 exact match: the C++ engine with (+ word1 word2 ...)
  B3      dense retrieval: TAS-B (sentence-transformers/msmarco-distilbert-base-tas-b, pinned revision), exact
          dot-product search over all documents
  E0      the engine with (^ word1 word2 ...): an AND of exactly B2's words, BM25 ranked; no LLM. Also writes
          E0_<split>_sizes.tsv and E0_<split>_failures.tsv
  B1-lit  a check, not a system: B1 set up like Pyserini's published BEIR baseline, to show that the setup
          reproduces the published BM25 number for SciFact. Not part of any hypothesis.

B1 and B2 get exactly the same words for each query (lowercase, split on every non-alphanumeric character, as the
C++ tokenizer does), the same documents (data/scifact.tsv) and the same BM25 parameters (k1 = 1.2, b = 0.75). The
only difference left is the analyzer: B1 stems and drops stopwords, B2 does neither. B1-lit differs from B1 in the
two ways the published baseline does: k1 = 0.9, b = 0.4, and the raw query text goes to Lucene's analyzer (so, for
example, 0.05 stays one token). B3 gets the raw query text and the same documents; its document embeddings are
computed once per model revision and corpus version and cached in results/work/.

Writes   results/runs/<system>_<split>.tsv    query_id <TAB> rank <TAB> doc_id <TAB> score
         results/runs/<system>_<split>.json   the settings of the run (for the thesis and for reruns)

    venv\\Scripts\\python.exe api/run_baselines.py --system B1 --split train
--split targeted runs on the frozen targeted set (data/targeted/queries.tsv): every system gets the query text as
written there, constraint sentence included (B1 and B2 its words, B3 the text).
Commit first: the .json records the git commit, and git_dirty = true if tracked files had uncommitted changes.
"""
import argparse
import datetime
import os
import subprocess
import sys
from importlib.metadata import version

import engine
from common import (B, CORPUS, INDEX_DEFAULT, K, K1, ROOT, RUNS, WORK, bm25_searcher, corpus_sha256, file_sha256,
                    git_state, load_documents, load_queries, queries_path, write_json)

K1_LIT, B_LIT = 0.9, 0.4   # Pyserini's BM25 setting for its BEIR baselines
ENGINE_WORDS = 'engine words (lowercase, split on non-alphanumeric)'

# TAS-B (Hofstätter et al., SIGIR 2021): the standard dense baseline of BEIR. CLS pooling and 512 tokens from the
# model's sentence-transformers config; trained for dot-product scoring, so the vectors are not normalized.
DENSE_MODEL = 'sentence-transformers/msmarco-distilbert-base-tas-b'
DENSE_REVISION = 'b12d9352e776979147078a8975a4885042984fd1'   # Hugging Face commit, pinned 2026-11-14
DENSE_QUERY_PREFIX = ''   # TAS-B uses no prefix
DENSE_MAX_TOKENS = 512
DENSE_BATCH = 32


def write_run(path, ranked):
    """ranked: [(query_id, [(doc_id, score)])] in order -> the run file."""
    with open(path, 'w', encoding='utf-8') as out:
        for qid, items in ranked:
            for rank, (doc, score) in enumerate(items, start=1):
                out.write(f'{qid}\t{rank}\t{doc}\t{score:.9g}\n')


def run_b1(queries, out_path, k1, b, raw_text):
    """B1 (raw_text False: the engine's words) and B1-lit (raw_text True: the query as written)."""
    searcher = bm25_searcher(k1, b)
    from pyserini.analysis import Analyzer, get_lucene_analyzer
    # Safety check: B1 must stem and drop stopwords, otherwise it is the same system as B2.
    sample = 'The cells responses'
    tokens = Analyzer(get_lucene_analyzer()).analyze(sample)
    print(f'Default analyzer turns  {sample!r}  into  {tokens}')
    if 'the' in tokens or 'cells' in tokens:
        sys.exit('The default analyzer does not stem or does not remove stopwords. Stopping.')
    write_run(out_path, [(qid, [(h.docid, h.score) for h in searcher.search(text if raw_text else ' '.join(words), k=K)])
                         for qid, text, words in queries])
    return {'k1': k1, 'b': b, 'query_input': 'raw query text' if raw_text else ENGINE_WORDS,
            'analyzer': 'Pyserini default (Porter stemming, English stopwords removed)',
            'index': os.path.relpath(INDEX_DEFAULT, ROOT), 'pyserini_version': version('pyserini')}


def run_b2(queries, out_path, split):
    if not os.path.isfile(engine.SEARCH_CLI):
        sys.exit(f'Missing {engine.SEARCH_CLI}. Build the engine first (cmake, see PROGRESS.md).')
    words_path = os.path.join(WORK, f'queries_words_{split}.tsv')
    os.makedirs(WORK, exist_ok=True)
    engine.write_query_file(words_path, [(qid, ' '.join(words)) for qid, _, words in queries])
    # search_cli runs (+ word1 word2 ...) with k1 = 1.2, b = 0.75 (fixed in search_cli.cpp).
    subprocess.run([engine.SEARCH_CLI, CORPUS, words_path, out_path, str(K)], check=True)
    return {'k1': K1, 'b': B, 'query_input': ENGINE_WORDS,
            'analyzer': 'engine tokenizer (lowercase, split on non-alphanumeric; no stemming, no stopwords)',
            'query': '(+ word1 word2 ...)', 'engine_binary': os.path.relpath(engine.SEARCH_CLI, ROOT)}


def run_e0(queries, out_path, split):
    """E0 (hypotheses.md, clarification of 2026-10-27): an AND of exactly the words B2 uses, BM25 ranked."""
    pairs = [(qid, '(^ ' + ' '.join(words) + ')') for qid, _, words in queries]
    return {'k1': K1, 'b': B, 'query_input': ENGINE_WORDS, 'query': '(^ word1 word2 ...)',
            **engine.run_system(pairs, out_path, split, 'E0')}


def encode(texts, tokenizer, model):
    """CLS embeddings (not normalized: TAS-B scores by dot product), one row per text."""
    import numpy as np
    import torch
    rows = []
    with torch.no_grad():
        for start in range(0, len(texts), DENSE_BATCH):
            batch = tokenizer(texts[start:start + DENSE_BATCH], padding=True, truncation=True,
                              max_length=DENSE_MAX_TOKENS, return_tensors='pt')
            rows.append(model(**batch).last_hidden_state[:, 0].numpy())
            if len(texts) > 1000 and (start // DENSE_BATCH) % 20 == 0:
                print(f'  encoded {start + len(rows[-1])} / {len(texts)}', flush=True)
    return np.concatenate(rows).astype(np.float32)


def run_b3(queries, out_path):
    import numpy as np
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(DENSE_MODEL, revision=DENSE_REVISION)
    model = AutoModel.from_pretrained(DENSE_MODEL, revision=DENSE_REVISION).eval()
    documents = load_documents()
    doc_ids, doc_texts = list(documents), list(documents.values())
    # One cache file per model revision and corpus version: after the corpus changes (for example D7, Greek
    # letters -> names), the ids stay the same but the texts do not, so the ids alone cannot tell.
    cache = os.path.join(WORK, f'b3_docs_{DENSE_REVISION[:12]}_{corpus_sha256()[:12]}.npz')
    if os.path.isfile(cache) and list(np.load(cache)['ids']) == doc_ids:
        print(f'Reusing document embeddings from {cache} (delete it to recompute)')
        docs = np.load(cache)['emb']
    else:
        print(f'Encoding {len(doc_ids)} documents (once; CPU takes several minutes)')
        docs = encode(doc_texts, tokenizer, model)
        os.makedirs(WORK, exist_ok=True)
        np.savez(cache, ids=np.array(doc_ids), emb=docs)
    scores = encode([DENSE_QUERY_PREFIX + text for _, text, _ in queries], tokenizer, model) @ docs.T
    # Stable sort on the negated score: equal scores keep file order (increasing doc id).
    write_run(out_path, [(qid, [(doc_ids[j], row[j]) for j in np.argsort(-row, kind='stable')[:K]])
                         for (qid, _, _), row in zip(queries, scores)])
    return {'model': DENSE_MODEL, 'revision': DENSE_REVISION, 'query_prefix': DENSE_QUERY_PREFIX,
            'query_input': 'raw query text, no prefix', 'pooling': 'CLS, not normalized',
            'similarity': 'dot product, exact search over all documents', 'max_tokens': DENSE_MAX_TOKENS,
            'documents_truncated': sum(len(tokenizer(t)['input_ids']) > DENSE_MAX_TOKENS for t in doc_texts),
            'transformers_version': version('transformers'), 'torch_version': version('torch')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', required=True, choices=['B1', 'B2', 'B3', 'E0', 'B1-lit'])
    ap.add_argument('--split', required=True, choices=['train', 'test', 'targeted'])
    ap.add_argument('--limit', type=int, help='only the first N queries (for a quick check)')
    ap.add_argument('--out-dir', default=RUNS)
    args = ap.parse_args()
    if not os.path.isfile(CORPUS):
        sys.exit(f'Missing {CORPUS}. Run api/prep_scifact.py first.')
    # Checked before the run, because writing the run file itself changes a tracked file.
    commit, dirty = git_state()
    queries = load_queries(args.split, args.limit)
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f'{args.system}_{args.split}.tsv')

    if args.system == 'B1':
        settings = run_b1(queries, out_path, K1, B, raw_text=False)
    elif args.system == 'B1-lit':
        settings = run_b1(queries, out_path, K1_LIT, B_LIT, raw_text=True)
    elif args.system == 'B2':
        settings = run_b2(queries, out_path, args.split)
    elif args.system == 'B3':
        settings = run_b3(queries, out_path)
    else:
        settings = run_e0(queries, out_path, args.split)
    write_json(os.path.splitext(out_path)[0] + '.json', {
        'system': args.system, 'split': args.split, 'n_queries': len(queries), 'limit': args.limit,
        'k': K, 'corpus': 'data/scifact.tsv', 'corpus_sha256': corpus_sha256(),
        'queries_sha256': file_sha256(queries_path(args.split)), **settings,
        'git_commit': commit, 'git_dirty': dirty, 'run_at': datetime.datetime.now().isoformat(timespec='seconds')})
    print(f'{args.system} on {args.split}: {len(queries)} queries -> {out_path}')
    print(f'Score it with:  venv\\Scripts\\python.exe -m harness.evaluate --run {out_path} --split {args.split}')


if __name__ == '__main__':
    main()
