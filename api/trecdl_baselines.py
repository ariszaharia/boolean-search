"""
The systems without an LLM on MS MARCO v1 passages with the TREC DL 2019 and 2020 topics (splits dl19, dl20). As
api/run_baselines.py for SciFact:

  B1      BM25 with Pyserini's default analyzer (Porter stemming, English stopwords removed), on Pyserini's prebuilt
          Lucene index of the same 8,841,823 passages (msmarco-v1-passage); the engine's words, k1 = 1.2, b = 0.75,
          as B2 (the only difference left is the analyzer, as on SciFact)
  B1-lit  a check, not a system: BM25 as Pyserini's published TREC DL baseline (raw query text, k1 = 0.9, b = 0.4)
  B2      BM25 exact match: the C++ engine on the v1 index in shards, (+ word1 word2 ...), k1 = 1.2, b = 0.75
  B3      dense retrieval, TAS-B (the model of SciFact's B3): the public run "DistilBERT KD TASB" of RanxHub
          (reproduced with Pyserini; msmarco-passage/trec-dl-2019 and -2020), decoded to TREC format in
          MSMARCO_V1_RUNS (api/trecdl_baselines.py does not download it)
  E0      the engine with (^ word1 word2 ...): an AND of exactly B2's words, BM25 ranked
Each run keeps the top K = 100.

Writes   results/runs/<system>_<split>.tsv  and  .json  (settings)

    python api/trecdl_baselines.py --system B1 --split dl19
"""
import argparse
import datetime
import hashlib
import os
import subprocess
import sys
from importlib.metadata import version

import engine
import trecdl
from common import B, K, K1, ROOT, RUNS, WORK, file_sha256, git_state, load_queries, queries_path, write_json

PREBUILT = 'msmarco-v1-passage'
K1_LIT, B_LIT = 0.9, 0.4
ENGINE_WORDS = 'engine words (lowercase, split on non-alphanumeric)'
RUNS_DIR = os.environ.get('MSMARCO_V1_RUNS', os.path.join(ROOT, '..', 'msmarco_data', 'trecdl', 'runs'))
TASB = {'dl19': 'tasb_dl2019.trec', 'dl20': 'tasb_dl2020.trec'}
TASB_SOURCE = 'https://ranxhub.s3.eu-central-1.amazonaws.com/msmarco-passage/trec-dl-{year}/ranxhub/distilbert-kd-tasb.rh'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_run(path, ranked):
    with open(path, 'w', encoding='utf-8', newline='\n') as out:
        for qid, items in ranked:
            for rank, (doc, score) in enumerate(items, start=1):
                out.write(f'{qid}\t{rank}\t{doc}\t{score:.9g}\n')


def run_b1(queries, out_path, k1, b, raw_text):
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher.from_prebuilt_index(PREBUILT)
    searcher.set_bm25(k1, b)
    write_run(out_path, [(qid, [(h.docid, h.score) for h in
                                searcher.search(text if raw_text else ' '.join(words), k=K)])
                         for qid, text, words in queries])
    return {'k1': k1, 'b': b, 'query_input': 'raw query text' if raw_text else ENGINE_WORDS,
            'analyzer': 'Pyserini default (Porter stemming, English stopwords removed)',
            'index': f'Pyserini prebuilt {PREBUILT}', 'pyserini_version': version('pyserini')}


def run_b2(queries, out_path, split):
    words_path = os.path.join(WORK, f'queries_words_{split}.tsv')
    os.makedirs(WORK, exist_ok=True)
    engine.write_query_file(words_path, [(qid, ' '.join(words)) for qid, _, words in queries])
    subprocess.run([engine.SEARCH_CLI, engine.active_corpus, words_path, out_path, str(K)], check=True)
    return {'k1': K1, 'b': B, 'query_input': ENGINE_WORDS, 'query': '(+ word1 word2 ...)',
            'analyzer': 'engine tokenizer (lowercase, split on non-alphanumeric; no stemming, no stopwords)',
            'engine_binary': os.path.relpath(engine.SEARCH_CLI, ROOT), **trecdl.corpus_fingerprint()}


def run_e0(queries, out_path, split):
    pairs = [(qid, '(^ ' + ' '.join(words) + ')') for qid, _, words in queries]
    settings = engine.run_system(pairs, out_path, split, 'E0')
    return {'k1': K1, 'b': B, 'query_input': ENGINE_WORDS, 'query': '(^ word1 word2 ...)', **settings,
            **trecdl.corpus_fingerprint()}


def run_b3(queries, out_path, split):
    path = os.path.join(RUNS_DIR, TASB[split])
    if not os.path.isfile(path):
        sys.exit(f'Missing {path} (the RanxHub TAS-B run, decoded to TREC format).')
    wanted = {qid for qid, _, _ in queries}
    ranked = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            qid, _, doc, rank, score, _ = line.split()
            if qid in wanted:
                ranked.setdefault(qid, []).append((int(rank), doc, float(score)))
    missing = wanted - set(ranked)
    if missing:
        sys.exit(f'{len(missing)} topics are not in {path}')
    write_run(out_path, [(qid, [(d, s) for _, d, s in sorted(ranked[qid])[:K]]) for qid, _, _ in queries])
    year = '2019' if split == 'dl19' else '2020'
    return {'description': 'dense retrieval, TAS-B (DistilBERT KD TASB), public RanxHub run reproduced with Pyserini',
            'source': TASB_SOURCE.format(year=year), 'decoded_sha256': sha256(path),
            'corpus': 'MS MARCO v1 passages (as indexed by whoever made the run)'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', required=True, choices=['B1', 'B1-lit', 'B2', 'B3', 'E0'])
    ap.add_argument('--split', required=True, choices=['dl19', 'dl20'])
    args = ap.parse_args()
    commit, dirty = git_state()
    queries = load_queries(args.split)
    os.makedirs(RUNS, exist_ok=True)
    out_path = os.path.join(RUNS, f'{args.system}_{args.split}.tsv')
    if args.system == 'B1':
        settings = run_b1(queries, out_path, K1, B, raw_text=False)
    elif args.system == 'B1-lit':
        settings = run_b1(queries, out_path, K1_LIT, B_LIT, raw_text=True)
    elif args.system == 'B3':
        settings = run_b3(queries, out_path, args.split)
    else:
        trecdl.activate()
        settings = (run_b2 if args.system == 'B2' else run_e0)(queries, out_path, args.split)
    write_json(os.path.join(RUNS, f'{args.system}_{args.split}.json'), {
        'system': args.system, 'split': args.split, 'n_queries': len(queries), 'k': K,
        'queries_sha256': file_sha256(queries_path(args.split)), **settings,
        'git_commit': commit, 'git_dirty': dirty, 'run_at': datetime.datetime.now().isoformat(timespec='seconds')})
    print(f'{args.system} on {args.split}: {len(queries)} topics -> {out_path}')


if __name__ == '__main__':
    main()
