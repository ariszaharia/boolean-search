"""
The systems without an LLM on MS MARCO V2.1 (TREC 2024 RAG topics; splits rag24-dev, rag24-test). As
api/run_baselines.py for SciFact, but B1 and B3 are public runs, since neither fits the laptop:

  B1  BM25 (Anserini-style: stemming, stopwords; title, headings, url and segment indexed): the public run
      bm25.top1000.rag24.test.jsonl of the LDI-lab/trec-rag-2024 dataset on Hugging Face
  B3  dense retrieval, RepLLaMA (Ma et al., SIGIR 2024; a LLaMA bi-encoder trained on MS MARCO): the public run
      repllama.top1000.rag24.test.jsonl of the same dataset. Its score field is named "bm25_score" there, but the
      values are dense similarities (about 0.9). The dataset has no card: how the runs were made is not documented.
  B2  BM25 exact match: the C++ engine on the index in shards, (+ word1 word2 ...), k1 = 1.2, b = 0.75
  E0  the engine with (^ word1 word2 ...): an AND of exactly B2's words, BM25 ranked
Both public files hold all 301 topics, so both splits come from them. Each run keeps the top K = 100.

Writes   results/runs/<system>_<split>.tsv  (V2.1 docids)  and  .json  (settings)

    python api/rag24_baselines.py --system B1 --split rag24-test
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

import engine
import rag24
from common import B, K, K1, ROOT, RUNS, WORK, file_sha256, git_state, load_queries, queries_path, write_json
from msmarco_v21 import DATA

PUBLIC = {
    'B1': ('bm25.top1000.rag24.test.jsonl', 'BM25, public run (LDI-lab/trec-rag-2024, Hugging Face)'),
    'B3': ('repllama.top1000.rag24.test.jsonl', 'dense retrieval, RepLLaMA, public run (LDI-lab/trec-rag-2024)'),
}
SOURCE = 'https://huggingface.co/datasets/LDI-lab/trec-rag-2024/resolve/main/'
ENGINE_WORDS = 'engine words (lowercase, split on non-alphanumeric)'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_public(system, queries, out_path):
    name, description = PUBLIC[system]
    path = os.path.join(DATA, 'runs', name)
    if not os.path.isfile(path):
        sys.exit(f'Missing {path}. Download it from {SOURCE}{name}')
    wanted = {qid for qid, _, _ in queries}
    ranked = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            if record['qid'] in wanted:
                items = sorted(record['top1000'], key=lambda x: x['rank'])[:K]
                ranked[record['qid']] = [(x['docid'], x['bm25_score']) for x in items]
    missing = wanted - set(ranked)
    if missing:
        sys.exit(f'{len(missing)} topics are not in {name}')
    with open(out_path, 'w', encoding='utf-8', newline='\n') as out:
        for qid, _, _ in queries:
            for rank, (doc, score) in enumerate(ranked[qid], start=1):
                out.write(f'{qid}\t{rank}\t{doc}\t{score:.9g}\n')
    return {'description': description, 'source': SOURCE + name, 'source_sha256': sha256(path),
            'corpus': 'MS MARCO V2.1 segmented (as indexed by whoever made the run)'}


def run_b2(queries, out_path, split):
    words_path = os.path.join(WORK, f'queries_words_{split}.tsv')
    os.makedirs(WORK, exist_ok=True)
    engine.write_query_file(words_path, [(qid, ' '.join(words)) for qid, _, words in queries])
    subprocess.run([engine.SEARCH_CLI, engine.active_corpus, words_path, out_path, str(K)], check=True)
    rag24.convert_run(out_path)
    return {'k1': K1, 'b': B, 'query_input': ENGINE_WORDS, 'query': '(+ word1 word2 ...)',
            'analyzer': 'engine tokenizer (lowercase, split on non-alphanumeric; no stemming, no stopwords)',
            'engine_binary': os.path.relpath(engine.SEARCH_CLI, ROOT), **rag24.corpus_fingerprint()}


def run_e0(queries, out_path, split):
    pairs = [(qid, '(^ ' + ' '.join(words) + ')') for qid, _, words in queries]
    settings = engine.run_system(pairs, out_path, split, 'E0')
    rag24.convert_run(out_path)
    return {'k1': K1, 'b': B, 'query_input': ENGINE_WORDS, 'query': '(^ word1 word2 ...)', **settings,
            **rag24.corpus_fingerprint()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', required=True, choices=['B1', 'B2', 'B3', 'E0'])
    ap.add_argument('--split', required=True, choices=['rag24-dev', 'rag24-test'])
    args = ap.parse_args()
    commit, dirty = git_state()
    queries = load_queries(args.split)
    os.makedirs(RUNS, exist_ok=True)
    out_path = os.path.join(RUNS, f'{args.system}_{args.split}.tsv')
    if args.system in PUBLIC:
        settings = run_public(args.system, queries, out_path)
    else:
        rag24.activate()
        settings = run_b2(queries, out_path, args.split) if args.system == 'B2' else run_e0(queries, out_path,
                                                                                             args.split)
    write_json(os.path.join(RUNS, f'{args.system}_{args.split}.json'), {
        'system': args.system, 'split': args.split, 'n_queries': len(queries), 'k': K,
        'queries_sha256': file_sha256(queries_path(args.split)), **settings,
        'git_commit': commit, 'git_dirty': dirty, 'run_at': datetime.datetime.now().isoformat(timespec='seconds')})
    print(f'{args.system} on {args.split}: {len(queries)} topics -> {out_path}')


if __name__ == '__main__':
    main()
