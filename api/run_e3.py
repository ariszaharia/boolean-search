"""
E3 = E1 ranked by SSR (hypotheses.md, Setting and H9): E1's Boolean queries, unchanged, run by the engine with
shortest substring ranking (C = 42, cpp/src/ssr_scorer.cpp) instead of BM25. Same sets, other order; no model call.

    venv\\Scripts\\python.exe api/run_e3.py --split test

Reads results/runs/E1_<split>_plans.jsonl; writes results/runs/E3_<split>.tsv (top 100), E3_<split>_sizes.tsv,
E3_<split>_failures.tsv and E3_<split>.json.
"""
import argparse
import datetime
import json
import os

import engine
from common import K, ROOT, RUNS, WORK, corpus_sha256, git_state, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['train', 'test', 'targeted'])
    args = ap.parse_args()
    commit, dirty = git_state()
    plans = os.path.join(RUNS, f'E1_{args.split}_plans.jsonl')
    with open(plans, encoding='utf-8') as f:
        pairs = [(p['query_id'], ' '.join(p['query'].split())) for p in map(json.loads, f) if p.get('ok')]
    out = os.path.join(RUNS, f'E3_{args.split}.tsv')
    engine.run_to_files(pairs, out, os.path.join(WORK, f'boolean_queries_E3_{args.split}.tsv'), ranking='ssr')
    write_json(os.path.splitext(out)[0] + '.json', {
        'system': 'E3', 'split': args.split, 'what': 'E1 queries ranked by SSR (C = 42)',
        'e1_plans': os.path.relpath(plans, ROOT), 'n_queries': len(pairs), 'k': K, 'ranking': 'ssr',
        'corpus_sha256': corpus_sha256(), 'engine_binary': os.path.relpath(engine.BOOLEAN_CLI, ROOT),
        'git_commit': commit, 'git_dirty': dirty, 'run_at': datetime.datetime.now().isoformat(timespec='seconds')})
    print(f'E3 on {args.split}: {len(pairs)} queries -> {out}')


if __name__ == '__main__':
    main()
