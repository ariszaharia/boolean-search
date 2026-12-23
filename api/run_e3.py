"""
E3 = E1 ranked by SSR (hypotheses.md, Setting and H9): E1's Boolean queries, unchanged, run by the engine with
shortest substring ranking (C = 42, cpp/src/ssr_scorer.cpp) instead of BM25. Same sets, other order; no model call.

    venv\\Scripts\\python.exe api/run_e3.py --split test [--model deepseek-v4.1-flash]

Reads results/runs/E1_<split>_plans.jsonl; writes results/runs/E3_<split>.tsv (top 100), E3_<split>_sizes.tsv,
E3_<split>_failures.tsv and E3_<split>.json. With --model other than the confirmatory model (GPT-6 Luna), the files
carry the model's alias, as run_planner.py names them: E1-<model>_<split>_plans.jsonl -> E3-<model>_<split>.tsv.
"""
import argparse
import datetime
import json
import os

import engine
from collections_for import web_collection
from common import K, ROOT, RUNS, WORK, corpus_sha256, git_state, write_json
from run_planner import CONFIRMATORY_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['train', 'test', 'targeted', 'rag24-dev', 'rag24-test', 'dl19', 'dl20'])
    ap.add_argument('--model', default=CONFIRMATORY_MODEL, help='whose E1 queries (default: the confirmatory model)')
    args = ap.parse_args()
    web = web_collection(args.split)
    if web:
        web.activate()
    commit, dirty = git_state()
    tag = '' if args.model == CONFIRMATORY_MODEL else f'-{args.model}'
    plans = os.path.join(RUNS, f'E1{tag}_{args.split}_plans.jsonl')
    with open(plans, encoding='utf-8') as f:
        pairs = [(p['query_id'], ' '.join(p['query'].split())) for p in map(json.loads, f) if p.get('ok')]
    out = os.path.join(RUNS, f'E3{tag}_{args.split}.tsv')
    engine.run_to_files(pairs, out, os.path.join(WORK, f'boolean_queries_E3{tag}_{args.split}.tsv'), ranking='ssr')
    if web:
        web.convert_run(out)
        corpus = web.corpus_fingerprint()
    else:
        corpus = {'corpus_sha256': corpus_sha256()}
    write_json(os.path.splitext(out)[0] + '.json', {
        'system': 'E3', 'split': args.split, 'what': 'E1 queries ranked by SSR (C = 42)',
        'e1_plans': os.path.relpath(plans, ROOT), 'n_queries': len(pairs), 'k': K, 'ranking': 'ssr',
        **corpus, 'engine_binary': os.path.relpath(engine.BOOLEAN_CLI, ROOT),
        'git_commit': commit, 'git_dirty': dirty, 'run_at': datetime.datetime.now().isoformat(timespec='seconds')})
    print(f'E3{tag} on {args.split}: {len(pairs)} queries -> {out}')


if __name__ == '__main__':
    main()
