"""
Runs E4, the search agent (api/agent.py), on one split, and writes one run per call budget.

    results/<runs or dev>/E4-b<B>-<model>_<split>.tsv        the ranked graded documents within a budget of B calls
    results/<runs or dev>/E4-<model>_<split>_sessions.jsonl  every request: all steps (answer, action, observation),
                                                             the grades and why the search stopped
    results/<runs or dev>/E4-<model>_<split>.json            settings, calls, cost, git commit

Development: --sample N --part a|b|c, as in run_planner.py (train claims only, results/dev/), with one line per
run in results/agent_dev_log.tsv.
MS MARCO V2.1 (--split rag24-dev or rag24-test): the web prompt (agent.py), the engine on the index in shards, the
segments' texts from the text store, runs written with V2.1 docids (api/rag24.py); development on rag24-dev only.
MS MARCO v1 with TREC DL 2019/2020 (--split dl19 or dl20): the same web prompt, the v1 index and passages
(api/trecdl.py).

    venv\\Scripts\\python.exe api/run_agent.py --split targeted --model gpt-6-luna
"""
import argparse
import collections
import datetime
import json
import os
import sys

from collections_for import web_collection
from agent import (AGENT_PROMPTS, ANSWER_TOKENS, MAX_JUDGED, RANKING, SHOW_N, SNIPPET_WORDS, prompt_sha256, ranking,
                   search_agent)
from common import RESULTS, ROOT, corpus_sha256, file_sha256, git_state, load_queries, queries_path, write_json
from dev_sample import SAMPLE_SEED, dev_sample
from llm import LLM, MODELS


def write_runs(sessions, queries, budgets, out_dir, model, split):
    """One run file per budget: the documents graded within that many calls, by grade, then by discovery order
    (MS MARCO: with V2.1 docids)."""
    web = web_collection(split)
    name = web.docid if web else str
    paths = {}
    for b in budgets:
        paths[b] = os.path.join(out_dir, f'E4-b{b}-{model}_{split}.tsv')
        with open(paths[b], 'w', encoding='utf-8') as f:
            for qid, _, _ in queries:
                ranked = ranking(sessions[qid], b)
                for rank, (doc, grade) in enumerate(ranked, start=1):
                    f.write(f'{qid}\t{rank}\t{name(doc)}\t{len(ranked) - rank + 1 + 1000 * grade}\n')
    return paths


def write_sessions(path, sessions, queries):
    with open(path, 'w', encoding='utf-8') as f:
        for qid, text, _ in queries:
            s = sessions[qid]
            f.write(json.dumps({'query_id': qid, 'request': text, 'calls': s.calls, 'stop_reason': s.stop_reason,
                                'searches': [{k: v for k, v in x.items() if k != 'docs'} for x in s.searches],
                                'judged': s.judged, 'steps': s.steps}, ensure_ascii=False) + '\n')


def log_dev(args, meta, sessions, queries, budgets):
    """Development: how often a relevant document is in the top 10 per budget, and one line in the agent's log."""
    sys.path.insert(0, ROOT)
    from harness.data import load_qrels
    web = web_collection(args.split)
    if web:   # a passage of grade 2 or 3 (of 0-3)
        good = {q: {d for d, g in docs.items() if g >= 2} for q, docs in load_qrels(args.split).items()}
        relevant = lambda qid, doc: web.docid(doc) in good.get(qid, set())
    else:
        qrels = load_qrels('train')
        relevant = lambda qid, doc: doc in qrels.get(qid, {})
    found = {}
    for b in budgets:
        found[b] = sum(1 for qid, _, _ in queries
                       if any(relevant(qid, doc) for doc, _ in ranking(sessions[qid], b)[:10]))
        print(f'  budget {b:2d}: a relevant document in the top 10 for {found[b]} / {len(queries)}')
    searches = [x for s in sessions.values() for x in s.searches]
    row = {'time': meta['run_at'], 'model': args.model, 'prompt_sha256': meta['prompt_sha256'][:16],
           'part': args.part,
           'n': len(queries), 'show_n': SHOW_N, 'budget': args.budget,
           'found_top10_by_budget': ' '.join(f'b{b}={found[b]}' for b in budgets),
           'calls_mean': f'{meta["calls_per_request_mean"]:.1f}',
           'searches': len(searches), 'empty_searches': sum(1 for x in searches if x['size'] == 0),
           'graded_per_request': f'{sum(len(s.judged) for s in sessions.values()) / len(queries):.1f}',
           'cost_usd': meta['cost_usd'], 'note': args.note or ''}
    log = os.path.join(RESULTS, 'agent_dev_log.tsv')
    new = not os.path.isfile(log)
    with open(log, 'a', encoding='utf-8', newline='\n') as f:
        if new:
            f.write('\t'.join(row) + '\n')
        f.write('\t'.join(str(v) for v in row.values()) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=['train', 'test', 'targeted', 'rag24-dev', 'rag24-test', 'dl19', 'dl20'])
    ap.add_argument('--model', default='gpt-6-sol', choices=sorted(MODELS))
    # Defaults = hypotheses.md, clarification of 2026-11-24 (E4): at most 10 calls; budgets 3, 5 and 10 reported.
    ap.add_argument('--budget', type=int, default=10, help='model calls per request (the largest budget)')
    ap.add_argument('--report', default='3,5,10', help='budgets to write runs for (each at most --budget)')
    ap.add_argument('--note', help='development: what this version changes (goes into results/agent_dev_log.tsv)')
    ap.add_argument('--sample', type=int, help='development: N train claims (not targeted, not examples)')
    ap.add_argument('--part', choices=['a', 'b', 'c'], default='a')
    ap.add_argument('--max-cost', type=float, help='paid models: dollars this run may spend')
    ap.add_argument('--max-judged', type=int, default=MAX_JUDGED,
                    help=f'graded documents per request before the search stops (default {MAX_JUDGED}; Vole: 50)')
    ap.add_argument('--prompt', choices=sorted(AGENT_PROMPTS), help='default: web for MS MARCO, scifact for SciFact')
    ap.add_argument('--tag', help='appended to the model name in the file names (a variant of the agent)')
    args = ap.parse_args()
    if args.sample and args.split not in ('train', 'rag24-dev'):
        raise SystemExit('--sample is for development, on train (SciFact) or rag24-dev (MS MARCO) only.')
    web = web_collection(args.split)
    prompt = AGENT_PROMPTS[args.prompt or ('web' if web else 'scifact')]
    label = args.model + (f'-{args.tag}' if args.tag else '')   # in the file names
    if web:
        web.activate()
    budgets = sorted({int(b) for b in args.report.split(',') if int(b) <= args.budget} | {args.budget})

    commit, dirty = git_state()
    queries = load_queries(args.split)
    if args.sample:
        queries = dev_sample(queries, args.sample, 'abc'.index(args.part) * args.sample)
    out_dir = os.path.join(RESULTS, 'dev' if args.sample else 'runs')
    os.makedirs(out_dir, exist_ok=True)
    stem = f'E4-{label}_{args.split}'

    llm = LLM(args.model, prompt_sha256(prompt), 1, args.max_cost, development=bool(args.sample),
              max_tokens=ANSWER_TOKENS)
    print(f'E4: {len(queries)} requests, model {args.model}, up to {args.budget} calls each')
    try:
        sessions = search_agent([(qid, text) for qid, text, _ in queries], llm, args.budget,
                                documents=web.Documents() if web else None, prompt=prompt,
                                max_judged=args.max_judged)
    finally:
        print(llm.summary())

    paths = write_runs(sessions, queries, budgets, out_dir, label, args.split)
    write_sessions(os.path.join(out_dir, stem + '_sessions.jsonl'), sessions, queries)
    calls = [s.calls for s in sessions.values()]
    config = MODELS[args.model]
    meta = {'system': 'E4', 'split': args.split, 'n_queries': len(queries), 'sample': args.sample,
            'prompt_name': args.prompt or ('web' if web else 'scifact'), 'tag': args.tag,
            'part': args.part if args.sample else None, 'sample_seed': SAMPLE_SEED if args.sample else None,
            **(web.corpus_fingerprint() if web else {'corpus': 'data/scifact.tsv', 'corpus_sha256': corpus_sha256()}),
            'queries_sha256': file_sha256(queries_path(args.split)),
            'model_alias': args.model, 'model': config['model'], 'model_version': config['version'],
            'request_settings': llm.settings, 'budget': args.budget, 'budgets_reported': budgets,
            'show_n': SHOW_N, 'snippet_words': SNIPPET_WORDS, 'max_judged': args.max_judged, 'engine_ranking': RANKING,
            'prompt_sha256': prompt_sha256(prompt), 'agent_prompt': prompt,
            'model_calls': llm.calls, 'cache_hits': llm.cache_hits, 'calls_per_request_mean': sum(calls) / len(calls),
            'stop_reasons': dict(collections.Counter(s.stop_reason for s in sessions.values())),
            'cost_usd': round(llm.cost, 4), 'new_prompt_tokens': llm.prompt_tokens,
            'new_completion_tokens': llm.completion_tokens,
            'runs': {b: os.path.relpath(p, ROOT) for b, p in paths.items()},
            'git_commit': commit, 'git_dirty': dirty, 'run_at': datetime.datetime.now().isoformat(timespec='seconds')}
    write_json(os.path.join(out_dir, stem + '.json'), meta)
    print(f'Calls per request: mean {meta["calls_per_request_mean"]:.1f}; stopped: {meta["stop_reasons"]}')
    if args.sample:
        log_dev(args, meta, sessions, queries, budgets)


if __name__ == '__main__':
    main()
