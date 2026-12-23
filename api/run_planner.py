"""
Runs E1 or E2 on one split (api/planner.py).
  E1  an LLM writes one Boolean query per request, the engine runs it.
  E2  E1, then relaxation where E1's valid query found nothing (hypotheses.md, clarification of 2026-10-27).
      E2 first runs E1 exactly (from the cache when E1 has run), so the two differ only by the relaxation.

Writes  results/runs/<system>_<split>.tsv            the run: top 100 by BM25 inside the Boolean set
        results/runs/<system>_<split>_sizes.tsv      the size of each query's Boolean set (H1); failed = no line
        results/runs/<system>_<split>_failures.tsv   queries the engine still rejected after the retries
        results/runs/<system>_<split>_plans.jsonl    every request with all attempts (and E2's relaxation rounds)
        results/runs/<system>_<split>.json           the settings: model and version, prompt fingerprint, git commit

MS MARCO V2.1 (--split rag24-dev or rag24-test): the web prompt (planner.py), the engine on the index in shards,
runs written with V2.1 docids (api/rag24.py); development on rag24-dev only (--sample works there too).
MS MARCO v1 with TREC DL 2019/2020 (--split dl19 or dl20): the same web prompt, the engine on the v1 index in shards
(api/trecdl.py); no development split.

Development: --sample N runs N train claims that are neither base claims of the targeted set nor prompt examples,
writes to results/dev/ instead, prints a short summary and adds it to results/prompt_dev_log.tsv (committed: the
history of the prompt). The eligible claims are shuffled once (seed 20261015, api/dev_sample.py); --part a, b, c
take the first, next and third N, so they never overlap. The prompt is developed only this way: never on the
targeted set or on test.

    venv\\Scripts\\python.exe api/run_planner.py --system E2 --split targeted --model gpt-6-luna
    venv\\Scripts\\python.exe api/run_planner.py --system E2 --split train --sample 30 --part a --model gpt-6-luna
"""
import argparse
import datetime
import json
import os
import statistics
import sys

import engine
from collections_for import WEB_SPLITS, web_collection
from common import K, K1, B, RESULTS, ROOT, corpus_sha256, file_sha256, git_state, load_queries, queries_path, \
    write_json
from dev_sample import SAMPLE_SEED, dev_sample
from llm import DEFAULT_MAX_COST, LLM, MODELS
from planner import (MAX_RELAX_ROUNDS, MAX_RETRIES, PROMPTS, RELAX_MESSAGE, base_messages, plan,
                     prompt_kind, prompt_sha256, relax)

CONFIRMATORY_MODEL = 'gpt-6-luna'   # the planner of every confirmatory run (hypotheses.md); its runs keep plain names


def read_ranked(path):
    """{query_id: [doc ids in rank order]} of a run file."""
    ranked = {}
    for qid, _, doc in engine.read_rows(path, 3):
        ranked.setdefault(qid, []).append(doc)
    return ranked


def dev_summary(out_path, qids, retried, split='train'):
    """Prints how a development run did: failures, empty sets, set sizes, relevant documents found (MS MARCO:
    grade 2 or 3, of 0-3)."""
    sys.path.insert(0, ROOT)
    from harness.data import load_qrels
    least = 2 if split in WEB_SPLITS else 1
    relevant = {q: {d for d, rel in docs.items() if rel >= least} for q, docs in load_qrels(split).items()}
    sizes = {qid: int(size) for qid, size in engine.read_rows(os.path.splitext(out_path)[0] + '_sizes.tsv', 2)}
    ranked = read_ranked(out_path)
    non_empty = [s for s in sizes.values() if s > 0]
    n = len(qids)
    summary = {'n': n, 'failed': n - len(sizes), 'retried': retried,
               'empty': sum(1 for s in sizes.values() if s == 0),
               'median_size': statistics.median(non_empty) if non_empty else 0,
               'relevant_top10': sum(1 for q in qids if relevant.get(q, set()) & set(ranked.get(q, [])[:10])),
               'relevant_top100': sum(1 for q in qids if relevant.get(q, set()) & set(ranked.get(q, [])))}
    print(f'\n{n} requests: {summary["failed"]} failed after retries ({summary["retried"]} needed a retry), '
          f'{summary["empty"]} empty sets.')
    if non_empty:
        print(f'Non-empty sets: median size {summary["median_size"]:g}, largest {max(non_empty)}.')
    print(f'A relevant document in the top 10: {summary["relevant_top10"]} / {n}; '
          f'in the top {K}: {summary["relevant_top100"]} / {n}.')
    return summary


def log_dev(summary, args):
    """One line per development run in results/prompt_dev_log.tsv."""
    path = os.path.join(RESULTS, 'prompt_dev_log.tsv')
    columns = ['time', 'system', 'model', 'prompt_sha256', 'part', 'n', 'failed', 'retried', 'empty', 'median_size',
               'relevant_top10', 'relevant_top100', 'note']
    row = {'time': datetime.datetime.now().isoformat(timespec='seconds'), 'system': args.system, 'model': args.model,
           'prompt_sha256': prompt_sha256(prompt_kind(args.split))[:16], 'part': args.part, 'note': args.note or '', **summary}
    new = not os.path.isfile(path)
    with open(path, 'a', encoding='utf-8', newline='\n') as f:
        if new:
            f.write('\t'.join(columns) + '\n')
        f.write('\t'.join(str(row[c]) for c in columns) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', default='E1', choices=['E1', 'E2'])
    ap.add_argument('--split', required=True, choices=['train', 'test', 'targeted', 'rag24-dev', 'rag24-test', 'dl19', 'dl20'])
    ap.add_argument('--model', default='qwen2.5-7b', choices=sorted(MODELS))
    ap.add_argument('--sample', type=int, help='development: N random train claims (not targeted, not examples)')
    ap.add_argument('--part', choices=['a', 'b', 'c'], default='a',
                    help='development: first (a), next (b) or third (c) N claims')
    ap.add_argument('--note', help='development: what this prompt version changes (goes into the log)')
    ap.add_argument('--max-cost', type=float, help='paid models: dollars this run may spend (default '
                                                   f'{DEFAULT_MAX_COST}); it stops before a call once reached')
    args = ap.parse_args()
    if args.sample and args.split not in ('train', 'rag24-dev'):
        raise SystemExit('--sample is for development, on train (SciFact) or rag24-dev (MS MARCO) only.')
    kind = prompt_kind(args.split)
    examples = [example[0] for example in PROMPTS[kind][1]]
    web = web_collection(args.split)
    if web:
        web.activate()

    commit, dirty = git_state()
    queries = load_queries(args.split)
    if args.sample:
        queries = dev_sample(queries, args.sample, 'abc'.index(args.part) * args.sample)
        inside = sorted(set(examples) & {q[0] for q in queries})
        if inside:
            raise SystemExit(f'prompt examples {inside} are inside this development part; pick examples elsewhere')
    out_dir = os.path.join(RESULTS, 'dev' if args.sample else 'runs')
    os.makedirs(out_dir, exist_ok=True)
    # Runs of another model get its alias in the name, so they do not overwrite the plain ones: the default model's
    # in development, the confirmatory model's (CONFIRMATORY_MODEL) in full runs.
    plain = ap.get_default('model') if args.sample else CONFIRMATORY_MODEL
    other = args.model != plain
    name = f'{args.system}-{args.model}_{args.split}' if other else f'{args.system}_{args.split}'
    out_path = os.path.join(out_dir, f'{name}.tsv')

    llm = LLM(args.model, prompt_sha256(kind), len(base_messages(kind)), args.max_cost,
              development=bool(args.sample))
    print(f'{args.system}: {len(queries)} requests, model {args.model} ({MODELS[args.model]["description"]})')
    e1, conversations = plan([(qid, text) for qid, text, _ in queries], llm, kind)
    retried = sum(1 for r in e1.values() if len(r['attempts']) > 1)
    if args.system == 'E2':
        plans = relax(e1, conversations, llm)
        records = {qid: {'e1_attempts': e1[qid]['attempts'], **plans[qid]} for qid in plans}
        relaxed = [qid for qid in plans if plans[qid]['rounds']]
        recovered = [qid for qid in relaxed if (plans[qid]['rounds'][-1]['size'] or 0) > 0]
        relax_info = {'max_relax_rounds': MAX_RELAX_ROUNDS, 'relax_message': RELAX_MESSAGE,
                      'n_relaxed': len(relaxed), 'n_recovered': len(recovered),
                      'n_rejected_rounds': sum(1 for q in relaxed for r in plans[q]['rounds'] if r['rejected'])}
        print(f'Relaxed {len(relaxed)} empty queries; {len(recovered)} found documents after relaxing; '
              f'{relax_info["n_rejected_rounds"]} relaxed queries rejected for dropping an exclusion.')
    else:
        plans, records, relax_info = e1, e1, {}
    settings = engine.run_system([(qid, plans[qid]['query']) for qid, _, _ in queries], out_path, args.split,
                                 args.system)
    if web:
        web.convert_run(out_path)
        corpus = web.corpus_fingerprint()
    else:
        corpus = {'corpus': 'data/scifact.tsv', 'corpus_sha256': corpus_sha256()}

    with open(os.path.join(out_dir, f'{name}_plans.jsonl'), 'w', encoding='utf-8') as f:
        for qid, text, _ in queries:
            f.write(json.dumps({'query_id': qid, 'request': text, **records[qid]}, ensure_ascii=False) + '\n')
    config = MODELS[args.model]
    write_json(os.path.join(out_dir, f'{name}.json'), {
        'system': args.system, 'split': args.split, 'n_queries': len(queries), 'sample': args.sample,
        'sample_seed': SAMPLE_SEED if args.sample else None, 'k': K, **corpus,
        'queries_sha256': file_sha256(queries_path(args.split)),
        'model_alias': args.model, 'model': config['model'], 'model_version': config['version'],
        'model_description': config['description'], 'request_settings': llm.settings, 'max_retries': MAX_RETRIES,
        'prompt_kind': kind, 'prompt_sha256': prompt_sha256(kind), 'system_prompt': PROMPTS[kind][0],
        'example_claims': examples,
        'model_calls': llm.calls, 'cache_hits': llm.cache_hits, 'cost_usd': round(llm.cost, 4),
        'new_prompt_tokens': llm.prompt_tokens, 'new_completion_tokens': llm.completion_tokens, 'k1': K1, 'b': B,
        **relax_info, **settings,
        'git_commit': commit, 'git_dirty': dirty, 'run_at': datetime.datetime.now().isoformat(timespec='seconds')})
    print(f'{args.system} on {args.split}: {len(queries)} requests -> {out_path} ({llm.summary()})')
    if args.sample:
        log_dev(dev_summary(out_path, [q[0] for q in queries], retried, args.split), args)


if __name__ == '__main__':
    main()
