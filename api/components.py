"""
Ablation by component (exploratory, asked for by the supervisor on 2026-12-06): every part of the pipeline
measured on its own, with a metric of its own, next to the end-to-end nDCG@10 the final analysis already reports.
Free: it reads the committed runs, plans and agent sessions and reruns only the C++ engine (no model calls).

  1. Writing the Boolean query (E0 no LLM, E1 the LLM's query, E2 after relaxation): does the query run, is its
     set empty, how large is it, does it contain the relevant documents (set recall), and how much of it is
     relevant (set precision). B1 and B3 top 100 are shown as reference pools.
  2. Relaxation: what it does to the claims whose E1 set was empty (relaxation never touches the others).
  3. Ranking inside the set: BM25 (E1) against SSR (E3) on the same sets, only on claims whose set contains a
     relevant document, so that the ranking alone is measured; and how many relevant documents in the set are
     ranked below 100, where the reranker never sees them.
  4. The reranker (MedCPT, top 100): nDCG@10 before and after, and after only on claims whose pool contains a
     relevant document (the reranker's own quality, apart from the pool it was given).
  5. The search agent (10 calls): how it searches (calls, stop reasons, failed and empty searches) and how well it
     judges: its grades of the documents it saw against the qrels.

Writes results/exploratory/components.json and components.md.
Run from the project folder:   venv\\Scripts\\python.exe api/components.py
"""
import collections
import json
import os
import statistics
import sys

import engine
from common import RESULTS, ROOT, RUNS, load_queries, write_json

sys.path.insert(0, ROOT)   # so that "harness" can be imported when this file is run directly
from harness.data import load_qrels, scorable_queries   # noqa: E402
from harness.metrics import evaluate_run   # noqa: E402
from harness.run_io import read_run   # noqa: E402
from harness.stats import paired_bootstrap   # noqa: E402

SPLITS = ('test', 'targeted')
OUT_DIR = os.path.join(RESULTS, 'exploratory')
AGENT = 'E4-b10-gpt-6-luna'
RERANKED = '-rr100-medcpt'
POOL = 100
RELEVANT_GRADE = 2      # the agent's grades are 0-3; 2 or 3 counts as "the agent thinks it is relevant"


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def share(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def median(values):
    """The median, as a whole number when it is one (set sizes)."""
    values = list(values)
    if not values:
        return None
    m = statistics.median(values)
    return int(m) if float(m).is_integer() else m


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def relevant_docs(qrels):
    """{claim: set of relevant doc ids}, only for the claims that have one (the scored claims)."""
    return {q: {d for d, rel in qrels[q].items() if rel > 0} for q in scorable_queries(qrels)}


# --- 1. The Boolean query and its set ---

def boolean_queries(split):
    """{system: [(claim, query)]} for E0, E1 and E2, exactly the queries the runs used."""
    e0 = [(qid, '(^ ' + ' '.join(words) + ')') for qid, _, words in load_queries(split)]
    e1 = [(p['query_id'], p['query']) for p in read_jsonl(os.path.join(RUNS, f'E1_{split}_plans.jsonl'))]
    e2 = [(p['query_id'], p['query']) for p in read_jsonl(os.path.join(RUNS, f'E2_{split}_plans.jsonl'))]
    return {'E0': e0, 'E1': e1, 'E2': e2}


def full_sets(pairs):
    """{claim: (set of every matching doc, error or None)}: the engine with an unlimited top k."""
    result = engine.run(pairs, 'components', k=1_000_000)
    for qid, (docs, size, _) in result.items():
        assert size == len(docs), qid
    return {qid: (set(docs), error) for qid, (docs, _, error) in result.items()}


def set_metrics(sets, relevant):
    """The query's own metrics over the scored claims. sets = {claim: (docs, error)}."""
    claims = [q for q in relevant if q in sets]
    nonempty = [q for q in claims if sets[q][0]]
    found = {q: len(sets[q][0] & relevant[q]) for q in claims}
    return {
        'n': len(claims),
        'failed': sum(sets[q][1] is not None for q in claims),
        'empty_share': share(not sets[q][0] for q in claims),
        'median_size_nonempty': median(len(sets[q][0]) for q in nonempty),
        'hit_share': share(found[q] > 0 for q in claims),
        'set_recall': mean(found[q] / len(relevant[q]) for q in claims),
        'set_precision_nonempty': mean(found[q] / len(sets[q][0]) for q in nonempty),
    }


def pool_metrics(run, relevant):
    """The same metrics for the top 100 of a ranked system, as a reference."""
    pools = {q: (set(d for d, _ in run.get(q, [])[:POOL]), None) for q in relevant}
    return set_metrics(pools, relevant)


# --- 2. Relaxation ---

def relaxation_metrics(split, sets, relevant):
    plans = {p['query_id']: p for p in read_jsonl(os.path.join(RUNS, f'E2_{split}_plans.jsonl'))}
    empty_e1 = [q for q in relevant if not sets['E1'][q][0]]
    rescued = [q for q in empty_e1 if sets['E2'][q][0]]
    rounds = collections.Counter(len(plans[q].get('rounds', [])) for q in empty_e1)
    return {
        'n': len(relevant),
        'e1_empty': len(empty_e1),
        'made_nonempty': len(rescued),
        'rounds_used': {str(k): v for k, v in sorted(rounds.items())},
        'hit_share_of_rescued': share(bool(sets['E2'][q][0] & relevant[q]) for q in rescued),
        'set_recall_of_rescued': mean(len(sets['E2'][q][0] & relevant[q]) / len(relevant[q]) for q in rescued),
        'median_size_of_rescued': median(len(sets['E2'][q][0]) for q in rescued),
        'unchanged_when_e1_nonempty': all(sets['E1'][q][0] == sets['E2'][q][0]
                                          for q in relevant if sets['E1'][q][0]),
    }


# --- 3. Ranking inside the set ---

def ranking_metrics(split, sets, relevant, qrels):
    """BM25 against SSR on the claims whose E1 set contains a relevant document, and how often a relevant
    document in the set is ranked below 100 (cut before the reranker), for E1 and E2."""
    with_hit = [q for q in relevant if sets['E1'][q][0] & relevant[q]]
    bm25 = evaluate_run(read_run(os.path.join(RUNS, f'E1_{split}.tsv')), qrels, ['nDCG@10'])['nDCG@10']
    ssr = evaluate_run(read_run(os.path.join(RUNS, f'E3_{split}.tsv')), qrels, ['nDCG@10'])['nDCG@10']
    a, b = {q: ssr[q] for q in with_hit}, {q: bm25[q] for q in with_hit}
    difference = paired_bootstrap(a, b) if with_hit else None

    cut = {}
    for system in ('E1', 'E2'):
        run = read_run(os.path.join(RUNS, f'{system}_{split}.tsv'))
        in_set = sum(len(sets[system][q][0] & relevant[q]) for q in relevant)
        in_top = sum(len({d for d, _ in run.get(q, [])[:POOL]} & relevant[q]) for q in relevant)
        cut[system] = {'relevant_in_set': in_set, 'relevant_in_top100': in_top,
                       'cut_below_100': in_set - in_top}
    return {
        'n_with_relevant_in_set': len(with_hit),
        'ndcg10_bm25': mean(b.values()), 'ndcg10_ssr': mean(a.values()),
        'ssr_minus_bm25': difference,
        'cut': cut,
    }


# --- 4. The reranker ---

def reranker_metrics(split, relevant, qrels):
    """MedCPT against the baseline reranker (overlap: a plain sort by shared content words) on the same top 100."""
    def ndcg(path):
        return evaluate_run(read_run(path), qrels, ['nDCG@10'])['nDCG@10']

    rows = {}
    for system in ('B1', 'B3', 'E2', AGENT):
        first = read_run(os.path.join(RUNS, f'{system}_{split}.tsv'))
        before = ndcg(os.path.join(RUNS, f'{system}_{split}.tsv'))
        overlap = ndcg(os.path.join(OUT_DIR, f'{system}-rr{POOL}-overlap_{split}.tsv'))
        medcpt = ndcg(os.path.join(RUNS, f'{system}{RERANKED}_{split}.tsv'))
        with_hit = [q for q in relevant if {d for d, _ in first.get(q, [])[:POOL]} & relevant[q]]
        rows[system] = {
            'ndcg10_before': mean(before[q] for q in relevant),
            'ndcg10_overlap': mean(overlap[q] for q in relevant),
            'ndcg10_after': mean(medcpt[q] for q in relevant),
            'medcpt_minus_overlap': paired_bootstrap({q: medcpt[q] for q in relevant},
                                                     {q: overlap[q] for q in relevant}),
            'pool_hit_share': len(with_hit) / len(relevant),
            'ndcg10_before_pool_hit': mean(before[q] for q in with_hit),
            'ndcg10_overlap_pool_hit': mean(overlap[q] for q in with_hit),
            'ndcg10_after_pool_hit': mean(medcpt[q] for q in with_hit),
        }
    return rows


# --- 5. The search agent ---

def agent_metrics(split, relevant):
    sessions = read_jsonl(os.path.join(RUNS, f'E4-gpt-6-luna_{split}_sessions.jsonl'))
    sessions = [s for s in sessions if s['query_id'] in relevant]
    searches = [search for s in sessions for search in s['searches']]

    # Every (claim, judged document) pair: the agent's grade against the qrels.
    pairs = [(j['grade'], doc in relevant[s['query_id']]) for s in sessions for doc, j in s['judged'].items()]
    confusion = {str(grade): {'relevant': sum(r for g, r in pairs if g == grade),
                              'not_relevant': sum(not r for g, r in pairs if g == grade)} for grade in range(4)}

    def judge(threshold):
        said_yes = [r for g, r in pairs if g >= threshold]
        relevant_seen = [g >= threshold for g, r in pairs if r]
        return {'precision': share(said_yes), 'recall_of_seen': share(relevant_seen)}

    n_relevant = sum(len(relevant[s['query_id']]) for s in sessions)
    n_seen = sum(len(relevant[s['query_id']] & set(s['judged'])) for s in sessions)
    return {
        'n': len(sessions),
        'mean_calls': mean(s['calls'] for s in sessions),
        'stop_reasons': dict(collections.Counter(s['stop_reason'] for s in sessions).most_common()),
        'mean_searches': mean(len(s['searches']) for s in sessions),
        'failed_search_share': share(search['error'] is not None for search in searches),
        'empty_search_share': share(search['error'] is None and search['size'] == 0 for search in searches),
        'mean_judged': mean(len(s['judged']) for s in sessions),
        'relevant_seen_share': n_seen / n_relevant if n_relevant else None,
        'grades': confusion,
        'judge_grade_2_or_3': judge(RELEVANT_GRADE),
        'judge_grade_3': judge(3),
    }


# --- Report ---

def split_report(split):
    qrels = load_qrels(split)
    relevant = relevant_docs(qrels)
    sets = {system: full_sets(pairs) for system, pairs in boolean_queries(split).items()}
    query = {system: set_metrics(sets[system], relevant) for system in sets}
    for system in ('B1', 'B3'):
        query[f'{system} top 100'] = pool_metrics(read_run(os.path.join(RUNS, f'{system}_{split}.tsv')), relevant)
    return {
        'query': query,
        'relaxation': relaxation_metrics(split, sets, relevant),
        'ranking': ranking_metrics(split, sets, relevant, qrels),
        'reranker': reranker_metrics(split, relevant, qrels),
        'agent': agent_metrics(split, relevant),
    }


def number(x, digits=3):
    if x is None:
        return '-'
    if isinstance(x, float):
        return f'{x:.{digits}f}'
    return str(x)


def p_text(p):
    return '< 0.001' if p < 0.001 else f'{p:.3f}'


def table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(number(c) for c in row) + ' |' for row in rows]
    return '\n'.join(lines)


def markdown(report):
    out = ['# Ablation by component (exploratory)', '',
           'Generated by `python api/components.py` from the committed runs, plans and agent sessions (no model '
           'calls). Each component with a metric of its own; scored claims only (claims with a relevant document).']
    for split, r in report.items():
        out += ['', f'## {split}', '', '### 1. The Boolean query and its set', '',
                table(['system', 'n', 'failed', 'empty', 'median size (non-empty)', 'set has a relevant doc',
                       'set recall', 'set precision (non-empty)'],
                      [[s, m['n'], m['failed'], m['empty_share'], m['median_size_nonempty'], m['hit_share'],
                        m['set_recall'], m['set_precision_nonempty']] for s, m in r['query'].items()])]
        x = r['relaxation']
        out += ['', '### 2. Relaxation (only claims whose E1 set was empty)', '',
                table(['E1 empty', 'made non-empty', 'rounds used', 'of those, set has a relevant doc',
                       'set recall of those', 'median size of those', 'E1 = E2 when E1 non-empty'],
                      [[x['e1_empty'], x['made_nonempty'],
                        ', '.join(f'{k}: {v}' for k, v in x['rounds_used'].items()),
                        x['hit_share_of_rescued'], x['set_recall_of_rescued'], x['median_size_of_rescued'],
                        'yes' if x['unchanged_when_e1_nonempty'] else 'NO']])]
        g = r['ranking']
        d = g['ssr_minus_bm25']
        out += ['', '### 3. Ranking inside the set', '',
                f'On the {g["n_with_relevant_in_set"]} claims whose E1 set contains a relevant document: nDCG@10 '
                f'BM25 {number(g["ndcg10_bm25"])}, SSR {number(g["ndcg10_ssr"])}, SSR - BM25 '
                + (f'{d["mean_diff"]:+.3f} [{d["ci_low"]:+.3f}, {d["ci_high"]:+.3f}], p {d["p_value"]:.3f}.'
                   if d else '-.'), '',
                table(['system', 'relevant docs in the set', 'in its top 100', 'cut below 100'],
                      [[s, c['relevant_in_set'], c['relevant_in_top100'], c['cut_below_100']]
                       for s, c in g['cut'].items()])]
        out += ['', '### 4. The reranker (top 100): MedCPT against a plain sort by shared words', '',
                'nDCG@10 of the first stage, of the same top 100 sorted by how many of the claim\'s content words '
                'each abstract contains (overlap, the baseline reranker), and reranked by MedCPT.', '',
                table(['system', 'no reranker', 'overlap', 'MedCPT', 'MedCPT - overlap [95% CI]', 'p'],
                      [[s, m['ndcg10_before'], m['ndcg10_overlap'], m['ndcg10_after'],
                        f'{m["medcpt_minus_overlap"]["mean_diff"]:+.3f} [{m["medcpt_minus_overlap"]["ci_low"]:+.3f}, '
                        f'{m["medcpt_minus_overlap"]["ci_high"]:+.3f}]', p_text(m['medcpt_minus_overlap']['p_value'])]
                       for s, m in r['reranker'].items()]), '',
                'Only the claims whose top 100 contains a relevant abstract (the reranker\'s own quality):', '',
                table(['system', 'share of claims', 'no reranker', 'overlap', 'MedCPT'],
                      [[s, m['pool_hit_share'], m['ndcg10_before_pool_hit'], m['ndcg10_overlap_pool_hit'],
                        m['ndcg10_after_pool_hit']] for s, m in r['reranker'].items()])]
        a = r['agent']
        out += ['', '### 5. The search agent (10 calls)', '',
                f'{a["n"]} claims; {number(a["mean_calls"], 1)} calls and {number(a["mean_searches"], 1)} searches '
                f'per claim; {number(a["failed_search_share"])} of searches failed to parse, '
                f'{number(a["empty_search_share"])} returned nothing; {number(a["mean_judged"], 1)} documents judged '
                f'per claim; it saw {number(a["relevant_seen_share"])} of the relevant documents.', '',
                'Stop reasons: ' + '; '.join(f'{k}: {v}' for k, v in a['stop_reasons'].items()) + '.', '',
                table(['grade', 'relevant (qrels)', 'not relevant'],
                      [[grade, c['relevant'], c['not_relevant']] for grade, c in a['grades'].items()]), '',
                table(['the agent says relevant when', 'precision', 'recall (of relevant docs it saw)'],
                      [['grade 2 or 3', a['judge_grade_2_or_3']['precision'], a['judge_grade_2_or_3']['recall_of_seen']],
                       ['grade 3', a['judge_grade_3']['precision'], a['judge_grade_3']['recall_of_seen']]])]
    return '\n'.join(out) + '\n'


def main():
    report = {split: split_report(split) for split in SPLITS}
    os.makedirs(OUT_DIR, exist_ok=True)
    write_json(os.path.join(OUT_DIR, 'components.json'), report)
    text = markdown(report)
    with open(os.path.join(OUT_DIR, 'components.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
