"""
Ablation by component on MS MARCO V2.1 (rag24-test), the web counterpart of api/components.py (SciFact): every part
of the search agent measured on its own, next to the end-to-end nDCG@10 that harness/web_eval.py reports. Free: it
reads the committed agent sessions and judgments (no model calls, no engine runs).

  1. How the agent searches: calls, actions, failed and empty searches, how many passages a search matches, why it
     stops.
  2. Where its relevant passages come from: the first search or later ones, the first page of a search or "more".
     Only passages with a known grade count (official, the Vole paper's, or the main hole-filling judge's), so these
     are shares among the known relevant passages, not recall.
  3. The agent as a relevance judge: its grades (0-3) against the grades of the qrels, on the passages it graded that
     have one; against the official grades alone too, so the hole-filling judge plays no part.
  4. The final ranking: the same graded passages (all of them, the full session) ordered three ways: by the agent's
     grade then discovery order (the system), by discovery order alone (no grades: the order the engine showed them
     in, search after search), and by the qrels' grades (an oracle: perfect grading of the same passages, unknown
     ones last). nDCG@10 with holes filled by the main judge.

Writes results/exploratory/components_rag24-test.json and .md.
Run from the project folder:   venv\\Scripts\\python.exe api/web_components.py
"""
import collections
import json
import os
import re
import statistics
import sys

import rag24
from common import RESULTS, ROOT, RUNS, write_json

sys.path.insert(0, ROOT)   # so that "harness" can be imported when this file is run directly
from harness.metrics import evaluate_run, means   # noqa: E402
from harness.stats import paired_bootstrap   # noqa: E402
from harness.web_eval import JUDGES, qrel_sets   # noqa: E402

SPLIT = 'rag24-test'
OUT_DIR = os.path.join(RESULTS, 'exploratory')
# The agent's models on rag24-test, the main one first (Aris, 2026-12-24: Kimi K3.1 Pro is the main model).
MODELS = [('Kimi K3.1 Pro', 'kimi-k3.1-pro-think'), ('DeepSeek V4.1 Flash', 'deepseek-v4.1-flash-think'),
          ('GPT-6 Luna', 'gpt-6-luna-think')]
MAIN_QRELS = f'holes filled, judge {JUDGES[0][0]}'
RELEVANT = 2            # grade 2 or 3 of 0-3 counts as relevant (TREC's convention for these grades)
SHOWN = re.compile(r'\[doc (\d+)\] \(result (\d+)\)')
SEARCH_HEAD = re.compile(r'^Search (\d+):')


def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def share(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def median(values):
    """The median, as a whole number when it is one (match counts)."""
    values = list(values)
    if not values:
        return None
    m = statistics.median(values)
    return int(m) if float(m).is_integer() else m


def read_sessions(model):
    with open(os.path.join(RUNS, f'E4-{model}_{SPLIT}_sessions.jsonl'), encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def action_kind(step):
    action = step.get('action')
    if not isinstance(action, dict):
        return 'invalid answer'
    kind = action.get('action')
    return kind if kind in ('search', 'more', 'read', 'stop') else 'invalid action'


def where_shown(session):
    """{engine doc id: (search number, result rank)} from the observations: which search showed each passage, at
    which rank of that search's results."""
    out = {}
    for step in session['steps']:
        text = step.get('observation') or ''
        head = SEARCH_HEAD.match(text)
        if not head:
            continue
        for doc, rank in SHOWN.findall(text):
            out.setdefault(doc, (int(head.group(1)), int(rank)))
    return out


# --- 1. How the agent searches ---

def search_metrics(sessions):
    searches = [x for s in sessions for x in s['searches']]
    ran = [x for x in searches if x['error'] is None]
    actions = collections.Counter(action_kind(step) for s in sessions for step in s['steps'])
    n_steps = sum(actions.values())
    return {
        'topics': len(sessions),
        'mean_calls': mean(s['calls'] for s in sessions),
        'mean_searches': mean(len(s['searches']) for s in sessions),
        'actions': {k: v / n_steps for k, v in actions.most_common()},
        'failed_search_share': share(x['error'] is not None for x in searches),
        'empty_search_share': share(x['size'] == 0 for x in ran),
        'few_matches_share': share(0 < x['size'] < 5 for x in ran),
        'median_matches_nonempty': median(x['size'] for x in ran if x['size'] > 0),
        'mean_graded': mean(len(s['judged']) for s in sessions),
        'stop_reasons': dict(collections.Counter(s['stop_reason'] for s in sessions).most_common()),
    }


# --- 2. Where the relevant passages come from ---

def source_metrics(sessions, qrels):
    known = relevant = 0
    by_search = collections.Counter()      # 'first search' / 'later searches'
    by_page = collections.Counter()        # 'first page (results 1-5)' / 'more (results 6+)'
    topics_first_none = topics_with_relevant = 0
    for s in sessions:
        grades = qrels.get(s['query_id'], {})
        shown = where_shown(s)
        first = later = 0
        for doc in s['judged']:
            v21 = rag24.docid(doc)
            if v21 not in grades:
                continue
            known += 1
            if grades[v21] < RELEVANT:
                continue
            relevant += 1
            number, rank = shown.get(doc, (None, None))
            if number is None:
                continue
            if number == 1:
                first += 1
            else:
                later += 1
            by_search['first search' if number == 1 else 'later searches'] += 1
            by_page['first page (results 1-5)' if rank <= 5 else '"more" (results 6+)'] += 1
        if first + later:
            topics_with_relevant += 1
            topics_first_none += first == 0
    graded = sum(len(s['judged']) for s in sessions)
    located = sum(by_search.values())
    return {
        'graded': graded,
        'known_share': known / graded,
        'known_relevant': relevant,
        'mean_known_relevant_per_topic': relevant / len(sessions),
        'by_search': {k: v / located for k, v in by_search.items()},
        'by_page': {k: v / located for k, v in by_page.items()},
        'topics_first_search_found_none': topics_first_none,
        'topics_with_known_relevant': topics_with_relevant,
    }


# --- 3. The agent as a relevance judge ---

def judge_metrics(sessions, qrels):
    pairs = []      # (agent grade, qrels grade)
    for s in sessions:
        grades = qrels.get(s['query_id'], {})
        for doc, j in s['judged'].items():
            v21 = rag24.docid(doc)
            if v21 in grades:
                pairs.append((j['grade'], grades[v21]))
    confusion = {a: {q: 0 for q in range(4)} for a in range(4)}
    for a, q in pairs:
        confusion[a][min(max(q, 0), 3)] += 1
    says = [q >= RELEVANT for a, q in pairs if a >= RELEVANT]
    found = [a >= RELEVANT for a, q in pairs if q >= RELEVANT]
    agree = share((a >= RELEVANT) == (q >= RELEVANT) for a, q in pairs)
    p_agent = share(a >= RELEVANT for a, q in pairs)
    p_qrels = share(q >= RELEVANT for a, q in pairs)
    chance = p_agent * p_qrels + (1 - p_agent) * (1 - p_qrels)
    return {
        'pairs': len(pairs),
        'exact_agreement': share(a == q for a, q in pairs),
        'binary_agreement': agree,
        'cohen_kappa': (agree - chance) / (1 - chance) if chance < 1 else None,
        'precision': share(says),          # of the passages the agent graded 2-3, the share the qrels grade 2-3
        'recall': share(found),            # of the passages the qrels grade 2-3, the share the agent graded 2-3
        'mean_grade_agent': mean(a for a, q in pairs),
        'mean_grade_qrels': mean(q for a, q in pairs),
        'confusion': confusion,
    }


# --- 4. The final ranking ---

def ranking_metrics(sessions, qrels):
    orders = {'grade, then discovery (the system)': {}, 'discovery order (no grades)': {},
              'qrels grades (oracle)': {}}
    for s in sessions:
        q = s['query_id']
        grades = qrels.get(q, {})
        items = [(rag24.docid(doc), j) for doc, j in s['judged'].items()]
        system = sorted(items, key=lambda dj: (-dj[1]['grade'], -dj[1].get('score', 0), dj[1]['order']))
        discovery = sorted(items, key=lambda dj: dj[1]['order'])
        oracle = sorted(items, key=lambda dj: (-grades.get(dj[0], -1), dj[1]['order']))
        for name, ranked in zip(orders, (system, discovery, oracle)):
            orders[name][q] = [(d, float(len(ranked) - i)) for i, (d, _) in enumerate(ranked)]
    scores = {name: evaluate_run(run, qrels, ['nDCG@10', 'Judged@10']) for name, run in orders.items()}
    system, discovery, oracle = (scores[name]['nDCG@10'] for name in orders)
    return {
        'ndcg10': {name: means(s)['nDCG@10'] for name, s in scores.items()},
        'judged10': {name: means(s)['Judged@10'] for name, s in scores.items()},
        'system_minus_discovery': paired_bootstrap(system, discovery),
        'oracle_minus_system': paired_bootstrap(oracle, system),
    }


# --- Report ---

def number(x, digits=3):
    if x is None:
        return '-'
    if isinstance(x, float):
        return f'{x:.{digits}f}'
    return str(x)


def diff_text(d):
    p = '< 0.001' if d['p_value'] < 0.001 else f'{d["p_value"]:.3f}'
    return f'{d["mean_diff"]:+.3f} [{d["ci_low"]:+.3f}, {d["ci_high"]:+.3f}], p {p}'


def table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(number(c) for c in row) + ' |' for row in rows]
    return '\n'.join(lines)


def markdown(report):
    names = list(report['models'])
    r = report['models']
    out = ['# Ablation by component on rag24-test (exploratory)', '',
           'Generated by `python api/web_components.py` from the committed agent sessions and judgments (no model '
           f'calls). {report["topics"]} topics; relevant = grade 2 or 3; "{MAIN_QRELS}" = official grades, then the '
           'Vole paper\'s, then the main hole-filling judge\'s (top 10 of every run).', '',
           '## 1. How the agent searches', '',
           table(['', *names],
                 [['calls per topic', *(r[n]['search']['mean_calls'] for n in names)],
                  ['searches per topic', *(r[n]['search']['mean_searches'] for n in names)],
                  ['searches that failed to parse', *(r[n]['search']['failed_search_share'] for n in names)],
                  ['searches that matched nothing', *(r[n]['search']['empty_search_share'] for n in names)],
                  ['searches that matched 1-4 passages', *(r[n]['search']['few_matches_share'] for n in names)],
                  ['median matches (non-empty searches)',
                   *(r[n]['search']['median_matches_nonempty'] for n in names)],
                  ['passages graded per topic', *(r[n]['search']['mean_graded'] for n in names)]]), '',
           'Share of the answers by action:', '',
           table(['action', *names],
                 [[a, *(r[n]['search']['actions'].get(a, 0.0) for n in names)]
                  for a in ('search', 'more', 'read', 'stop', 'invalid action', 'invalid answer')]), '',
           'Stop reasons: ' + '; '.join(f'{n}: ' + ', '.join(f'{k} {v}' for k, v in r[n]['search']['stop_reasons']
                                                              .items()) for n in names) + '.', '',
           '## 2. Where the relevant passages come from', '',
           'Among the graded passages whose grade is known (holes filled), the relevant ones by the search that '
           'showed them first.', '',
           table(['', *names],
                 [['graded passages with a known grade', *(r[n]['sources']['known_share'] for n in names)],
                  ['known relevant per topic', *(r[n]['sources']['mean_known_relevant_per_topic'] for n in names)],
                  ['... from the first search', *(r[n]['sources']['by_search'].get('first search', 0.0)
                                                  for n in names)],
                  ['... from later searches', *(r[n]['sources']['by_search'].get('later searches', 0.0)
                                                for n in names)],
                  ['... from a first page (results 1-5)',
                   *(r[n]['sources']['by_page'].get('first page (results 1-5)', 0.0) for n in names)],
                  ['... from "more" (results 6+)',
                   *(r[n]['sources']['by_page'].get('"more" (results 6+)', 0.0) for n in names)],
                  ['topics where the first search found none of them',
                   *(f'{r[n]["sources"]["topics_first_search_found_none"]} of '
                     f'{r[n]["sources"]["topics_with_known_relevant"]}' for n in names)]])]
    for label in ('official', MAIN_QRELS):
        out += ['', f'## 3. The agent as a relevance judge ({label} grades)', '',
                table(['', *names],
                      [['pairs (graded by the agent, with a grade)', *(r[n]['judge'][label]['pairs'] for n in names)],
                       ['exact agreement (0-3)', *(r[n]['judge'][label]['exact_agreement'] for n in names)],
                       ['agreement relevant / not', *(r[n]['judge'][label]['binary_agreement'] for n in names)],
                       ["Cohen's kappa (relevant / not)", *(r[n]['judge'][label]['cohen_kappa'] for n in names)],
                       ['precision of agent grade 2-3', *(r[n]['judge'][label]['precision'] for n in names)],
                       ['recall of agent grade 2-3', *(r[n]['judge'][label]['recall'] for n in names)],
                       ['mean grade, agent', *(r[n]['judge'][label]['mean_grade_agent'] for n in names)],
                       ['mean grade, qrels', *(r[n]['judge'][label]['mean_grade_qrels'] for n in names)]])]
    main = names[0]
    c = r[main]['judge']['official']['confusion']
    out += ['', f'{main}, agent grade (rows) against the official grade (columns):', '',
            table(['agent \\ official', '0', '1', '2', '3'], [[a, *(c[a][q] for q in range(4))] for a in range(4)])]
    out += ['', '## 4. The final ranking of the same graded passages', '',
            f'nDCG@10 ({MAIN_QRELS}); every session in full (all the passages graded, as the b50 runs).', '',
            table(['ordered by', *names],
                  [[o, *(r[n]['ranking']['ndcg10'][o] for n in names)] for o in r[main]['ranking']['ndcg10']]
                  + [['Judged@10, discovery order', *(r[n]['ranking']['judged10']['discovery order (no grades)']
                                                      for n in names)]]), '',
            table(['', *names],
                  [['system - discovery order', *(diff_text(r[n]['ranking']['system_minus_discovery'])
                                                  for n in names)],
                   ['oracle - system', *(diff_text(r[n]['ranking']['oracle_minus_system']) for n in names)]])]
    return '\n'.join(out) + '\n'


def main():
    sets = qrel_sets(SPLIT)
    main_qrels = sets[MAIN_QRELS]
    report = {'split': SPLIT, 'main_qrels': MAIN_QRELS, 'models': {}}
    for label, model in MODELS:
        sessions = read_sessions(model)
        report['topics'] = len(sessions)
        report['models'][label] = {
            'model': model,
            'search': search_metrics(sessions),
            'sources': source_metrics(sessions, main_qrels),
            'judge': {name: judge_metrics(sessions, sets[name]) for name in ('official', MAIN_QRELS)},
            'ranking': ranking_metrics(sessions, main_qrels),
        }
    os.makedirs(OUT_DIR, exist_ok=True)
    write_json(os.path.join(OUT_DIR, f'components_{SPLIT}.json'), report)
    text = markdown(report)
    with open(os.path.join(OUT_DIR, f'components_{SPLIT}.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
