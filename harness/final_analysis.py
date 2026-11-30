"""
The final analysis: every confirmatory test of hypotheses.md from the committed run files, the Holm correction over
them, and the exploratory results kept apart (never in the Holm correction).

    venv\\Scripts\\python.exe -m harness.final_analysis

Writes results/analysis/confirmatory.json (every number) and results/analysis/confirmatory.md (the tables).
Nothing is computed by hand: rerunning gives the same numbers (fixed bootstrap seed, harness.stats).

Rules followed (hypotheses.md):
  - Primary analysis: requests where system A returned something; second analysis: empty counts as 0 (Setting).
  - N = 100 is the pool for every test (clarification of H1, "one fixed N"); H3 and H7 after MedCPT at N = 100.
  - Holm over the confirmatory tests that are decided by a p-value (H1, H2, H3 x 2, H4 x 2, H9). H7 (an equivalence
    interval) and H8 (a ratio threshold) are decided by their own pre-registered rules, without a p-value; they are
    reported next to the family. H5 and H6 are not run yet; when they are, they join the family and this is rerun.
"""
import json
import os
import random

from .compare import compare_by_group, compare_runs
from .data import ROOT, load_groups, load_qrels
from .metrics import evaluate_run, means, restrict
from .run_io import read_run, read_set_sizes
from .stats import SEED, equivalent, holm

RUNS = os.path.join(ROOT, 'results', 'runs')
EXPLORATORY = os.path.join(ROOT, 'results', 'exploratory')
OUT = os.path.join(ROOT, 'results', 'analysis')
H7_MARGIN = 0.03
H8_THRESHOLD = 0.80
AGENT = 'E4-b10-gpt-6-luna'       # the agent at its primary budget of 10 calls
RERANKED = '-rr100-medcpt'         # suffix of a run reranked with MedCPT at N = 100

# The confirmatory tests decided by a p-value, in hypotheses.md's order:
#   (name, split, system A, system B, measure, group of the targeted set or None, A's set sizes or None)
P_VALUE_TESTS = [
    ('H1 precision, constraint, E1 - B1', 'targeted', 'E1', 'B1', 'P@min(|S|,100)', 'constraint', 'E1'),
    ('H2 recall@100, paraphrase, E1 - B1', 'targeted', 'E1', 'B1', 'R@100', 'paraphrase', 'E1'),
    ('H3 nDCG@10, exclusion, E2 - B1 (reranked)', 'targeted', 'E2' + RERANKED, 'B1' + RERANKED, 'nDCG@10',
     'exclusion', None),
    ('H3 nDCG@10, identifier, E2 - B1 (reranked)', 'targeted', 'E2' + RERANKED, 'B1' + RERANKED, 'nDCG@10',
     'identifier', None),
    ('H4 recall@100, test, E2 - E1', 'test', 'E2', 'E1', 'R@100', None, 'E2'),
    ('H4 recall@100, targeted, E2 - E1', 'targeted', 'E2', 'E1', 'R@100', None, 'E2'),
    ('H9 nDCG@10, test, E3 - E1', 'test', 'E3', 'E1', 'nDCG@10', None, 'E3'),
]


# --- Reading runs and comparing two of them ---

def run(system, split, folder=RUNS):
    return read_run(os.path.join(folder, f'{system}_{split}.tsv'))


def set_sizes(system, split):
    return read_set_sizes(os.path.join(RUNS, f'{system}_{split}_sizes.tsv'))


def numbers(comparison, measure, analysis):
    """The numbers of one measure in one analysis ('nonempty' = primary, 'empty_as_zero' = second)."""
    x = comparison['measures'][measure][analysis]
    return {k: x[k] for k in ('n', 'mean_a', 'mean_b', 'mean_diff', 'ci_low', 'ci_high', 'p_value')}


def compare(split, run_a, run_b, measure, group=None, sizes_a=None):
    """A minus B on one measure: on the whole split, or on one group of the targeted set."""
    if group:
        result = compare_by_group(run_a, run_b, load_qrels(split), {group: load_groups(split)[group]},
                                  sizes_a=sizes_a)[group]
        return {'primary': numbers(result, measure, 'nonempty'), 'second': numbers(result, measure, 'empty_as_zero')}
    result = compare_runs(run_a, run_b, load_qrels(split), sizes_a=sizes_a)
    return {'primary': numbers(result, measure, 'nonempty'), 'second': numbers(result, measure, 'empty_as_zero'),
            'zero_result_rate_a': result['zero_result_rate_a']}


# --- The hypotheses ---

def p_value_tests():
    """Every test of P_VALUE_TESTS, with its Holm-adjusted p-value added."""
    tests = {}
    for name, split, a, b, measure, group, sizes_of in P_VALUE_TESTS:
        sizes = set_sizes(sizes_of, split) if sizes_of else None
        tests[name] = compare(split, run(a, split), run(b, split), measure, group, sizes)
    adjusted = holm({name: t['primary']['p_value'] for name, t in tests.items()})
    for name in tests:
        tests[name]['holm'] = adjusted[name]
    return tests


def verdicts_from_p_values(tests):
    """Each hypothesis's falsification rule (hypotheses.md), applied after Holm."""
    def significant_gain(name):        # significant after Holm, A better than B
        return tests[name]['holm']['reject'] and tests[name]['primary']['mean_diff'] > 0

    def significant_loss(name):        # significant after Holm, A worse than B
        return tests[name]['holm']['reject'] and tests[name]['primary']['mean_diff'] < 0

    names = list(tests)
    h3 = [n for n in names if n.startswith('H3')]
    h4 = [n for n in names if n.startswith('H4')]
    return {
        'H1': 'holds' if significant_gain('H1 precision, constraint, E1 - B1') else 'falsified',
        'H2': 'holds' if significant_loss('H2 recall@100, paraphrase, E1 - B1') else 'falsified',
        'H3': 'holds' if any(significant_gain(n) for n in h3) else 'falsified',     # at least one category
        'H4': 'holds' if all(significant_gain(n) for n in h4) else 'falsified',     # on test and on targeted
        'H9': 'falsified' if tests['H9 nDCG@10, test, E3 - E1']['holm']['reject'] else 'holds',
    }


def h7_equivalence():
    """H7: after reranking, on test, E2 against B1 and B3; equivalent if the interval lies inside +-H7_MARGIN."""
    comparisons = {}
    for b in ('B1', 'B3'):
        c = compare('test', run('E2' + RERANKED, 'test'), run(b + RERANKED, 'test'), 'nDCG@10')
        comparisons[f'E2 - {b} (reranked)'] = {**c, 'equivalent': equivalent(c['primary'], H7_MARGIN),
                                               'above_margin': c['primary']['ci_low'] > H7_MARGIN}
    falsified = comparisons['E2 - B1 (reranked)']['above_margin']          # Boolean clearly ahead
    shown = all(c['equivalent'] for c in comparisons.values())
    verdict = ('falsified' if falsified else 'not falsified') + ('; equivalence shown' if shown else
                                                                  '; equivalence not shown')
    return comparisons, verdict


def ratio_with_interval(a, b, n=10_000):
    """mean(a) / mean(b) over the same queries, with a bootstrap 95% interval (resampling the queries)."""
    queries = sorted(a)
    rng = random.Random(SEED)
    ratios = []
    for _ in range(n):
        sample = [rng.choice(queries) for _ in queries]
        ratios.append(sum(a[q] for q in sample) / sum(b[q] for q in sample))
    ratios.sort()
    return {'ratio': sum(a.values()) / sum(b.values()), 'ci_low': ratios[int(0.025 * n) - 1],
            'ci_high': ratios[int(0.975 * n) - 1], 'share_below_threshold': sum(r < H8_THRESHOLD for r in ratios) / n}


def h8_ratios():
    """H8: nDCG@10 of E2 divided by the agent's, on test, not reranked, at 3, 5 and 10 calls (primary: 10)."""
    qrels = load_qrels('test')
    e2 = evaluate_run(run('E2', 'test'), qrels)['nDCG@10']
    ratios = {b: ratio_with_interval(e2, evaluate_run(run(f'E4-b{b}-gpt-6-luna', 'test'), qrels)['nDCG@10'])
              for b in (3, 5, 10)}
    return ratios, 'holds' if ratios[10]['ratio'] >= H8_THRESHOLD else 'falsified'


# --- Exploratory results and summary tables ---

def exploratory():
    """Comparisons that are not pre-registered tests (never in Holm)."""
    results = {}
    for b in ('B1', 'B3', 'E2'):
        results[f'E4 (10 calls) - {b}, test, not reranked'] = compare('test', run(AGENT, 'test'), run(b, 'test'),
                                                                      'nDCG@10')
        results[f'E4 (10 calls) - {b}, test, reranked'] = compare('test', run(AGENT + RERANKED, 'test'),
                                                                  run(b + RERANKED, 'test'), 'nDCG@10')
    for tag, suffix in (('not reranked', ''), ('reranked', RERANKED)):
        agent_with_not = run(f'E4-not-b10-gpt-6-luna{suffix}', 'targeted', folder=EXPLORATORY)
        for b in ('B1', 'B3'):
            c = compare('targeted', agent_with_not, run(b + suffix, 'targeted'), 'nDCG@10', group='exclusion')
            results[f'E4+NOT - {b}, exclusion, {tag}'] = {'primary': c['second']}   # empty counts as 0
    return results


def summary_tables():
    """Mean nDCG@10 (and R@100 on test) of every system, with and without reranking."""
    test_qrels = load_qrels('test')
    tables = {
        'test, not reranked': {s: means(evaluate_run(run(s, 'test'), test_qrels))
                               for s in ['B1', 'B2', 'B3', 'E0', 'E1', 'E2', 'E3', AGENT]},
        'test, reranked (N = 100)': {s: means(evaluate_run(run(s + RERANKED, 'test'), test_qrels))
                                     for s in ['B1', 'B3', 'E2', AGENT]},
    }
    qrels, groups = load_qrels('targeted'), load_groups('targeted')
    for tag, suffix in (('not reranked', ''), ('reranked (N = 100)', RERANKED)):
        scores = {s: evaluate_run(run(s + suffix, 'targeted'), qrels) for s in ['B1', 'B2', 'B3', 'E2', AGENT]}
        tables[f'targeted by group, {tag}'] = {
            g: {s: means(restrict(scores[s], groups[g]))['nDCG@10'] for s in scores}
            for g in ('constraint', 'exclusion', 'phrase', 'identifier', 'paraphrase')}
    return tables


# --- Output ---

def main():
    tests = p_value_tests()
    verdicts = verdicts_from_p_values(tests)
    h7, verdicts['H7'] = h7_equivalence()
    h8, verdicts['H8'] = h8_ratios()
    result = {'confirmatory': tests, 'H7': h7, 'H8': h8, 'verdicts': verdicts, 'exploratory': exploratory(),
              'tables': summary_tables(), 'holm_family': list(tests), 'margin_H7': H7_MARGIN,
              'threshold_H8': H8_THRESHOLD, 'seed': SEED}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'confirmatory.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=1)
    with open(os.path.join(OUT, 'confirmatory.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(markdown(result)) + '\n')
    for h, v in verdicts.items():
        print(f'{h}: {v}')
    print(f'-> {os.path.relpath(OUT, ROOT)}/confirmatory.md and .json')


def table(header, rows):
    """A Markdown table: the header row, the separator and the rows (each a list of cells)."""
    return ['| ' + ' | '.join(header) + ' |', '|---' * len(header) + '|'] + \
           ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]


def interval(x):
    return f'{x["mean_diff"]:+.3f} [{x["ci_low"]:+.3f}, {x["ci_high"]:+.3f}]'


def markdown(r):
    lines = ['# Final analysis', '',
             'Generated by `python -m harness.final_analysis` from the committed run files. Primary analysis = '
             'requests where system A returned something; N = 100; bootstrap 10,000 resamples, '
             f'seed {r["seed"]}.', '', '## Confirmatory tests (Holm over the p-value tests)', '']
    lines += table(['test', 'n', 'A', 'B', 'A - B [95% CI]', 'p', 'Holm p', 'significant'],
                   [[name, t['primary']['n'], f'{t["primary"]["mean_a"]:.3f}', f'{t["primary"]["mean_b"]:.3f}',
                     interval(t['primary']), f'{t["primary"]["p_value"]:.4f}', f'{t["holm"]["p_adjusted"]:.4f}',
                     'yes' if t['holm']['reject'] else 'no'] for name, t in r['confirmatory'].items()])
    lines += ['', '## H7 (equivalence, margin +-0.03, test, reranked)', '']
    lines += table(['comparison', 'n', 'A - B [95% CI]', 'inside +-0.03', 'above +0.03'],
                   [[name, c['primary']['n'], interval(c['primary']), c['equivalent'], c['above_margin']]
                    for name, c in r['H7'].items()])
    lines += ['', '## H8 (E2 / E4 nDCG@10, test, not reranked; threshold 0.80, primary budget 10)', '']
    lines += table(['E4 budget', 'ratio', '95% CI', 'share of resamples below 0.80'],
                   [[b, f'{v["ratio"]:.3f}', f'[{v["ci_low"]:.3f}, {v["ci_high"]:.3f}]',
                     f'{v["share_below_threshold"]:.2f}'] for b, v in r['H8'].items()])
    lines += ['', '## Verdicts', ''] + [f'- **{h}**: {v}' for h, v in r['verdicts'].items()]
    lines += ['', '## Exploratory (not in Holm, not pre-registered tests)', '']
    lines += table(['comparison', 'n', 'A - B [95% CI]', 'p'],
                   [[name, x['primary']['n'], interval(x['primary']), f'{x["primary"]["p_value"]:.4f}']
                    for name, x in r['exploratory'].items()])
    lines += ['', '## Tables (nDCG@10, all requests, empty = 0)', '']
    for name, tab in r['tables'].items():
        lines += [f'### {name}', '']
        if name.startswith('targeted'):
            systems = list(next(iter(tab.values())))
            lines += table(['group'] + systems, [[g] + [f'{row[s]:.3f}' for s in systems] for g, row in tab.items()])
        else:
            lines += table(['system', 'nDCG@10', 'R@100'],
                           [[s, f'{m["nDCG@10"]:.3f}', f'{m["R@100"]:.3f}'] for s, m in tab.items()])
        lines.append('')
    return lines


if __name__ == '__main__':
    main()
