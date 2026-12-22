"""
Exploratory: every confirmatory test of hypotheses.md applied again to the runs of the open-weights model
(DeepSeek V4.1 Flash 1214; deviation of 2026-12-22), next to GPT-6 Luna's verdicts. Same rules, same tests, same
Holm family as harness/final_analysis.py; only the runs of E1, E2, E3 and the agent change (B1, B3 are the same).
These verdicts never replace Luna's.

    venv\\Scripts\\python.exe -m harness.open_model

Writes results/exploratory/open_model.json and open_model.md.
"""
import json
import os

from . import final_analysis as fa
from .data import load_qrels
from .metrics import evaluate_run
from .stats import equivalent, holm

MODEL = 'deepseek-v4.1-flash'
TAG = '-' + MODEL
LLM_SYSTEMS = ('E1', 'E2', 'E3')


def renamed(system):
    """The open model's run of a system: E2 -> E2-deepseek-v4.1-flash, E2-rr100-medcpt -> E2-deepseek-...-rr100-
    medcpt, E4-b10-gpt-6-luna -> E4-b10-deepseek-v4.1-flash; baselines unchanged."""
    if system.startswith('E4-b'):
        return system.replace('gpt-6-luna', MODEL)
    for s in LLM_SYSTEMS:
        if system == s or system.startswith(s + '-'):
            return s + TAG + system[len(s):]
    return system


def p_value_tests():
    tests = {}
    for name, split, a, b, measure, group, sizes_of in fa.P_VALUE_TESTS:
        sizes = fa.set_sizes(renamed(sizes_of), split) if sizes_of else None
        tests[name] = fa.compare(split, fa.run(renamed(a), split), fa.run(renamed(b), split), measure, group, sizes)
    adjusted = holm({name: t['primary']['p_value'] for name, t in tests.items()})
    for name in tests:
        tests[name]['holm'] = adjusted[name]
    return tests


def h7_equivalence():
    comparisons = {}
    for b in ('B1', 'B3'):
        c = fa.compare('test', fa.run(renamed('E2' + fa.RERANKED), 'test'), fa.run(b + fa.RERANKED, 'test'),
                       'nDCG@10')
        comparisons[f'E2 - {b} (reranked)'] = {**c, 'equivalent': equivalent(c['primary'], fa.H7_MARGIN),
                                               'above_margin': c['primary']['ci_low'] > fa.H7_MARGIN}
    falsified = comparisons['E2 - B1 (reranked)']['above_margin']
    shown = all(c['equivalent'] for c in comparisons.values())
    verdict = ('falsified' if falsified else 'not falsified') + ('; equivalence shown' if shown else
                                                                  '; equivalence not shown')
    return comparisons, verdict


def h8_ratios():
    qrels = load_qrels('test')
    e2 = evaluate_run(fa.run(renamed('E2'), 'test'), qrels)['nDCG@10']
    ratios = {b: fa.ratio_with_interval(e2, evaluate_run(fa.run(f'E4-b{b}-{MODEL}', 'test'), qrels)['nDCG@10'])
              for b in (3, 5, 10)}
    return ratios, 'holds' if ratios[10]['ratio'] >= fa.H8_THRESHOLD else 'falsified'


def luna_verdicts():
    with open(os.path.join(fa.OUT, 'confirmatory.json'), encoding='utf-8') as f:
        return json.load(f)['verdicts']


def main():
    tests = p_value_tests()
    verdicts = fa.verdicts_from_p_values(tests)
    h7, verdicts['H7'] = h7_equivalence()
    h8, verdicts['H8'] = h8_ratios()
    result = {'model': MODEL, 'tests': tests, 'h7': h7, 'h8': {str(b): r for b, r in h8.items()},
              'verdicts': verdicts, 'luna_verdicts': luna_verdicts()}
    os.makedirs(fa.EXPLORATORY, exist_ok=True)
    with open(os.path.join(fa.EXPLORATORY, 'open_model.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=1)
    text = markdown(result)
    with open(os.path.join(fa.EXPLORATORY, 'open_model.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


def markdown(r):
    lines = [f'# The confirmatory tests with the open-weights model ({MODEL}), exploratory', '',
             'Same tests, rules and Holm family as results/analysis/confirmatory.md; only the LLM runs change. '
             "The verdicts of record stay GPT-6 Luna's.", '',
             '| test | n | A | B | A - B [95% CI] | p | Holm p | significant |', '|---|---|---|---|---|---|---|---|']
    for name, t in r['tests'].items():
        p = t['primary']
        lines.append(f'| {name} | {p["n"]} | {p["mean_a"]:.3f} | {p["mean_b"]:.3f} | {fa.interval(p)} | {p["p_value"]:.4f} | {t["holm"]["p_adjusted"]:.4f} | '
                     f'{"yes" if t["holm"]["reject"] else "no"} |')
    lines += ['', '## H7 (after MedCPT at N = 100, test; margin 0.03)', '',
              '| comparison | n | E2 | baseline | E2 - baseline [95% CI] | equivalent |', '|---|---|---|---|---|---|']
    for name, c in r['h7'].items():
        p = c['primary']
        lines.append(f'| {name} | {p["n"]} | {p["mean_a"]:.3f} | {p["mean_b"]:.3f} | {fa.interval(p)} | {"yes" if c["equivalent"] else "no"} |')
    lines += ['', '## H8 (E2 / agent nDCG@10, test, not reranked; threshold 0.80, primary budget 10)', '',
              '| budget | ratio [95% CI] | share of resamples below 0.80 |', '|---|---|---|']
    for b, x in r['h8'].items():
        lines.append(f'| {b} | {x["ratio"]:.3f} [{x["ci_low"]:.3f}, {x["ci_high"]:.3f}] | '
                     f'{x["share_below_threshold"]:.3f} |')
    lines += ['', '## Verdicts', '', f'| hypothesis | GPT-6 Luna (of record) | {MODEL} | same |', '|---|---|---|---|']
    for h in sorted(r['verdicts']):
        luna = r['luna_verdicts'].get(h, '')
        lines.append(f'| {h} | {luna} | {r["verdicts"][h]} | {"yes" if luna == r["verdicts"][h] else "no"} |')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
