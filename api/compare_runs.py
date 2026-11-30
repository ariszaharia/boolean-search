"""
Compares the C++ engine with Pyserini on the same queries.
The thresholds below MUST match results/pyserini_thresholds.md (written before the run).

Reads   results/pyserini_top100.tsv   and   results/engine_top100.tsv
        (lines: query_id <TAB> rank <TAB> doc_id <TAB> score)
Writes  results/pyserini_comparison.json  and prints a summary.

Run from the project folder:   python api/compare_runs.py
"""
import json
import os
import statistics
import sys

from common import K1, RESULTS, ROOT

sys.path.insert(0, ROOT)   # so that "harness" can be imported when this file is run directly
from harness.run_io import read_run   # noqa: E402

THRESHOLDS = {
    'mean_top10_overlap': 0.95,
    'share_queries_overlap_at_least_0.8': 0.90,
    'share_queries_same_top1': 0.90,
    'mean_spearman_top100': 0.95,
    'median_relative_score_difference_max': 0.02,
}
# Deviation 1 (see results/pyserini_thresholds.md): Lucene omits the (k1 + 1) factor of textbook BM25.
# The amended metric 4 divides the engine score by it before comparing.


def passes(name, value):
    """Whether a measured value meets its threshold: at most it for the *_max metric, at least it otherwise."""
    if value is None:
        return False
    if name.endswith('_max'):
        return value <= THRESHOLDS[name]
    return value >= THRESHOLDS[name]


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sxx * syy) ** 0.5


def spearman_on_common(engine, pyserini):
    """Spearman correlation over the documents present in both lists (each ranked inside the common set)."""
    engine_docs = [doc for doc, _ in engine]
    pyserini_docs = [doc for doc, _ in pyserini]
    common = set(engine_docs) & set(pyserini_docs)
    if len(common) < 3:
        return None
    engine_rank = {doc: i for i, doc in enumerate(d for d in engine_docs if d in common)}
    pyserini_rank = {doc: i for i, doc in enumerate(d for d in pyserini_docs if d in common)}
    docs = list(common)
    return pearson([engine_rank[d] for d in docs], [pyserini_rank[d] for d in docs])


def compare_query(query_id, engine, pyserini, score_diffs, scaled_diffs):
    """The per-query row; also adds the relative score differences of the shared top-10 documents."""
    engine10, pyserini10 = engine[:10], pyserini[:10]
    engine10_docs = [doc for doc, _ in engine10]
    pyserini10_docs = [doc for doc, _ in pyserini10]
    pyserini_score = dict(pyserini10)
    for doc, score in engine10:
        if doc in pyserini_score and pyserini_score[doc] != 0:
            p = pyserini_score[doc]
            score_diffs.append(abs(score - p) / abs(p))
            scaled_diffs.append(abs(score / (K1 + 1.0) - p) / abs(p))
    return {
        'query_id': query_id,
        'top10_overlap': len(set(engine10_docs) & set(pyserini10_docs)) / 10,
        'same_top1': bool(engine and pyserini and engine[0][0] == pyserini[0][0]),
        'spearman_top100': spearman_on_common(engine, pyserini),
        'engine_top10': engine10_docs, 'pyserini_top10': pyserini10_docs,
    }


def main():
    engine_path = os.path.join(RESULTS, 'engine_top100.tsv')
    pyserini_path = os.path.join(RESULTS, 'pyserini_top100.tsv')
    for path in (engine_path, pyserini_path):
        if not os.path.isfile(path):
            sys.exit(f'Missing {path}')
    engine, pyserini = read_run(engine_path), read_run(pyserini_path)

    query_ids = sorted(set(engine) & set(pyserini))
    only_engine, only_pyserini = set(engine) - set(pyserini), set(pyserini) - set(engine)
    if not query_ids:
        sys.exit('No query appears in both files.')
    print(f'Queries in both runs: {len(query_ids)}  '
          f'(only engine: {len(only_engine)}, only Pyserini: {len(only_pyserini)})')

    score_diffs, scaled_diffs = [], []
    per_query = [compare_query(q, engine[q], pyserini[q], score_diffs, scaled_diffs) for q in query_ids]

    spearmans = [r['spearman_top100'] for r in per_query if r['spearman_top100'] is not None]
    measured = {
        'mean_top10_overlap': statistics.mean(r['top10_overlap'] for r in per_query),
        'share_queries_overlap_at_least_0.8': sum(r['top10_overlap'] >= 0.8 for r in per_query) / len(per_query),
        'share_queries_same_top1': sum(r['same_top1'] for r in per_query) / len(per_query),
        'mean_spearman_top100': statistics.mean(spearmans) if spearmans else None,
        'median_relative_score_difference_max': statistics.median(score_diffs) if score_diffs else None,
    }
    passed = {name: passes(name, measured[name]) for name in THRESHOLDS}

    # The amended metric 4 replaces the pre-registered one; the other four stay.
    scaled_median = statistics.median(scaled_diffs) if scaled_diffs else None
    amended_passed = dict(passed)
    amended_passed['median_relative_score_difference_max'] = passes('median_relative_score_difference_max',
                                                                     scaled_median)

    worst = sorted(per_query, key=lambda r: r['top10_overlap'])[:10]
    out = {'n_queries': len(query_ids), 'thresholds': THRESHOLDS, 'measured': measured,
           'passed': passed, 'all_passed': all(passed.values()),
           'amended_metric4_median_relative_score_difference_scaled': scaled_median,
           'amended_all_passed': all(amended_passed.values()),
           'worst_10_by_overlap': worst, 'per_query': per_query}
    out_path = os.path.join(RESULTS, 'pyserini_comparison.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)

    print()
    for name in THRESHOLDS:
        value = measured[name]
        if value is None:
            print(f'[FAIL] {name}: no data')
            continue
        mark = 'PASS' if passed[name] else 'FAIL'
        direction = '<=' if name.endswith('_max') else '>='
        print(f'[{mark}] {name}: {value:.4f}  (needs {direction} {THRESHOLDS[name]})')
    print('\nOVERALL (pre-registered metrics):', 'PASS' if out['all_passed'] else 'FAIL')
    if scaled_median is not None:
        print(f'Amended metric 4 (engine score / (k1+1) vs Pyserini): median {scaled_median:.4f}  '
              f'-> OVERALL {"PASS" if out["amended_all_passed"] else "FAIL"}')
    print('\nWorst 5 queries by top-10 overlap:')
    for r in worst[:5]:
        print(f"  query {r['query_id']}: overlap {r['top10_overlap']:.1f}, spearman {r['spearman_top100']}")
    print(f'\nFull details: {out_path}')


if __name__ == '__main__':
    main()
