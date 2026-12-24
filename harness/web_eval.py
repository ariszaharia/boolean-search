"""
Scores every run of a web split (MS MARCO: rag24-test, rag24-dev, dl19, dl20) found in results/runs, with ir_measures
through harness/metrics.py: nDCG@10, nDCG@20 (the paper's and the track's), R@100 with grade 2 or more as relevant
(MS MARCO's grades 0-3: TREC DL counts 2 and 3 as relevant), and Judged@10 (the share of the top 10 that has a grade;
an unjudged passage counts as not relevant, so a low Judged@10 means the nDCG is a lower bound).

rag24-test is scored with the official UMBRELA grades, and with holes filled, once per hole-filling judge (JUDGES,
the main one first): the official grades first, then the Vole paper's hole-filling grades (combined.man86.qrels of
github.com/claclark/TheVole, in MSMARCO_V21/vole), then that judge's (results/judgments/rag24-test_holes*.tsv, when
it exists), the first grade of a (topic, passage) pair winning.

    python -m harness.web_eval --split rag24-test
Writes results/analysis/web_<split>.md and .json.
"""
import argparse
import glob
import json
import os

from .data import ROOT, load_qrels, scorable_queries
from .metrics import evaluate_run, means
from .run_io import read_run, run_name

MEASURES = ['nDCG@10', 'nDCG@20', 'R(rel=2)@100', 'Judged@10']
WEB_SPLITS = ('rag24-test', 'rag24-dev', 'dl19', 'dl20')
RUNS = os.path.join(ROOT, 'results', 'runs')
OUT = os.path.join(ROOT, 'results', 'analysis')
V21 = os.environ.get('MSMARCO_V21', os.path.join(ROOT, '..', 'msmarco_data', 'v21'))
VOLE_QRELS = os.path.join(V21, 'vole', 'combined.man86.qrels')
JUDGMENTS = os.path.join(ROOT, 'results', 'judgments')
# Hole-filling judges (api/judge.py), main first. Aris, 2026-12-24: the judge must be open (the professor wants the
# results not to rest on a closed-source model) and neither of the agent's two models (DeepSeek, Luna); of three
# candidates calibrated on 300 rag24-dev pairs, Mistral 5 Flash (relevant agreement 0.883, mean grade 1.48 vs the
# official 1.50, so not more lenient) is the main judge and GLM-5.3 (0.890, 1.56) the check; GPT-6 Luna (the first
# judge, closed, also one of the agent's models) is kept for comparison.
JUDGES = [('Mistral', 'rag24-test_holes_mistral-5-flash.tsv'), ('GLM', 'rag24-test_holes_glm-5.3.tsv'),
          ('Luna', 'rag24-test_holes.tsv')]
# Reference runs read from outside the repository (not systems of the thesis): the Vole paper's published run.
EXTERNAL = {'rag24-test': {'Vole (paper)': os.path.join(V21, 'vole', 'vole.man86.run')}}
# Runs that are not systems of the thesis are left out of the tables (the B1-lit check is reported apart).
ORDER = ['B1', 'B2', 'B3', 'E0', 'E1', 'E2', 'E3', 'E4-b3', 'E4-b5', 'E4-b10']


def read_trec_qrels(path):
    """A four-column TREC qrels file (topic iteration doc grade) -> {topic: {doc: grade}}."""
    qrels = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                qrels.setdefault(parts[0], {})[parts[2]] = int(parts[3])
    return qrels


def read_trec_run(path):
    """A six-column TREC run file -> {topic: [(doc, score)]} in rank order."""
    rows = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            q, _, d, rank, score, _ = line.split()
            rows.setdefault(q, []).append((int(rank), d, float(score)))
    return {q: [(d, s) for _, d, s in sorted(items)] for q, items in rows.items()}


def merged(*sources):
    """The first grade of every (topic, doc) pair, sources in priority order, restricted to the first's topics."""
    out = {q: dict(docs) for q, docs in sources[0].items()}
    for source in sources[1:]:
        for q, docs in source.items():
            if q in out:
                for d, g in docs.items():
                    out[q].setdefault(d, g)
    return out


def qrel_sets(split):
    official = load_qrels(split)
    sets = {'official': official}
    if split == 'rag24-test' and os.path.isfile(VOLE_QRELS):
        from .data import read_qrels
        vole = read_trec_qrels(VOLE_QRELS)
        for judge, name in JUDGES:
            path = os.path.join(JUDGMENTS, name)
            if os.path.isfile(path):
                sets[f'holes filled, judge {judge}'] = merged(official, vole, read_qrels(path))
    return sets


def sort_key(name):
    base = name.split('-')[0] if not name.startswith('E4-') else '-'.join(name.split('-')[:2])
    return (ORDER.index(base) if base in ORDER else len(ORDER), name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True, choices=WEB_SPLITS)
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(RUNS, f'*_{args.split}.tsv')))
    paths = [p for p in paths if not p.endswith(('_sizes.tsv', '_failures.tsv'))]
    results = {}
    lines = [f'# Web runs on {args.split}', '',
             'Relevant = grade 2 or 3 for recall; nDCG uses the grades 0-3. Judged@10: share of the top 10 with a '
             'grade (unjudged counts as not relevant).', '']
    for label, qrels in qrel_sets(args.split).items():
        n = len(scorable_queries(qrels))
        lines += [f'## {label} ({n} topics)', '', '| run | ' + ' | '.join(MEASURES) + ' |',
                  '|---|' + '---|' * len(MEASURES)]
        results[label] = {}
        for path in sorted(paths, key=lambda p: sort_key(run_name(p, args.split))):
            name = run_name(path, args.split)
            scores = means(evaluate_run(read_run(path), qrels, MEASURES))
            results[label][name] = scores
            lines.append(f'| {name} | ' + ' | '.join(f'{scores[m]:.4f}' for m in MEASURES) + ' |')
        for name, path in EXTERNAL.get(args.split, {}).items():
            if os.path.isfile(path):
                scores = means(evaluate_run(read_trec_run(path), qrels, MEASURES))
                results[label][name] = scores
                lines.append(f'| {name} | ' + ' | '.join(f'{scores[m]:.4f}' for m in MEASURES) + ' |')
        lines.append('')
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f'web_{args.split}.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))
    with open(os.path.join(OUT, f'web_{args.split}.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(results, f, indent=1)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
