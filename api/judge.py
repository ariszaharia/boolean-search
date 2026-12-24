"""
Hole filling: an LLM grades the (topic, passage) pairs that runs retrieved but the judgments lack, with UMBRELA
(Upadhyay et al. 2024), the judge the TREC 2024 RAG track used for its grades: the zero-shot "bing" prompt of
github.com/castorini/umbrela at revision e2c4e4126bf7b568d9230008b465a58445cabc30, copied below word for word
(the recipe of the Vole paper's hole filling, github.com/claclark/TheVole UMBRELA.md), with UMBRELA's system message
and its rule for reading the grade from the answer. The model is GPT-6 Luna (Aris, 2026-12-22: OpenAI's listed
replacement for gpt-4o, which the track used and which OpenAI retires on 2027-01-14).

  holes        every pair in the top --depth (default 10) of the given runs that has no grade yet (official
               judgments; on rag24-test also the Vole paper's hole filling; and pairs already graded here), graded
               and appended to results/judgments/<split>_holes<judge>.tsv (topic, docid, grade); <judge> is empty
               for GPT-6 Luna and _<alias> for another judge (--model), which grades every hole on its own
  calibrate    a sample of pairs that have an official grade, the same number per grade (seed fixed), graded
               blind; prints and writes the agreement with the official grades (exact, relevant = grade >= 2,
               Cohen's kappa, confusion table) to results/judgments/<split>_calibration.json

The passage shown is the title and the segment (V2.1) or the passage (v1), the text the engine indexes. Every
answer is kept in results/judgments/<split>_<mode>.jsonl; calls are cached (results/llm_cache), so a rerun pays
nothing twice.

    python api/judge.py holes --split rag24-test --runs "results/runs/E*_rag24-test.tsv"
    python api/judge.py calibrate --split rag24-test --n 300
"""
import argparse
import collections
import datetime
import glob
import hashlib
import json
import os
import random
import re
import sys

from collections_for import web_collection
from common import RESULTS, ROOT, git_state
from llm import LLM, MODELS

UMBRELA_REVISION = 'e2c4e4126bf7b568d9230008b465a58445cabc30'
SYSTEM = 'You are a helpful assistant.'
PROMPT = (   # three lines end with a space in UMBRELA's template; kept explicit so no editor strips them
    'Given a query and a passage, you must provide a score on an integer scale of 0 to 3 with the following meanings:\n'
    '0 = represent that the passage has nothing to do with the query, \n'
    '1 = represents that the passage seems related to the query but does not answer it, \n'
    '2 = represents that the passage has some answer for the query, but the answer may be a bit unclear, or hidden '
    'amongst extraneous information and \n'
    '3 = represents that the passage is dedicated to the query and contains the exact answer.\n'
    '\n'
    'Important Instruction: Assign category 1 if the passage is somewhat related to the topic but not completely, '
    'category 2 if passage presents something very important related to the entire topic but also has some extra '
    'information and category 3 if the passage only and entirely refers to the topic. If none of the above '
    'satisfies give it category 0.\n'
    '\n'
    'Query: {query}\n'
    'Passage: {passage}\n'
    '\n'
    'Split this problem into steps:\n'
    'Consider the underlying intent of the search.\n'
    'Measure how well the content matches a likely intent of the query (M).\n'
    'Measure how trustworthy the passage is (T).\n'
    'Consider the aspects above and the relative importance of each, and decide on a final score (O). Final score '
    'must be an integer value only.\n'
    'Do not provide any code in result. Provide each score in the format of: ##final score: score without providing '
    'any reasoning.')
MAX_TOKENS = 100   # UMBRELA's default

# UMBRELA's patterns (utils/common_utils.py, parse_fewshot_response), in its order; the last match of the first
# pattern that matches gives the grade; no match: grade 0, counted as invalid.
PATTERNS = [
    r'"o"\s*[:-=]?\s*(0|1|2|3)', r"\'o\'\s*[:-=]?\s*(0|1|2|3)", r"o\s*[:-=]?\s*(0|1|2|3)",
    r'"overall_score"\s*[:-=]?\s*(0|1|2|3)', r'"overall"\s*[:-=]?\s*(0|1|2|3)',
    r'"overall score"\s*[:-=]?\s*(0|1|2|3)', r'"final score"\s*[:-=]?\s*(0|1|2|3)',
    r"final score\s*[:-=]?\s*(0|1|2|3)", r"final score is (0|1|2|3)", r'"final_score"\s*[:-=]?\s*(0|1|2|3)',
    r'"score"\s*[:-=]?\s*(0|1|2|3)', r'"o_score"\s*[:-=]?\s*(0|1|2|3)', r"output score is (0|1|2|3)",
    r"score is (0|1|2|3)", r"score of\s+(0|1|2|3)",
    r"assign(?:ing)?\s+(?:it\s+)?(?:a\s+)?score of\s+(0|1|2|3)",
    r"conclude(?:s|d)?\s+with\s+(?:a\s+)?score of\s+(0|1|2|3)",
    r"give(?:n)?\s+(?:it\s+)?(?:a\s+)?score of\s+(0|1|2|3)",
    r"i (?:would )?(?:give|assign)\s+(?:it\s+)?(?:a\s+)?score of\s+(0|1|2|3)", r"score:\s*(0|1|2|3)",
    r"[a-zA-Z]+\s+is\s+(0|1|2|3)\s", r"relevance category\s*[:-=]?\s*(0|1|2|3)",
    r"relevance category\s*[:-=]?\s*(0|1|2|3)", r"relevance category is (0|1|2|3)",
    r"it falls into the category (0|1|2|3)", r"category\s*(0|1|2|3)", r"relevance category (0|1|2|3)",
    r"relevance category for this passage would be (0|1|2|3)", r"the relevance category would be (0|1|2|3)",
    r"\n*(0|1|2|3)",
]
JUDGMENTS = os.path.join(RESULTS, 'judgments')
V21 = os.environ.get('MSMARCO_V21', os.path.join(ROOT, '..', 'msmarco_data', 'v21'))
VOLE_QRELS = os.path.join(V21, 'vole', 'combined.man86.qrels')


def grade_of(answer):
    """(grade, valid) from an answer, as UMBRELA reads it (it lowercases the answer first)."""
    text = answer.strip().lower()
    for pattern in PATTERNS:
        matched = None
        for m in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE | re.DOTALL):
            matched = m
        if matched:
            return int(matched.group(1)), True
    return 0, False


def prompt_sha256():
    return hashlib.sha256((SYSTEM + '\n' + PROMPT).encode('utf-8')).hexdigest()


def topics(split):
    from common import load_queries
    return {qid: text for qid, text, _ in load_queries(split)}


def suffix(model):
    """The judge's part of the file names: none for GPT-6 Luna (the first judge; its files keep their names),
    '_<alias>' for any other (DeepSeek V4.1 Flash became the main judge on 2026-12-24, Aris: the professor wants the
    results not to rest on a closed-source model). Each judge grades every hole itself, apart from the others."""
    return '' if model == 'gpt-6-luna' else '_' + model


def known_grades(split, model='gpt-6-luna'):
    """{(topic, doc)} that already have a grade: official, the Vole paper's (rag24-test), this judge's own."""
    sys.path.insert(0, ROOT)
    from harness.data import load_qrels
    known = {(q, d) for q, docs in load_qrels(split).items() for d in docs}
    if split == 'rag24-test' and os.path.isfile(VOLE_QRELS):
        with open(VOLE_QRELS, encoding='utf-8') as f:
            known |= {(p[0], p[2]) for p in (line.split() for line in f) if len(p) == 4}
    ours = os.path.join(JUDGMENTS, f'{split}_holes{suffix(model)}.tsv')
    if os.path.isfile(ours):
        with open(ours, encoding='utf-8') as f:
            known |= {tuple(line.split('\t')[:2]) for line in f if line.strip()}
    return known


def passage(split, doc):
    web = web_collection(split)
    if split.startswith('rag24-'):
        return web.text_of(doc)
    return web.store().get(int(doc))


def grade_pairs(pairs, split, llm, log_path):
    """[(topic, doc)] -> {(topic, doc): grade}; every answer appended to log_path."""
    questions = topics(split)
    grades = {}
    with open(log_path, 'a', encoding='utf-8', newline='\n') as log:
        for n, (qid, doc) in enumerate(pairs, start=1):
            text = PROMPT.format(query=questions[qid], passage=passage(split, doc))
            answer = llm.chat([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}])
            grade, valid = grade_of(answer)
            grades[(qid, doc)] = grade
            log.write(json.dumps({'topic': qid, 'docid': doc, 'grade': grade, 'valid': valid, 'answer': answer},
                                 ensure_ascii=False) + '\n')
            if n % 50 == 0:
                print(f'  {n} / {len(pairs)} graded ({llm.summary()})', flush=True)
    return grades


def holes(args, llm):
    known = known_grades(args.split, args.model)
    paths = sorted({p for pattern in args.runs for p in glob.glob(os.path.join(ROOT, pattern))
                    if not p.endswith(('_sizes.tsv', '_failures.tsv'))})
    if not paths:
        sys.exit(f'No run matches {args.runs}')
    only = None
    if args.topics_from:
        with open(os.path.join(ROOT, args.topics_from), encoding='utf-8') as f:
            only = {line.split('\t', 1)[0] for line in f if line.strip()}
    pairs, seen = [], set()
    for path in paths:
        with open(path, encoding='utf-8') as f:
            for line in f:
                qid, rank, doc, _ = line.rstrip('\n').split('\t')
                if only is not None and qid not in only:
                    continue
                if int(rank) <= args.depth and (qid, doc) not in known and (qid, doc) not in seen:
                    seen.add((qid, doc))
                    pairs.append((qid, doc))
    print(f'{len(paths)} runs, top {args.depth}: {len(pairs)} pairs without a grade')
    for p in paths:
        print('  ', os.path.relpath(p, ROOT))
    tag = suffix(args.model)
    grades = grade_pairs(pairs, args.split, llm, os.path.join(JUDGMENTS, f'{args.split}_holes{tag}.jsonl'))
    with open(os.path.join(JUDGMENTS, f'{args.split}_holes{tag}.tsv'), 'a', encoding='utf-8', newline='\n') as f:
        for (qid, doc), grade in grades.items():
            f.write(f'{qid}\t{doc}\t{grade}\n')
    counts = collections.Counter(grades.values())
    print(f'Graded {len(grades)} pairs: ' + ', '.join(f'grade {g}: {counts[g]}' for g in range(4)))
    return {'runs': [os.path.relpath(p, ROOT) for p in paths], 'depth': args.depth, 'pairs': len(pairs),
            'topics_from': args.topics_from,
            'grades': {g: counts[g] for g in range(4)}}


def cohen_kappa(a, b):
    labels = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    expected = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def calibrate(args, llm):
    sys.path.insert(0, ROOT)
    from harness.data import load_qrels
    qrels = load_qrels(args.split)
    by_grade = collections.defaultdict(list)
    for q, docs in sorted(qrels.items()):
        for d, g in sorted(docs.items()):
            by_grade[g].append((q, d))
    rng = random.Random(20261224)
    sample = []
    for g in sorted(by_grade):
        pool = by_grade[g]
        if args.split.startswith('rag24-'):   # the placeholder id judged in the track is not a real segment
            pool = [p for p in pool if p[1] != 'msmarco_v2.1_doc_01_23#45_67']
        sample += rng.sample(pool, min(args.n // len(by_grade), len(pool)))
    rng.shuffle(sample)
    grades = grade_pairs(sample, args.split, llm,
                         os.path.join(JUDGMENTS, f'{args.split}_calibration{suffix(args.model)}.jsonl'))
    official = [qrels[q][d] for q, d in sample]
    ours = [grades[(q, d)] for q, d in sample]
    rel_off, rel_ours = [g >= 2 for g in official], [g >= 2 for g in ours]
    confusion = {o: {p: sum(1 for x, y in zip(official, ours) if x == o and y == p) for p in range(4)}
                 for o in range(4)}
    result = {'n': len(sample), 'per_grade': args.n // len(by_grade),
              'exact_agreement': sum(x == y for x, y in zip(official, ours)) / len(sample),
              'kappa_grades': cohen_kappa(official, ours),
              'relevant_agreement': sum(x == y for x, y in zip(rel_off, rel_ours)) / len(sample),
              'kappa_relevant': cohen_kappa(rel_off, rel_ours),
              'mean_official': sum(official) / len(official), 'mean_ours': sum(ours) / len(ours),
              'confusion_official_rows_ours_columns': confusion}
    print(f"Exact agreement {result['exact_agreement']:.3f} (kappa {result['kappa_grades']:.3f}); relevant "
          f"(grade >= 2) agreement {result['relevant_agreement']:.3f} (kappa {result['kappa_relevant']:.3f}); "
          f"mean grade official {result['mean_official']:.2f}, ours {result['mean_ours']:.2f}")
    print('official \\ ours  0    1    2    3')
    for o in range(4):
        print(f'        {o}       ' + ' '.join(f'{confusion[o][p]:4d}' for p in range(4)))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['holes', 'calibrate'])
    ap.add_argument('--split', required=True, choices=['rag24-dev', 'rag24-test', 'dl19', 'dl20'])
    ap.add_argument('--runs', nargs='+', default=[], help='holes: run files (globs, relative to the repository)')
    ap.add_argument('--depth', type=int, default=10)
    ap.add_argument('--topics-from', help='holes: only the topics of this run file (e.g. a development sample)')
    ap.add_argument('--n', type=int, default=300, help='calibrate: pairs in all (the same number per grade)')
    ap.add_argument('--model', default='gpt-6-luna', choices=sorted(MODELS))
    ap.add_argument('--max-cost', type=float, required=True)
    ap.add_argument('--development', action='store_true', help='count against the development spending limit')
    args = ap.parse_args()
    web = web_collection(args.split)
    if web is None:
        sys.exit('The judge is for the web splits only.')
    os.makedirs(JUDGMENTS, exist_ok=True)
    commit, dirty = git_state()
    llm = LLM(args.model, prompt_sha256(), 1, args.max_cost, development=args.development, max_tokens=MAX_TOKENS)
    try:
        result = holes(args, llm) if args.mode == 'holes' else calibrate(args, llm)
    finally:
        print(llm.summary())
    record = {'mode': args.mode, 'split': args.split, **result, 'model_alias': args.model,
              'model': MODELS[args.model]['model'], 'model_version': MODELS[args.model]['version'],
              'request_settings': llm.settings, 'umbrela_revision': UMBRELA_REVISION, 'prompt': 'qrel_zeroshot_bing',
              'prompt_sha256': prompt_sha256(), 'model_calls': llm.calls, 'cache_hits': llm.cache_hits,
              'cost_usd': round(llm.cost, 4), 'git_commit': commit, 'git_dirty': dirty,
              'run_at': datetime.datetime.now().isoformat(timespec='seconds')}
    with open(os.path.join(JUDGMENTS, f'{args.split}_{args.mode}{suffix(args.model)}_runs.jsonl'), 'a', encoding='utf-8',
              newline='\n') as f:
        f.write(json.dumps(record) + '\n')


if __name__ == '__main__':
    main()
