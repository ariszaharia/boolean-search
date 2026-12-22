"""
The C++ engine, called from Python. Every Boolean query goes through boolean_cli (cpp/src/boolean_cli.cpp):

    boolean_cli <corpus> <queries.tsv> <run.tsv> <sizes.tsv> <failures.tsv> [k] [bm25 | ssr]

which writes, for each query, its ranked top k, the size of its whole Boolean set, or why it could not be parsed.
"""
import os
import subprocess
import sys

from common import CORPUS, K, ROOT, WORK

BUILD = os.path.join(ROOT, 'cpp', 'build')
BOOLEAN_CLI = os.path.join(BUILD, 'boolean_cli.exe' if os.name == 'nt' else 'boolean_cli')
SEARCH_CLI = os.path.join(BUILD, 'search_cli.exe' if os.name == 'nt' else 'search_cli')

# The corpus every call uses unless it names one: SciFact, or the MS MARCO V2.1 index (a folder of shards) after
# use_corpus (api/rag24.py). Its doc ids are the engine's: SciFact's own ids, MS MARCO's positions 0, 1, 2, ...
active_corpus = CORPUS


def use_corpus(path):
    global active_corpus
    active_corpus = path


def write_query_file(path, pairs):
    with open(path, 'w', encoding='utf-8') as f:
        for qid, query in pairs:
            f.write(f'{qid}\t{query}\n')


def run_to_files(pairs, out_path, queries_file, k=K, ranking=None, corpus=None, quiet=False):
    """Runs [(query_id, query)] and writes the engine's three files: out_path (the run), and next to it
    <stem>_sizes.tsv (query_id <TAB> set size; a failed query has no line) and <stem>_failures.tsv (query_id <TAB>
    position <TAB> message). Returns (sizes path, failures path)."""
    if not os.path.isfile(BOOLEAN_CLI):
        sys.exit(f'Missing {BOOLEAN_CLI}. Build the engine first (cmake, see PROGRESS.md).')
    os.makedirs(WORK, exist_ok=True)
    write_query_file(queries_file, pairs)
    stem = os.path.splitext(out_path)[0]
    sizes_path, failures_path = stem + '_sizes.tsv', stem + '_failures.tsv'
    args = [BOOLEAN_CLI, corpus or active_corpus, queries_file, out_path, sizes_path, failures_path, str(k)]
    if ranking:
        args.append(ranking)
    subprocess.run(args, check=True, capture_output=quiet)
    return sizes_path, failures_path


def run_system(pairs, out_path, split, system, ranking=None):
    """A Boolean system's run (E0, E1, E2, E3): the engine's three files next to out_path, and what the run record
    says about them."""
    queries_file = os.path.join(WORK, f'boolean_queries_{system}_{split}.tsv')
    sizes_path, failures_path = run_to_files(pairs, out_path, queries_file, ranking=ranking)
    sizes = [int(size) for _, size in read_rows(sizes_path, 2)]
    n_failed = len(read_rows(failures_path, 1))
    return {'sizes_file': os.path.relpath(sizes_path, ROOT), 'failures_file': os.path.relpath(failures_path, ROOT),
            'n_ran': len(sizes), 'n_empty_set': sizes.count(0), 'n_failed': n_failed,
            'engine_binary': os.path.relpath(BOOLEAN_CLI, ROOT)}


def run(pairs, name, k=K, ranking=None, corpus=None):
    """Runs [(query_id, query)] with the engine's files in results/work/ (prefix name) and reads them back:
    {query_id: (ranked doc ids, set size, error message or None)}. A query that failed has ([], 0, its error)."""
    if not pairs:
        return {}
    out_path = os.path.join(WORK, f'{name}_run.tsv')
    sizes_path, failures_path = run_to_files(pairs, out_path, os.path.join(WORK, f'{name}_queries.tsv'), k, ranking,
                                             corpus, quiet=True)
    ranked = {}
    for qid, rank, doc in read_rows(out_path, 3):
        ranked.setdefault(qid, []).append((int(rank), doc))
    result = {qid: ([], 0, None) for qid, _ in pairs}
    for qid, size in read_rows(sizes_path, 2):
        result[qid] = ([doc for _, doc in sorted(ranked.get(qid, []))], int(size), None)
    for qid, _, message in read_rows(failures_path, 3, last_split=2):
        result[qid] = ([], 0, message)
    return result


def read_rows(path, n, last_split=None):
    """The first n tab-separated fields of every non-empty line (with last_split, the line is split only that
    many times, so the last field may contain tabs)."""
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                parts = line.rstrip('\n').split('\t', last_split) if last_split else line.rstrip('\n').split('\t')
                rows.append(parts[:n])
    return rows


def parse_errors(pairs):
    """{query_id: message} for the queries the engine cannot parse. Parsing does not depend on the documents, so
    the check runs on a one-document corpus, which takes a moment instead of loading SciFact."""
    corpus = os.path.join(WORK, 'parse_check_corpus.tsv')
    os.makedirs(WORK, exist_ok=True)
    with open(corpus, 'w', encoding='utf-8') as f:
        f.write('1\tx\n')
    return {qid: error for qid, (_, _, error) in run(pairs, 'parse_check', k=100, corpus=corpus).items() if error}


def set_sizes(pairs):
    """{query_id: size of the Boolean set on the corpus} for the queries the engine accepts."""
    return {qid: size for qid, (_, size, error) in run(pairs, 'relax', k=1).items() if error is None}


def full_sets(pairs):
    """{query_id: set of every matching doc id}: the engine with an unlimited top k."""
    result = run(pairs, 'combine', k=1_000_000)
    for qid, (docs, size, _) in result.items():
        assert size == len(docs), qid   # the whole set came back
    return {qid: set(docs) for qid, (docs, _, _) in result.items()}
