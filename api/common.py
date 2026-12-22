"""
What every script shares: where things are, how text is split into words, how queries and documents are read,
fingerprints and git information for the run records, and the Lucene (Pyserini) index used by B1.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

from greek import greek_to_names

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CORPUS = os.path.join(ROOT, 'data', 'scifact.tsv')
RESULTS = os.path.join(ROOT, 'results')
RUNS = os.path.join(RESULTS, 'runs')
WORK = os.path.join(RESULTS, 'work')          # caches and temporary files, not committed
K = 100                                       # every run keeps the top 100 per query (the larger pool, N = 100)
K1, B = 1.2, 0.75                             # BM25 parameters of B1, B2 and the engine


# --- Text ---

def words_of(text):
    """Same rule as the C++ tokenizer: lowercase, split on every non-alphanumeric character.
    Greek letters become their names first, as in the corpus (no change for text that already went through
    api/prep_queries.py)."""
    return re.findall(r'[a-z0-9]+', greek_to_names(text).lower())


# --- Queries and documents ---

RAG24_SPLITS = ('rag24-dev', 'rag24-test')   # MS MARCO V2.1, TREC 2024 RAG topics (api/prep_rag24.py)
TRECDL_SPLITS = ('dl19', 'dl20')             # MS MARCO v1 passages, TREC Deep Learning 2019/2020 (api/prep_trecdl.py)


def queries_path(split):
    if split == 'targeted':
        return os.path.join(ROOT, 'data', 'targeted', 'queries.tsv')
    if split in RAG24_SPLITS:
        return os.path.join(ROOT, 'data', 'rag24', f'topics_{split.split("-")[1]}.tsv')
    if split in TRECDL_SPLITS:
        return os.path.join(ROOT, 'data', 'trecdl', f'topics_{split}.tsv')
    return os.path.join(ROOT, 'data', f'scifact_queries_{split}.tsv')


def load_queries(split, limit=None):
    """[(query_id, text, [words])] in file order. SciFact files: query_id <TAB> text, no header. The targeted
    set (data/targeted/queries.tsv, frozen): a header line, and the text in the column named text."""
    path = queries_path(split)
    if not os.path.isfile(path):
        sys.exit(f'Missing {path}. Run api/prep_queries.py (SciFact), api/prep_rag24.py (MS MARCO V2.1) or '
                 'api/prep_trecdl.py (MS MARCO v1) first.')
    with open(path, encoding='utf-8') as f:
        lines = [line.rstrip('\r\n').split('\t') for line in f if line.strip()]
    if split == 'targeted':
        header, lines = lines[0], lines[1:]
        pairs = [(row[header.index('query_id')], row[header.index('text')]) for row in lines]
    else:
        pairs = [(row[0], '\t'.join(row[1:])) for row in lines]
    queries = [(qid, text, words_of(text)) for qid, text in pairs if words_of(text)]
    return queries[:limit] if limit else queries


def load_documents():
    """{doc_id: text} of data/scifact.tsv, in file order (ids increasing)."""
    documents = {}
    with open(CORPUS, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\r\n')
            if '\t' in line:
                doc_id, text = line.split('\t', 1)
                documents[doc_id] = text
    return documents


# --- Fingerprints and git, for the run records ---

def file_sha256(path):
    """Fingerprint of a text file, the same on Windows and Linux: Windows line endings (CRLF, which git writes on
    this laptop) count as Linux ones (LF, as git stores the file and as Colab sees it). Since 2026-10-28; earlier
    run files recorded the fingerprint of the Windows copy (data/scifact.tsv: 7865b98e..., now 8003e6c7...)."""
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read().replace(b'\r\n', b'\n')).hexdigest()


def corpus_sha256():
    """Fingerprint of data/scifact.tsv. Every cache built from the corpus is reused only if it matches."""
    return file_sha256(CORPUS)


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def git_dirty():
    """True if tracked files differ from the commit, so git_commit alone does not give the code that ran.
    results/ is left out: it holds outputs, which earlier runs change (that is not uncommitted code or data)."""
    try:
        return bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no', '--', '.',
                                    ':(exclude)results'], cwd=ROOT,
                                   capture_output=True, text=True, check=True).stdout.strip())
    except Exception:  # noqa: BLE001
        return None


def git_state():
    """(commit, dirty), read before a run starts; warns if the code has uncommitted changes."""
    commit, dirty = git_commit(), git_dirty()
    if dirty:
        print('WARNING: uncommitted changes to tracked files; the run will not match its git commit exactly.')
    return commit, dirty


def write_json(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)


# --- The Lucene index (B1, the engine check, the leakage probe) ---

JSONL_DIR = os.path.join(WORK, 'jsonl')
INDEX_DEFAULT = os.path.join(WORK, 'lucene_index_default')   # stemmed (B1); the unstemmed one is lucene_index


def index_is_current(index_dir):
    """True if index_dir exists and was built from the current corpus (its stamp file says so)."""
    stamp = index_dir + '.corpus_sha256'
    if not (os.path.isdir(index_dir) and os.listdir(index_dir) and os.path.isfile(stamp)):
        return False
    with open(stamp, encoding='utf-8') as f:
        return f.read().strip() == corpus_sha256()


def write_jsonl():
    os.makedirs(JSONL_DIR, exist_ok=True)
    path = os.path.join(JSONL_DIR, 'docs.jsonl')
    documents = load_documents()
    with open(path, 'w', encoding='utf-8') as fout:
        for doc_id, text in documents.items():
            fout.write(json.dumps({'id': doc_id, 'contents': text}) + '\n')
    print(f'Wrote {len(documents)} documents to {path}')


def build_lucene_index(index_dir, extra_args):
    """Builds a Lucene index from data/scifact.tsv into index_dir, unless the one there is current.
    A stale index (built from another version of the corpus, or without a stamp) is deleted and rebuilt."""
    if index_is_current(index_dir):
        print(f'Reusing {index_dir} (built from the current corpus)')
        return
    if os.path.isdir(index_dir):
        print(f'Deleting {index_dir}: not built from the current corpus')
        shutil.rmtree(index_dir)
    write_jsonl()
    cmd = [sys.executable, '-m', 'pyserini.index.lucene',
           '--collection', 'JsonCollection',
           '--input', JSONL_DIR,
           '--index', index_dir,
           '--generator', 'DefaultLuceneDocumentGenerator',
           '--threads', '1',
           '--storePositions', '--storeDocvectors', '--storeRaw'] + extra_args
    print('Building the index:\n  ' + ' '.join(cmd))
    subprocess.run(cmd, check=True)
    with open(index_dir + '.corpus_sha256', 'w', encoding='utf-8') as f:
        f.write(corpus_sha256() + '\n')


def bm25_searcher(k1=K1, b=B):
    """A Pyserini searcher on the stemmed index (Pyserini's default analyzer: Porter stemming, stopwords removed),
    built first if needed. Its query analyzer is the one the index was built with."""
    # No -stemmer and no -keepStopwords: Pyserini's default analyzer. Rebuilt if the corpus changed.
    build_lucene_index(INDEX_DEFAULT, [])
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher(INDEX_DEFAULT)
    searcher.set_bm25(k1, b)
    return searcher
