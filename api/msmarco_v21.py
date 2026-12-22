"""
MS MARCO V2.1 (segmented), the corpus of the TREC 2024 RAG track, as in Clarke & Smucker (arXiv 2607.11362): 113.5
million segments, too many for the engine in memory. One pass over the downloaded tar (about 60 json.gz files)
  - feeds the engine's shard builder (cpp/build/build_shards_cli) with  id <TAB> title segment,  ids 0, 1, 2, ...
    in the order of the tar, prepared as SciFact is (api/prep_scifact.py: one line, Greek letters as names);
  - writes the texts to a store that can be read one segment at a time (the agent, the reranker and the judge read
    texts): blocks of 64 segments, each compressed with zlib, and the offset of every block;
  - writes the id of every segment that appears in the judgments (qrels), for why-not and the checks.
Headings are not indexed (Anserini indexes url, title, headings and segment): every segment repeats its whole
document's headings, which would make the index about 60% larger, more than the laptop's disk holds.

    python api/msmarco_v21.py prepare            # everything (hours); run it again to continue a stopped build
    python api/msmarco_v21.py prepare --limit 100000 --out <folder>   # a trial on the first segments

The files go to MSMARCO_V21 (the environment variable, or msmarco_data/v21 next to the repository).
"""
import argparse
import array
import gzip
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import zlib

from common import ROOT
from greek import greek_to_names

DATA = os.environ.get('MSMARCO_V21', os.path.join(ROOT, '..', 'msmarco_data', 'v21'))
TAR = os.path.join(DATA, 'msmarco_v2.1_doc_segmented.tar')
TOPICS = os.path.join(DATA, 'topics')
BUILD_SHARDS = os.path.join(ROOT, 'cpp', 'build', 'build_shards_cli.exe' if os.name == 'nt' else 'build_shards_cli')

BLOCK = 64                      # segments per compressed block of the text store
PER_SHARD = 4_000_000           # segments per index shard (about 6 GB of memory while one is built)
GREEK = re.compile('[\u0370-\u03ff]')
DOCID = re.compile(r'"docid":\s*"([^"]+)"')


def index_text(title, segment):
    """The text the engine indexes: title and segment, on one line, Greek letters as names (as SciFact)."""
    text = f'{title} {segment}'.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ')
    return greek_to_names(text) if GREEK.search(text) else text


def judged_docids():
    """Every segment named in the TREC 2024 RAG judgments (NIST and UMBRELA)."""
    docids = set()
    for name in ('qrels.rag24.test.txt', 'qrels.rag24.test-umbrela-all.txt'):
        with open(os.path.join(TOPICS, name), encoding='utf-8') as f:
            for line in f:
                parts = line.split()
                if len(parts) == 4:
                    docids.add(parts[2])
    return docids


def tar_lines(tar_path):
    """(member name, json line) for every segment of the tar, in its order."""
    with tarfile.open(tar_path, 'r|') as tar:
        for member in tar:
            if not member.name.endswith('.json.gz'):
                continue
            with gzip.open(tar.extractfile(member), 'rt', encoding='utf-8') as f:
                for line in f:
                    yield os.path.basename(member.name), line


class TextStoreWriter:
    """Appends blocks to texts.bin and their end offsets to offsets.bin (which starts with 0), as it goes, so that
    a stopped build can continue (truncate)."""

    def __init__(self, folder, blocks_done):
        texts_path, offsets_path = os.path.join(folder, 'texts.bin'), os.path.join(folder, 'offsets.bin')
        offsets = array.array('Q')
        if blocks_done:
            with open(offsets_path, 'rb') as f:
                offsets.frombytes(f.read(8 * (blocks_done + 1)))
        else:
            offsets.append(0)
        with open(offsets_path, 'wb') as f:
            offsets.tofile(f)
        with open(texts_path, 'ab') as f:
            f.truncate(offsets[-1])
        self.end = offsets[-1]
        self.texts = open(texts_path, 'ab')
        self.offsets = open(offsets_path, 'ab')
        self.pending = []

    @staticmethod
    def complete_blocks(folder):
        """How many blocks are fully on disk (both their bytes and their offset)."""
        texts_path, offsets_path = os.path.join(folder, 'texts.bin'), os.path.join(folder, 'offsets.bin')
        if not os.path.isfile(offsets_path) or not os.path.isfile(texts_path):
            return 0
        offsets = array.array('Q')
        with open(offsets_path, 'rb') as f:
            data = f.read()
        offsets.frombytes(data[:len(data) - len(data) % 8])
        size = os.path.getsize(texts_path)
        blocks = 0
        while blocks + 1 < len(offsets) and offsets[blocks + 1] <= size:
            blocks += 1
        return blocks

    def add(self, docid, record):
        self.pending.append(json.dumps([docid, record.get('url', ''), record.get('title', ''),
                                        record.get('segment', '')], ensure_ascii=False))
        if len(self.pending) == BLOCK:
            self.flush()

    def flush(self):
        if self.pending:
            block = zlib.compress('\n'.join(self.pending).encode('utf-8', 'replace'), 6)
            self.texts.write(block)
            self.end += len(block)
            self.offsets.write(array.array('Q', [self.end]).tobytes())
            self.pending = []

    def close(self):
        self.flush()
        self.texts.close()
        self.offsets.close()


class TextStore:
    """The texts of the segments by engine id: get(i) -> {'docid', 'url', 'title', 'segment'}."""

    def __init__(self, folder=os.path.join(DATA, 'texts')):
        self.offsets = array.array('Q')
        with open(os.path.join(folder, 'offsets.bin'), 'rb') as f:
            self.offsets.frombytes(f.read())
        self.texts = open(os.path.join(folder, 'texts.bin'), 'rb')
        self.cached_block, self.cached = None, None

    def __len__(self):
        return 0 if not self.offsets else (len(self.offsets) - 1) * BLOCK   # an upper bound: the last block may be short

    def get(self, i):
        block, row = divmod(int(i), BLOCK)
        if block != self.cached_block:
            start, end = self.offsets[block], self.offsets[block + 1]
            self.texts.seek(start)
            self.cached = zlib.decompress(self.texts.read(end - start)).decode('utf-8').split('\n')
            self.cached_block = block
        docid, url, title, segment = json.loads(self.cached[row])
        return {'docid': docid, 'url': url, 'title': title, 'segment': segment}


def keep_awake():
    """Asks Windows not to sleep for lack of activity while the build runs (closing the lid still does: the
    build then pauses, and goes on when the laptop wakes)."""
    if os.name == 'nt':
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def prepare(args):
    """One pass over the tar. A build that was stopped continues after its last complete shard: the text store
    and the judged list are cut back to that point, and the tar is read again from the start up to there (it
    cannot be read from the middle), without indexing what is already done."""
    out = args.out or DATA
    shards = os.path.join(out, 'index')
    texts = os.path.join(out, 'texts')
    judged_path = os.path.join(out, 'judged_ids.tsv')
    manifest_path = os.path.join(out, 'manifest.json')
    if args.per_shard % BLOCK:
        sys.exit(f'--per-shard must be a multiple of {BLOCK}')
    if os.path.exists(manifest_path) and not args.force:
        sys.exit(f'{out} already holds a finished build (manifest.json); --force to build again')
    os.makedirs(texts, exist_ok=True)
    os.makedirs(shards, exist_ok=True)
    if args.force:
        for folder in (shards, texts):
            for name in os.listdir(folder):
                os.remove(os.path.join(folder, name))
        for path in (judged_path, manifest_path):
            if os.path.exists(path):
                os.remove(path)

    # Where to continue: after the last complete shard that the text store also covers.
    for name in os.listdir(shards):
        if name.endswith('.part'):
            os.remove(os.path.join(shards, name))   # a shard whose writing was cut
    done = 0
    while os.path.isfile(os.path.join(shards, f'shard_{done:04d}.lxs')):
        done += 1
    if args.no_index:
        done = 0
    done = min(done, TextStoreWriter.complete_blocks(texts) * BLOCK // args.per_shard)
    for name in os.listdir(shards):
        if name.endswith('.lxs') and int(name[6:10]) >= done:
            os.remove(os.path.join(shards, name))
    skip = done * args.per_shard
    if skip:
        print(f'Continuing after shard {done - 1}: skipping the first {skip:,} segments', file=sys.stderr, flush=True)

    # The judged list is written again from the start (a stopped build may have lost its last lines).
    judged = judged_docids()
    keep_awake()
    judged_file = open(judged_path, 'w', encoding='utf-8')
    judged_found = 0

    builder = None
    if not args.no_index:
        if not os.path.isfile(BUILD_SHARDS):
            sys.exit(f'Missing {BUILD_SHARDS}. Build the engine first.')
        builder = subprocess.Popen([BUILD_SHARDS, '-', shards, str(args.per_shard), str(done)],
                                   stdin=subprocess.PIPE, bufsize=1 << 20)
    store = TextStoreWriter(texts, skip // BLOCK)
    members = []
    started, n = time.time(), 0
    for member, line in tar_lines(args.tar):
        if args.limit and n >= args.limit:
            break
        if not members or members[-1]['file'] != member:
            members.append({'file': member, 'first_id': n, 'segments': 0})
        members[-1]['segments'] += 1
        if n < skip:
            docid = DOCID.search(line).group(1)   # only the docid, much faster than parsing the line
            if docid in judged:
                judged_file.write(f'{docid}\t{n}\n')
                judged_found += 1
        else:
            record = json.loads(line)
            docid = record['docid']
            if builder:
                builder.stdin.write(f'{n}\t{index_text(record.get("title", ""), record.get("segment", ""))}\n'
                                    .encode('utf-8', 'replace'))
            store.add(docid, record)
            if docid in judged:
                judged_file.write(f'{docid}\t{n}\n')
                judged_found += 1
        n += 1
        if n % 1_000_000 == 0:
            print(f'{n:,} segments{" (skipped)" if n <= skip else ""}, {time.time() - started:.0f} s',
                  file=sys.stderr, flush=True)
    store.close()
    judged_file.close()
    if builder:
        builder.stdin.close()
        if builder.wait() != 0:
            sys.exit('The shard builder failed.')

    manifest = {'segments': n, 'files': members, 'judged_found': judged_found, 'judged_total': len(judged),
                'indexed_text': 'title + segment (headings and url not indexed)', 'per_shard': args.per_shard,
                'text_block': BLOCK, 'tar': os.path.basename(args.tar)}
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=1)
    print(f'Done: {n:,} segments, {judged_found:,} of {len(judged):,} judged segments found, '
          f'{time.time() - started:.0f} s', file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='index shards, text store and judged ids from the tar')
    p.add_argument('--tar', default=TAR)
    p.add_argument('--out', help=f'folder for index/, texts/ and the lists (default {DATA})')
    p.add_argument('--limit', type=int, help='only the first segments (a trial)')
    p.add_argument('--per-shard', type=int, default=PER_SHARD)
    p.add_argument('--no-index', action='store_true', help='only the text store and the lists')
    p.add_argument('--force', action='store_true', help='delete what is in the output folder and start over')
    args = ap.parse_args()
    if args.command == 'prepare':
        prepare(args)


if __name__ == '__main__':
    main()
