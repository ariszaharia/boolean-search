"""
MS MARCO v1 passages (8,841,823 passages; TREC Deep Learning 2019 and 2020, splits dl19 and dl20). One pass over the
downloaded collection.tsv (pid <TAB> passage, pids 0, 1, 2, ... in order):
  - writes corpus.tsv: the same lines, prepared as SciFact and V2.1 are (one line, Greek letters as names), and
    offsets.bin: the byte offset of every line (8 bytes each), so a passage can be read by its pid (the agent and the
    reranker read texts);
  - builds the engine's index in shards from corpus.tsv (cpp/build/build_shards_cli), so a run opens it in about a
    second instead of loading 8.8 million passages into memory;
  - writes manifest.json (counts, the source's size).
The engine's ids are the pids, so runs need no conversion (unlike V2.1).

    python api/msmarco_v1.py prepare

The files go to MSMARCO_V1 (the environment variable, or msmarco_data/v1 next to the repository); the source is
msmarco_data/collection.tsv (MSMARCO_V1_SOURCE).
"""
import argparse
import array
import json
import mmap
import os
import re
import subprocess
import sys
import time

from common import ROOT
from greek import greek_to_names

DATA = os.environ.get('MSMARCO_V1', os.path.join(ROOT, '..', 'msmarco_data', 'v1'))
SOURCE = os.environ.get('MSMARCO_V1_SOURCE', os.path.join(ROOT, '..', 'msmarco_data', 'collection.tsv'))
CORPUS = os.path.join(DATA, 'corpus.tsv')
OFFSETS = os.path.join(DATA, 'offsets.bin')
INDEX = os.path.join(DATA, 'index')
MANIFEST = os.path.join(DATA, 'manifest.json')
BUILD_SHARDS = os.path.join(ROOT, 'cpp', 'build', 'build_shards_cli.exe' if os.name == 'nt' else 'build_shards_cli')
PER_SHARD = 4_000_000
GREEK = re.compile('[\u0370-\u03ff]')


def passage_text(text):
    """The text the engine indexes: one line, Greek letters as names (as SciFact and V2.1)."""
    text = text.replace('\t', ' ').replace('\r', ' ').replace('\n', ' ')
    return greek_to_names(text) if GREEK.search(text) else text


class Passages:
    """pid -> passage text (as indexed), read from corpus.tsv through offsets.bin; nothing is loaded."""

    def __init__(self, folder=DATA):
        self.offsets = array.array('Q')
        with open(os.path.join(folder, 'offsets.bin'), 'rb') as f:
            self.offsets.frombytes(f.read())
        self._file = open(os.path.join(folder, 'corpus.tsv'), 'rb')
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

    def __len__(self):
        return len(self.offsets)

    def get(self, pid):
        start = self.offsets[pid]
        end = self._map.find(b'\n', start)
        line = self._map[start:end if end >= 0 else len(self._map)].decode('utf-8')
        return line.split('\t', 1)[1]


def prepare(args):
    os.makedirs(DATA, exist_ok=True)
    if os.path.isfile(MANIFEST) and not args.force:
        sys.exit(f'{DATA} is already prepared (manifest.json). Use --force to prepare it again.')
    started = time.time()
    offsets = array.array('Q')
    greek = 0
    position = 0
    with open(SOURCE, encoding='utf-8', newline='\n') as src, open(CORPUS, 'wb') as out:
        for n, line in enumerate(src):
            pid, text = line.rstrip('\n').split('\t', 1)
            if int(pid) != n:
                sys.exit(f'{SOURCE}: line {n + 1} has pid {pid}; the pids must be 0, 1, 2, ... in order.')
            prepared = passage_text(text)
            greek += prepared != text.replace('\t', ' ').replace('\r', ' ')
            record = f'{n}\t{prepared}\n'.encode('utf-8')
            offsets.append(position)
            out.write(record)
            position += len(record)
            if (n + 1) % 1_000_000 == 0:
                print(f'{n + 1:,} passages, {time.time() - started:.0f} s', flush=True)
    with open(OFFSETS, 'wb') as f:
        offsets.tofile(f)
    print(f'corpus.tsv: {len(offsets):,} passages ({greek:,} with Greek letters), {time.time() - started:.0f} s')
    if not args.no_index:
        if os.path.isdir(INDEX) and os.listdir(INDEX):
            sys.exit(f'{INDEX} is not empty; remove it first.')
        os.makedirs(INDEX, exist_ok=True)
        subprocess.run([BUILD_SHARDS, CORPUS, INDEX, str(PER_SHARD)], check=True)
    with open(MANIFEST, 'w', encoding='utf-8') as f:
        json.dump({'passages': len(offsets), 'with_greek_letters': greek, 'source': os.path.basename(SOURCE),
                   'source_bytes': os.path.getsize(SOURCE), 'per_shard': PER_SHARD,
                   'indexed_text': 'passage (no title in MS MARCO v1), Greek letters as names'}, f, indent=1)
    print(f'Done: {len(offsets):,} passages, {time.time() - started:.0f} s')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--no-index', action='store_true', help='only corpus.tsv and offsets.bin')
    p.add_argument('--force', action='store_true')
    args = ap.parse_args()
    prepare(args)


if __name__ == '__main__':
    main()
