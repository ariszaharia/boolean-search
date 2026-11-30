"""
Checks the targeted queries and rules against the design, and builds their qrels
(targeted_set_design.md D2, D3, D4, D8, D10). Uses the same definitions as api/targeted_candidates.py
(api/targeted.py). Reads only the corpus, the train claims and the train qrels.

Input, in data/targeted/ (tab-separated, first line = the header exactly as below):
  queries.tsv   query_id  category  base_claim_id  kind  text
                query_id: t001 ... t100. category: exclusion, phrase, identifier, paraphrase.
                kind: trap or no-trap (exclusion, phrase, identifier), paraphrase (paraphrase).
                text: what every system gets. Greek letters written as names (alpha, not α).
  rules.tsv     query_id  type  rule  in_claim
                type: exclude (exclusion), require (phrase, identifier), none (paraphrase; rule and in_claim "-").
                rule: case-insensitive regular expression on the raw corpus text; a space or [ -] between
                words, never \\s or . (they could match across two documents).
                in_claim: yes or no, whether the rule matches the base claim itself (the script checks it).

What is checked (every error is listed with its query id; nothing is written while there is one):
  - format: columns, unique ids t001..., known category/kind/type, one rule per query, matching categories;
  - D1, D10: the base claim is a usable train claim, and each claim is used at most once;
  - text: no Greek letters (D7); in the constraint categories it contains every content word of its claim
    (D4: the claim plus a constraint sentence);
  - D2, D3: exclusion: keeps >= 1 relevant document; trap removes >= 1; no-trap has 1 relevant document, the
    rule does not match it, and >= 3 distractors; the rule does not match the claim.
    phrase, identifier: >= 1 relevant document matches, the rule matches >= 2 documents; trap = some but not
    all relevant documents match, no-trap = all match; in_claim is correct.
    paraphrase: the overlap share at most half of the claim's (and the claim's is above 0);
  - with --final: exactly 25 queries per category (the freeze).

Output (only without errors): data/targeted/qrels.tsv   query_id <TAB> doc_id <TAB> 1

Run from the project folder:   venv\\Scripts\\python.exe api/targeted_build.py [--final]
"""
import argparse
import collections
import os
import re
import sys

from common import load_documents
from greek import GREEK
from targeted import (TARGETED_DIR, RuleMatcher, content_words, distractors, load_claims, load_relevant,
                      overlap, rarest_content_word, usable_claims, word_stats)

CATEGORIES = {'exclusion': 'exclude', 'phrase': 'require', 'identifier': 'require', 'paraphrase': 'none'}
KINDS = {'exclusion': {'trap', 'no-trap'}, 'phrase': {'trap', 'no-trap'}, 'identifier': {'trap', 'no-trap'},
         'paraphrase': {'paraphrase'}}
QUERY_COLUMNS = ['query_id', 'category', 'base_claim_id', 'kind', 'text']
RULE_COLUMNS = ['query_id', 'type', 'rule', 'in_claim']
PER_CATEGORY = 25


def read_table(path, columns, errors):
    """Rows of a tab-separated file with the given header, as dicts; problems are added to errors."""
    name = os.path.basename(path)
    if not os.path.isfile(path):
        errors.append(f'{name}: missing')
        return []
    with open(path, encoding='utf-8') as f:
        lines = [line.rstrip('\r\n') for line in f]
    if not lines or lines[0].split('\t') != columns:
        errors.append(f'{name}: the first line must be the header: {" <TAB> ".join(columns)}')
        return []
    rows = []
    for line_no, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        parts = line.split('\t')
        if len(parts) != len(columns):
            errors.append(f'{name}:{line_no}: expected {len(columns)} tab-separated columns, got {len(parts)}')
            continue
        rows.append(dict(zip(columns, (p.strip() for p in parts)), line=f'{name}:{line_no}'))
    return rows


class Corpus:
    """Everything the checks need to know about the corpus and the train claims."""

    def __init__(self):
        self.docs = load_documents()
        self.relevant = load_relevant()
        self.claims = usable_claims(load_claims(), self.relevant)
        self.matcher = RuleMatcher(self.docs)
        _, self.df, self.postings = word_stats(self.docs)


# --- The checks of one query. Each takes err (reports a problem) and returns the query's relevant documents. ---

def check_paraphrase(text, rule, claim, relevant_docs, corpus, err):
    """D4: the paraphrase shares at most half as many content words with the relevant documents as the claim."""
    if rule['rule'] != '-' or rule['in_claim'] != '-':
        err('a paraphrase has no rule: write - in the rule and in_claim columns')
    relevant_texts = [corpus.docs[doc_id] for doc_id in relevant_docs]
    before, _ = overlap(claim, relevant_texts)
    after, shared = overlap(text, relevant_texts)
    if before == 0:
        err('the claim shares no content word with its relevant documents; nothing to halve')
    elif after > before / 2:
        err(f'overlap share {after:.2f} is more than half of the claim\'s {before:.2f} '
            f'(words still shared: {" ".join(shared)})')
    return set(relevant_docs)


def rule_documents(text, rule, claim, corpus, err):
    """The checks every rule must pass. Returns the documents the rule matches, or None if it cannot run."""
    missing = [word for word in content_words(claim) if word not in content_words(text)]
    if missing:
        err(f'the text must contain the whole claim (D4); missing words: {" ".join(missing)}')
    if any(ch in GREEK for ch in rule):
        err('the rule has a Greek letter; the corpus has names (alpha), so it would never match')
    if re.search(r'\\s|(?<!\\)\.', rule):
        err('the rule uses \\s or an unescaped . (they can match across documents); write a space or [ -], '
            'and \\. for a real dot')
    try:
        re.compile(rule)
    except re.error as e:
        err(f'the rule is not a valid regular expression: {e}')
        return None
    try:
        return corpus.matcher.docs(rule)
    except ValueError as e:
        err(str(e))
        return None


def check_exclusion(kind, rule, claim, relevant_docs, rule_docs, corpus, err):
    """D2, D3 for an exclusion. The query's relevant documents are those the rule does not match."""
    matching = rule_docs & relevant_docs
    kept = relevant_docs - matching
    if re.search(rule['rule'], claim, re.IGNORECASE):
        err('the rule matches the claim itself: the claim would exclude what it states')
    if rule['in_claim'] != 'no':
        err('in_claim must be no for an exclusion')
    if not kept:
        err('the rule removes every relevant document; nothing stays relevant')
    if kind == 'trap' and not matching:
        err('trap: the rule must remove at least 1 relevant document (it removes none)')
    if kind == 'no-trap':
        if len(relevant_docs) != 1 or matching:
            err('no-trap: needs a claim with 1 relevant document that the rule does not match')
        rarest = rarest_content_word(claim, corpus.df)
        n = len(distractors(rule_docs, rarest, corpus.postings, relevant_docs)) if rarest else 0
        if n < 3:
            err(f'no-trap: needs at least 3 distractors, found {n} (rarest content word: {rarest})')
    return kept


def check_require(kind, rule, claim, relevant_docs, rule_docs, err):
    """D2, D3 for a phrase or identifier. The query's relevant documents are those the rule matches."""
    matching = rule_docs & relevant_docs
    in_claim = bool(re.search(rule['rule'], claim, re.IGNORECASE))
    if rule['in_claim'] not in ('yes', 'no'):
        err('in_claim must be yes or no')
    elif (rule['in_claim'] == 'yes') != in_claim:
        err(f'in_claim says {rule["in_claim"]}, but the rule {"does" if in_claim else "does not"} match the claim')
    if not matching:
        err('the rule matches no relevant document')
    if len(rule_docs) < 2:
        err(f'the rule matches {len(rule_docs)} document(s) in the corpus; at least 2 are needed (D3)')
    is_trap = 0 < len(matching) < len(relevant_docs)
    if matching and kind == 'trap' and not is_trap:
        err('trap: the rule must match some but not all relevant documents (it matches all)')
    if kind == 'no-trap' and is_trap:
        err('no-trap: the rule matches only some relevant documents; this is a trap')
    return matching


# --- All queries ---

def check(directory, final):
    """Returns (errors, qrels {query_id: set of doc ids}, summary {category: Counter of kinds},
    counts {category: number of queries})."""
    errors = []
    queries = read_table(os.path.join(directory, 'queries.tsv'), QUERY_COLUMNS, errors)
    rules = read_table(os.path.join(directory, 'rules.tsv'), RULE_COLUMNS, errors)
    corpus = Corpus()

    rule_of = {}
    for rule in rules:
        if rule['query_id'] in rule_of:
            errors.append(f'{rule["line"]}: {rule["query_id"]} has a second rule')
        rule_of[rule['query_id']] = rule

    seen_ids, used_claims, qrels = set(), {}, {}
    summary = collections.defaultdict(collections.Counter)

    for q in queries:
        query_id, category, base, kind, text = q['query_id'], q['category'], q['base_claim_id'], q['kind'], q['text']
        where = f'{q["line"]} ({query_id})'

        def err(message):
            errors.append(f'{where}: {message}')

        # The format, the base claim and the text.
        if not re.fullmatch(r't\d{3}', query_id):
            err('query_id must be t followed by 3 digits (t001)')
        if query_id in seen_ids:
            err('query_id used twice')
        seen_ids.add(query_id)
        if category not in CATEGORIES:
            err(f'unknown category {category!r} (one of {", ".join(CATEGORIES)})')
            continue
        if kind not in KINDS[category]:
            err(f'kind for {category} must be one of {", ".join(sorted(KINDS[category]))}, got {kind!r}')
        if base not in corpus.claims:
            err(f'base claim {base!r} is not a usable train claim (see api/targeted.py usable_claims)')
            continue
        if base in used_claims:
            err(f'base claim {base} already used by {used_claims[base]} (D10: each claim once)')
        used_claims[base] = query_id
        if not text:
            err('empty text')
            continue
        if any(ch in GREEK for ch in text):
            err('the text has a Greek letter; write its name (alpha, beta, ...), as the corpus does (D7)')

        # The rule.
        claim, relevant_docs = corpus.claims[base], corpus.relevant[base]
        rule = rule_of.get(query_id)
        if rule is None:
            err('no line in rules.tsv')
            continue
        if rule['type'] != CATEGORIES[category]:
            err(f'rule type for {category} must be {CATEGORIES[category]}, got {rule["type"]!r}')
            continue

        # The category's own checks.
        if category == 'paraphrase':
            qrels[query_id] = check_paraphrase(text, rule, claim, relevant_docs, corpus, err)
        else:
            rule_docs = rule_documents(text, rule['rule'], claim, corpus, err)
            if rule_docs is None:
                continue
            if category == 'exclusion':
                qrels[query_id] = check_exclusion(kind, rule, claim, relevant_docs, rule_docs, corpus, err)
            else:
                qrels[query_id] = check_require(kind, rule, claim, relevant_docs, rule_docs, err)
        summary[category][kind] += 1

    for query_id in rule_of:
        if query_id not in seen_ids:
            errors.append(f'rules.tsv ({query_id}): no such query in queries.tsv')
    counts = {category: sum(summary[category].values()) for category in CATEGORIES}
    if final:
        for category, n in counts.items():
            if n != PER_CATEGORY:
                errors.append(f'--final: {category} has {n} queries, {PER_CATEGORY} are needed')
    return errors, qrels, summary, counts


def write_qrels(path, qrels):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for query_id in sorted(qrels):
            for doc_id in sorted(qrels[query_id], key=int):
                f.write(f'{query_id}\t{doc_id}\t1\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--final', action='store_true', help='also require exactly 25 queries per category (freeze)')
    ap.add_argument('--dir', default=TARGETED_DIR, help='folder with queries.tsv and rules.tsv')
    args = ap.parse_args()

    errors, qrels, summary, counts = check(args.dir, args.final)
    for category in CATEGORIES:
        kinds = ', '.join(f'{kind} {n}' for kind, n in sorted(summary[category].items())) or '-'
        print(f'  {category:11s} {counts[category]:3d} / {PER_CATEGORY}   ({kinds})')
    if errors:
        print(f'\n{len(errors)} problem(s); qrels.tsv not written:')
        for e in errors:
            print(f'  {e}')
        sys.exit(1)

    path = os.path.join(args.dir, 'qrels.tsv')
    write_qrels(path, qrels)
    sizes = [len(docs) for docs in qrels.values()]
    print(f'\nAll checks pass. {len(qrels)} queries, {sum(sizes)} relevant documents '
          f'(1 to {max(sizes) if sizes else 0} per query) -> {os.path.relpath(path)}')


if __name__ == '__main__':
    main()
