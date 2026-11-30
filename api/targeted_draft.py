"""
Drafts the 100 targeted queries (Deviation of 2026-10-27 in hypotheses.md: drafted by Claude, not by Aris).
The choice of claims and the wording of the 75 constraint queries are mechanical, fixed here before any query
was drafted; the only hand-made inputs are:
  data/targeted/skips.tsv        category <TAB> claim_id <TAB> term <TAB> reason
                                 a candidate that is not used, and why. term = * skips the whole claim.
  data/targeted/paraphrases.tsv  claim_id <TAB> text      the 25 paraphrases, written by Claude
Writes data/targeted/queries.tsv and rules.tsv, then run api/targeted_build.py to check them.

The fixed rules:
  - Claims are visited in one fixed random order (usable train claims, seed 20261015), the same for every
    category. Categories are filled in the order exclusion, identifier, phrase, paraphrase (fewest candidates
    first), and a claim used by one category is not used again (D10).
  - exclusion: the claim's trap candidates (exclusion_trap.tsv); the one whose rule matches the most documents
    (the most general constraint, ties by name). Query kind: trap.
  - identifier, phrase: the claim's first candidate in identifier.tsv / phrase.tsv (they are ranked there:
    traps first, then terms not in the claim, then the most specific). Query kind from its trap column.
  - paraphrase: claims whose overlap share is above 0 (otherwise nothing can be halved), in the same order.
  - The constraint sentence is the next phrasing of the category's list below, in turn (query 1 of the category
    gets phrasing 1, query 6 gets phrasing 1 again).
Query ids: t001-t025 exclusion, t026-t050 phrase, t051-t075 identifier, t076-t100 paraphrase.

Run from the project folder:   venv\\Scripts\\python.exe api/targeted_draft.py
"""
import os
import random

from targeted import TARGETED_DIR, load_claims, load_relevant, usable_claims

SEED = 20261015
PER_CATEGORY = 25
CANDIDATES = os.path.join(TARGETED_DIR, 'candidates')
CATEGORIES = ('exclusion', 'phrase', 'identifier', 'paraphrase')     # the order of the query ids

# {c} = the claim ending with its full stop; {c0} = without it. {x} = what is excluded, {t} = the required term.
EXCLUDE_PHRASINGS = ['{c0}, but not {x}.', '{c} Exclude {x}.', '{c} I am not interested in {x}.',
                     '{c} Leave out {x}.', '{c} No {x}, please.']
REQUIRE_PHRASINGS = ['{c} Only documents that mention {t}.', '{c} It must mention {t}.',
                     '{c} Show me only studies that talk about {t}.', '{c} The study should mention {t}.',
                     '{c0}, specifically mentioning {t}.']
# How each exclusion of api/targeted_candidates.py is named in a query.
EXCLUDE_NAMES = {
    'mice': 'studies in mice', 'rats': 'studies in rats', 'zebrafish': 'zebrafish studies',
    'Drosophila': 'Drosophila studies', 'yeast': 'yeast studies', 'non-human primates': 'studies in monkeys',
    'pigs': 'studies in pigs', 'dogs': 'studies in dogs', 'in vitro': 'in vitro studies',
    'cell lines': 'cell line studies', 'children': 'studies of children', 'older adults': 'studies of older adults',
    'women': 'studies of women', 'men': 'studies of men', 'pregnancy': 'studies in pregnancy',
    'randomized trials': 'randomized trials', 'meta-analyses': 'meta-analyses',
    'systematic reviews': 'systematic reviews', 'cohort studies': 'cohort studies',
    'case-control studies': 'case-control studies', 'cross-sectional studies': 'cross-sectional studies',
    'cancer': 'cancer studies', 'diabetes': 'diabetes studies', 'obesity': 'obesity studies',
    'HIV': 'HIV studies', 'China': 'studies from China', 'United States': 'studies from the United States',
    'Europe': 'European studies', 'Africa': 'African studies', 'Japan': 'Japanese studies',
    'United Kingdom': 'UK studies',
}


def read_tsv(path, required=True):
    """Rows of a tab-separated file with a header line, as dicts."""
    if not os.path.isfile(path):
        if required:
            raise SystemExit(f'Missing {path}')
        return []
    with open(path, encoding='utf-8') as f:
        lines = [line.rstrip('\r\n') for line in f if line.strip()]
    header = lines[0].split('\t')
    return [dict(zip(header, line.split('\t'))) for line in lines[1:]]


def candidates_by_claim(name):
    """{claim_id: [rows]} of one candidate file, rows in file order."""
    rows = {}
    for row in read_tsv(os.path.join(CANDIDATES, name)):
        rows.setdefault(row['claim_id'], []).append(row)
    return rows


def with_stop(claim):
    """(claim ending with a full stop, claim without its final full stop)."""
    c0 = claim.rstrip().rstrip('.')
    return c0 + '.', c0


class Picker:
    """Picks the claims of every category, visiting claims in the fixed order and using each at most once."""

    def __init__(self, order, skips):
        self.order = order
        self.skipped_claims = {(s['category'], s['claim_id']) for s in skips if s['term'] == '*'}
        self.skipped_terms = {(s['category'], s['claim_id'], s['term']) for s in skips if s['term'] != '*'}
        self.used = set()

    def options(self, category, claim_id, candidates, term_key):
        """The claim's candidates for this category that are not skipped, or [] if the claim cannot be used."""
        if claim_id in self.used or (category, claim_id) in self.skipped_claims:
            return []
        return [row for row in candidates.get(claim_id, [])
                if (category, claim_id, row[term_key]) not in self.skipped_terms]

    def pick(self, category, candidates, term_key, choose):
        """Up to PER_CATEGORY candidate rows: for each claim in order that has options, choose(options)."""
        picked = []
        for claim_id in self.order:
            options = self.options(category, claim_id, candidates, term_key)
            if options and len(picked) < PER_CATEGORY:
                picked.append(choose(options))
                self.used.add(claim_id)
        return picked

    def pick_paraphrases(self, overlap_share):
        """The first PER_CATEGORY unused claims whose overlap share is above 0."""
        picked = []
        for claim_id in self.order:
            if len(picked) == PER_CATEGORY:
                break
            if (claim_id in self.used or ('paraphrase', claim_id) in self.skipped_claims
                    or overlap_share.get(claim_id, 0) == 0):
                continue
            picked.append({'claim_id': claim_id})
            self.used.add(claim_id)
        return picked


def query_and_rule(category, i, row, claim, paraphrase_text):
    """(the query's columns without its id, the rule's columns without its id) for the i-th pick of a category."""
    claim_id = row['claim_id']
    c, c0 = with_stop(claim)
    if category == 'exclusion':
        phrasing = EXCLUDE_PHRASINGS[i % len(EXCLUDE_PHRASINGS)]
        text = phrasing.format(c=c, c0=c0, x=EXCLUDE_NAMES[row['exclude']])
        return (category, claim_id, 'trap', text), ('exclude', row['rule'], 'no')
    if category == 'paraphrase':
        return (category, claim_id, 'paraphrase', paraphrase_text.get(claim_id, '')), ('none', '-', '-')
    phrasing = REQUIRE_PHRASINGS[i % len(REQUIRE_PHRASINGS)]
    text = phrasing.format(c=c, c0=c0, t=row['term'])
    kind = 'trap' if row['trap'] == 'yes' else 'no-trap'
    return (category, claim_id, kind, text), ('require', row['rule'], row['in_claim'])


def write_tsv(name, header, rows):
    with open(os.path.join(TARGETED_DIR, name), 'w', encoding='utf-8', newline='\n') as f:
        f.write(header + '\n')
        for row in rows:
            f.write('\t'.join(row) + '\n')


def main():
    claims = usable_claims(load_claims(), load_relevant())
    order = sorted(claims, key=int)
    random.Random(SEED).shuffle(order)

    skips = read_tsv(os.path.join(TARGETED_DIR, 'skips.tsv'), required=False)
    paraphrases = read_tsv(os.path.join(TARGETED_DIR, 'paraphrases.tsv'), required=False)
    paraphrase_text = {p['claim_id']: p['text'] for p in paraphrases}
    overlap_share = {r['claim_id']: float(r['overlap_share'])
                     for r in read_tsv(os.path.join(CANDIDATES, 'paraphrase.tsv'))}

    # Fill the categories in the order exclusion, identifier, phrase, paraphrase (fewest candidates first).
    picker = Picker(order, skips)
    picked = {}
    picked['exclusion'] = picker.pick('exclusion', candidates_by_claim('exclusion_trap.tsv'), 'exclude',
                                      choose=lambda rows: max(rows, key=lambda r: (int(r['corpus_docs']),
                                                                                   r['exclude'])))
    picked['identifier'] = picker.pick('identifier', candidates_by_claim('identifier.tsv'), 'term',
                                       choose=lambda rows: rows[0])
    picked['phrase'] = picker.pick('phrase', candidates_by_claim('phrase.tsv'), 'term',
                                   choose=lambda rows: rows[0])
    picked['paraphrase'] = picker.pick_paraphrases(overlap_share)

    # Number the queries t001... in the order exclusion, phrase, identifier, paraphrase.
    queries, rules = [], []
    for category in CATEGORIES:
        for i, row in enumerate(picked[category]):
            query_id = f't{len(queries) + 1:03d}'
            query, rule = query_and_rule(category, i, row, claims[row['claim_id']], paraphrase_text)
            queries.append((query_id, *query))
            rules.append((query_id, *rule))

    write_tsv('queries.tsv', 'query_id\tcategory\tbase_claim_id\tkind\ttext', queries)
    write_tsv('rules.tsv', 'query_id\ttype\trule\tin_claim', rules)
    for category in CATEGORIES:
        print(f'  {category:11s} {len(picked[category]):3d} / {PER_CATEGORY}')
    print(f'Skips used: {len(skips)}. Wrote {len(queries)} queries to data/targeted/queries.tsv and rules.tsv.')
    missing = [row['claim_id'] for row in picked['paraphrase'] if row['claim_id'] not in paraphrase_text]
    if missing:
        print(f'Paraphrases still to write (claim ids, in order): {" ".join(missing)}')


if __name__ == '__main__':
    main()
