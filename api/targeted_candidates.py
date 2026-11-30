"""
Candidate lists for the targeted constraint set (targeted_set_design.md, step b of PROGRESS.md).

Reads only the corpus, the train claims and the train qrels (D1, D3): never a run file, so the candidates
cannot be chosen where some system fails. api/targeted_draft.py picks from these lists; api/targeted_build.py
then checks the result. A rule here is only a suggestion: spelling variants (randomised, tumour, ...) may be
needed, and the claim with the constraint must still make sense.

Writes data/targeted/candidates/ (one row per candidate, tab-separated, with a header):
  exclusion_trap.tsv      claims with >= 2 relevant documents where an exclusion removes some of them but not
                          all (D3 "trap"). relevant_kept = what stays relevant; relevant_removed = the traps.
  exclusion_fallback.tsv  claims with 1 relevant document that the exclusion does not match, with at least 3
                          distractors (documents matching the rule and the claim's rarest content word).
                          Use only if fewer than 25 trap queries can be written. Up to 3 per claim.
  multi_relevant.tsv      every claim with >= 2 relevant documents and the words found in some but not all of
                          them (most common first): ideas for exclusions that are not in the list below.
  phrase.tsv              phrases (2 or 3 words) and entities (HIV, mTOR) from the relevant documents.
  identifier.tsv          identifiers with letters and digits (IL-6, KLF4, p53) and numbers with a unit (10 mg).
  paraphrase.tsv          every claim, with the share of its content words found in its relevant documents
                          (D4: a paraphrase must at least halve it) and those words.
Columns used in several files: claim_id, claim, n_relevant, rule, corpus_docs (documents the rule matches),
relevant_matching (relevant documents it matches), trap (yes = it matches some but not all relevant documents),
in_claim (yes = the rule already matches the claim itself).

Run from the project folder:   venv\\Scripts\\python.exe api/targeted_candidates.py
"""
import collections
import os
import re

from common import load_documents, words_of
from targeted import (STOPWORDS, TARGETED_DIR, RuleMatcher, content_words, distractors, load_claims,
                      load_relevant, overlap, rarest_content_word, term_docs, term_pieces, term_rule,
                      usable_claims, word_stats)

OUT_DIR = os.path.join(TARGETED_DIR, 'candidates')

# Natural exclusion constraints and their suggested rules (raw text, case-insensitive; no \s, see RuleMatcher).
EXCLUSIONS = {
    'mice': r'\b(mice|mouse|murine)\b',
    'rats': r'\brats?\b',
    'zebrafish': r'\bzebrafish\b',
    'Drosophila': r'\b(drosophila|fruit fly|fruit flies)\b',
    'yeast': r'\b(yeasts?|saccharomyces)\b',
    'non-human primates': r'\b(monkeys?|macaques?)\b',
    'pigs': r'\b(pigs?|porcine|swine)\b',
    'dogs': r'\b(dogs?|canine)\b',
    'in vitro': r'\bin vitro\b',
    'cell lines': r'\bcell lines?\b',
    'children': r'\b(child|children|childhood|infants?|pediatric|paediatric|adolescents?)\b',
    'older adults': r'\b(elderly|older adults|older people)\b',
    'women': r'\b(women|woman|females?)\b',
    'men': r'\b(men|males?)\b',
    'pregnancy': r'\b(pregnant|pregnancy|pregnancies)\b',
    'randomized trials': r'\brandomi[sz]ed\b',
    'meta-analyses': r'\bmeta[ -]?analys[ie]s\b',
    'systematic reviews': r'\bsystematic reviews?\b',
    'cohort studies': r'\bcohorts?\b',
    'case-control studies': r'\bcase[ -]control\b',
    'cross-sectional studies': r'\bcross[ -]sectional\b',
    'cancer': r'\b(cancers?|tumou?rs?|carcinomas?)\b',
    'diabetes': r'\b(diabetes|diabetic)\b',
    'obesity': r'\b(obesity|obese)\b',
    'HIV': r'\bhiv\b',
    'China': r'\b(china|chinese)\b',
    'United States': r'\b(united states|usa)\b',
    'Europe': r'\b(europe|european)\b',
    'Africa': r'\b(africa|african)\b',
    'Japan': r'\b(japan|japanese)\b',
    'United Kingdom': r'\b(united kingdom|uk|britain|british|england)\b',
}

# Candidate-list limits (they only keep the lists readable; they are not rules of the design).
MAX_DOCS = 100         # a phrase or entity in more documents than this is too common to be a constraint
PER_CLAIM_PHRASE = 8
PER_CLAIM_IDENTIFIER = 6
FALLBACK_PER_CLAIM = 3
SPLIT_WORDS_SHOWN = 15

IDENTIFIER = re.compile(r'\b(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b')
NUMBER_UNIT = re.compile(r'\b\d+(?:\.\d+)? ?(?:mg|kg|g|ml|mmol|mol|nm|mm|cm|years?|months?|weeks?|days?|hours?)\b',
                         re.IGNORECASE)
NOT_IDENTIFIER = re.compile(r'^\d+(st|nd|rd|th|s)$', re.IGNORECASE)   # ordinals and decades: 1st, 1990s
ENTITY = re.compile(r'\b[A-Za-z]*[A-Z][A-Za-z]*\b')

TERM_COLUMNS = ['claim_id', 'claim', 'n_relevant', 'kind', 'term', 'rule', 'relevant_matching', 'trap',
                'in_claim', 'corpus_docs']


def yes(flag):
    return 'yes' if flag else 'no'


def matches(rule, text):
    return re.search(rule, text, re.IGNORECASE)


# --- Exclusions ---

def exclusion_traps(claim_id, claim, relevant_docs, matcher):
    """Rows of exclusion_trap.tsv for one claim: exclusions that remove some relevant documents, but not all,
    and do not match the claim itself."""
    rows = []
    for name, rule in EXCLUSIONS.items():
        removed = matcher.docs(rule) & relevant_docs
        if 0 < len(removed) < len(relevant_docs) and not matches(rule, claim):
            rows.append({'claim_id': claim_id, 'claim': claim, 'n_relevant': len(relevant_docs), 'exclude': name,
                         'rule': rule, 'relevant_kept': len(relevant_docs) - len(removed),
                         'relevant_removed': len(removed), 'corpus_docs': len(matcher.docs(rule))})
    return rows


def words_in_some_relevant(claim_id, claim, relevant_docs, doc_words, df):
    """The row of multi_relevant.tsv for one claim: words in some but not all of its relevant documents."""
    word_sets = [doc_words[doc_id] for doc_id in relevant_docs]
    in_some = (set.union(*word_sets) - set.intersection(*word_sets)) - STOPWORDS
    in_some = [word for word in in_some if len(word) >= 4 and not word.isdigit()]
    in_some.sort(key=lambda word: (-df[word], word))      # most common first
    return {'claim_id': claim_id, 'claim': claim, 'n_relevant': len(relevant_docs),
            'words_in_some_relevant_docs': ' '.join(in_some[:SPLIT_WORDS_SHOWN])}


def exclusion_fallbacks(claim_id, claim, relevant_docs, matcher, df, postings):
    """Rows of exclusion_fallback.tsv for one claim with 1 relevant document: exclusions that match neither the
    relevant document nor the claim and have at least 3 distractors. The 3 with the most distractors."""
    rarest = rarest_content_word(claim, df)
    if rarest is None:
        return []
    rows = []
    for name, rule in EXCLUSIONS.items():
        if matcher.docs(rule) & relevant_docs or matches(rule, claim):
            continue
        n = len(distractors(matcher.docs(rule), rarest, postings, relevant_docs))
        if n >= 3:
            rows.append({'claim_id': claim_id, 'claim': claim, 'exclude': name, 'rule': rule,
                         'rarest_word': rarest, 'distractors': n})
    rows.sort(key=lambda row: -row['distractors'])
    return rows[:FALLBACK_PER_CLAIM]


# --- Phrases, entities and identifiers found in the relevant documents ---

def phrases_in(text):
    """Lowercase 2- and 3-word phrases of a text: words of letters only, separated only by spaces or hyphens
    (never across punctuation), not starting or ending with a stopword or a word shorter than 3 letters."""
    words = list(re.finditer(r'[A-Za-z]+', text))
    found = set()
    for i in range(len(words)):
        for n in (2, 3):
            run = words[i:i + n]
            if len(run) < n:
                continue
            gaps = [text[a.end():b.start()] for a, b in zip(run, run[1:])]
            if any(not re.fullmatch(r'[ -]+', gap) for gap in gaps):
                continue
            phrase = tuple(word.group().lower() for word in run)
            if any(word in STOPWORDS or len(word) < 3 for word in (phrase[0], phrase[-1])):
                continue
            found.add(phrase)
    return found


def entities_in(text):
    """Words written with capitals in a way plain words are not (HIV, mTOR, BRCA): at least 3 letters, no digits,
    all capitals or a capital after the first letter."""
    found = set()
    for match in ENTITY.finditer(text):
        word = match.group()
        if len(word) >= 3 and (word.isupper() or any(c.isupper() for c in word[1:])):
            found.add(word)
    return found


def identifiers_in(text):
    """Identifiers (IL-6, KLF4, p53; at most 20 characters, not an ordinal or a decade) and numbers with a unit."""
    found = {m.group() for m in IDENTIFIER.finditer(text)
             if len(m.group()) <= 20 and not NOT_IDENTIFIER.match(m.group())}
    return found | {m.group() for m in NUMBER_UNIT.finditer(text)}


def compact(term):
    """A term without spaces, hyphens and decimal points ("IL-6" -> il6). Used only for the quick estimates:
    a document "contains" a term if some run of its consecutive words, written together, gives the same text,
    so IL-6, IL 6 and IL6 count alike, as the rule treats them."""
    return ''.join(term_pieces(term)).replace('.', '')


def runs_in(words, wanted, max_words):
    """The compact terms from `wanted` that some run of 1 to max_words consecutive words spells."""
    found = set()
    for i in range(len(words)):
        for n in range(1, max_words + 1):
            joined = ''.join(words[i:i + n])
            if joined in wanted:
                found.add(joined)
    return found


def term_row(claim_id, claim, relevant_docs, term, kind, matcher):
    """One phrase/entity/identifier candidate, or None if it breaks D3 (no relevant document, < 2 documents)."""
    rule = term_rule(term)
    docs = term_docs(term, matcher)
    matching = len(docs & relevant_docs)
    if matching == 0 or len(docs) < 2:
        return None
    return {'claim_id': claim_id, 'claim': claim, 'n_relevant': len(relevant_docs), 'kind': kind, 'term': term,
            'rule': rule, 'relevant_matching': matching, 'trap': yes(0 < matching < len(relevant_docs)),
            'in_claim': yes(matches(rule, claim)), 'corpus_docs': len(docs)}


def best(rows, limit, specificity):
    """Traps first, then terms not already in the claim, then the most specific (lowest specificity(term))."""
    rows = [row for row in rows if row]
    one_per_rule = {row['rule']: row for row in rows}.values()
    ranked = sorted(one_per_rule, key=lambda row: (row['trap'] != 'yes', row['in_claim'] == 'yes',
                                                   specificity(row['term']), row['term']))
    return ranked[:limit]


class TermCandidates:
    """Phrase, entity and identifier candidates of every claim.

    A real rule search costs milliseconds, too slow for every term of every claim. So the terms are first
    ranked on quick estimates (compact, runs_in: which documents spell the term with consecutive words), and only
    the best 2 x limit per claim are checked with the real rule."""

    def __init__(self, claims, relevant, docs, matcher, df):
        self.claims, self.relevant, self.matcher, self.df = claims, relevant, matcher, df

        # An all-capitals word whose lowercase form is an ordinary word in >= 5 documents is a heading of a
        # structured abstract (BACKGROUND, SETTINGS), not an entity; acronyms (HIV, AMP) are rarely in lowercase.
        lowercase_df = collections.Counter(w for t in docs.values() for w in set(re.findall(r'\b[a-z]+\b', t)))

        self.phrase_terms, self.identifier_terms = {}, {}
        for claim_id in claims:
            texts = [docs[doc_id] for doc_id in relevant[claim_id]]
            phrases = {(' '.join(p), 'phrase') for t in texts for p in phrases_in(t)}
            entities = {(e, 'entity') for t in texts for e in entities_in(t)
                        if not (e.isupper() and lowercase_df[e.lower()] >= 5)}
            self.phrase_terms[claim_id] = phrases | entities
            self.identifier_terms[claim_id] = {(i, 'identifier') for t in texts for i in identifiers_in(t)}

        # The quick estimates: which compact terms each document spells, and in how many documents each is.
        all_terms = [term for terms in (*self.phrase_terms.values(), *self.identifier_terms.values())
                     for term, _ in terms]
        self.wanted = {compact(term) for term in all_terms}
        self.max_words = min(6, max(len(term_pieces(term)) for term in all_terms))
        self.doc_runs = {doc_id: runs_in(words_of(text), self.wanted, self.max_words) for doc_id, text in docs.items()}
        self.df_estimate = collections.Counter(c for runs in self.doc_runs.values() for c in runs)

    # Specificity (lower = more specific). A phrase is only as specific as its most common word, so "smooth
    # muscle" comes before "key role". An identifier: the fewer documents it is in, the more specific.
    def phrase_specificity(self, term):
        return max(self.df[word] for word in words_of(term))

    def identifier_specificity(self, term):
        return self.df_estimate[compact(term)]

    def shortlist(self, claim_id, terms, limit, specificity, max_docs):
        """The best `limit` candidates among `terms` for one claim."""
        claim, relevant_docs = self.claims[claim_id], self.relevant[claim_id]
        claim_runs = runs_in(words_of(claim), self.wanted, self.max_words)
        estimated = []
        for term, kind in terms:
            c = compact(term)
            if self.df_estimate[c] < 2 or self.df_estimate[c] > max_docs:
                continue
            matching = sum(c in self.doc_runs[doc_id] for doc_id in relevant_docs)
            is_trap = 0 < matching < len(relevant_docs)
            estimated.append((not is_trap, c in claim_runs, specificity(term), term, kind))
        estimated.sort()
        rows = [term_row(claim_id, claim, relevant_docs, term, kind, self.matcher)
                for *_, term, kind in estimated[:2 * limit]]
        return best(rows, limit, specificity)

    def phrase_rows(self, claim_id):
        return self.shortlist(claim_id, self.phrase_terms[claim_id], PER_CLAIM_PHRASE,
                              self.phrase_specificity, MAX_DOCS)

    def identifier_rows(self, claim_id, n_docs):
        return self.shortlist(claim_id, self.identifier_terms[claim_id], PER_CLAIM_IDENTIFIER,
                              self.identifier_specificity, n_docs)


# --- Paraphrases ---

def paraphrase_row(claim_id, claim, relevant_docs, docs):
    share, shared = overlap(claim, [docs[doc_id] for doc_id in relevant_docs])
    return {'claim_id': claim_id, 'claim': claim, 'n_relevant': len(relevant_docs),
            'content_words': ' '.join(content_words(claim)), 'overlap_share': f'{share:.2f}',
            'overlapping_words': ' '.join(shared)}


def write(name, rows, columns):
    path = os.path.join(OUT_DIR, name)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\t'.join(columns) + '\n')
        for row in rows:
            f.write('\t'.join(str(row[c]) for c in columns) + '\n')
    n_claims = len({row['claim_id'] for row in rows})
    print(f'{len(rows):5d} rows, {n_claims:4d} claims -> {os.path.relpath(path)}')


def main():
    docs = load_documents()
    relevant = load_relevant()
    claims = usable_claims(load_claims(), relevant)
    matcher = RuleMatcher(docs)
    doc_words, df, postings = word_stats(docs)
    print(f'{len(claims)} usable train claims (D10), {len(docs)} documents')

    trap, fallback, multi = [], [], []
    for claim_id, claim in claims.items():
        relevant_docs = relevant[claim_id]
        if len(relevant_docs) >= 2:
            trap += exclusion_traps(claim_id, claim, relevant_docs, matcher)
            multi.append(words_in_some_relevant(claim_id, claim, relevant_docs, doc_words, df))
        else:
            fallback += exclusion_fallbacks(claim_id, claim, relevant_docs, matcher, df, postings)

    terms = TermCandidates(claims, relevant, docs, matcher, df)
    phrase, identifier = [], []
    for claim_id in claims:
        phrase += terms.phrase_rows(claim_id)
        identifier += terms.identifier_rows(claim_id, len(docs))

    paraphrase = [paraphrase_row(claim_id, claim, relevant[claim_id], docs) for claim_id, claim in claims.items()]
    paraphrase.sort(key=lambda row: (-float(row['overlap_share']), int(row['claim_id'])))

    os.makedirs(OUT_DIR, exist_ok=True)
    write('exclusion_trap.tsv', trap, ['claim_id', 'claim', 'n_relevant', 'exclude', 'rule', 'relevant_kept',
                                       'relevant_removed', 'corpus_docs'])
    write('exclusion_fallback.tsv', fallback, ['claim_id', 'claim', 'exclude', 'rule', 'rarest_word', 'distractors'])
    write('multi_relevant.tsv', multi, ['claim_id', 'claim', 'n_relevant', 'words_in_some_relevant_docs'])
    write('phrase.tsv', phrase, TERM_COLUMNS)
    write('identifier.tsv', identifier, TERM_COLUMNS)
    write('paraphrase.tsv', paraphrase, ['claim_id', 'claim', 'n_relevant', 'content_words', 'overlap_share',
                                         'overlapping_words'])


if __name__ == '__main__':
    main()
