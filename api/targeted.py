"""
Shared definitions for the targeted constraint set (targeted_set_design.md, decided 2026-10-27).
Used by api/targeted_candidates.py, api/targeted_draft.py and api/targeted_build.py, so all three apply exactly
the same rules. Everything here reads only the corpus, the train claims and the train qrels: never a run file.
"""
import bisect
import collections
import os
import re

from common import ROOT, words_of

CLAIMS = os.path.join(ROOT, 'data', 'scifact_queries_train.tsv')
QRELS = os.path.join(ROOT, 'data', 'scifact_qrels_train.tsv')
TARGETED_DIR = os.path.join(ROOT, 'data', 'targeted')

# The stopword list of Lucene's default English analyzer, the one B1 uses (so it is not chosen by us).
STOPWORDS = frozenset('a an and are as at be but by for if in into is it no not of on or such that the their '
                      'then there these they this to was will with'.split())


# --- Claims and their relevant documents ---

def load_claims():
    """{claim_id: text} of the train claims (D1: the targeted set is built from train only)."""
    with open(CLAIMS, encoding='utf-8') as f:
        return dict(line.rstrip('\r\n').split('\t', 1) for line in f if line.strip())


def load_relevant():
    """{claim_id: set of relevant doc ids} from the train qrels."""
    relevant = collections.defaultdict(set)
    with open(QRELS, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            claim_id, doc_id, relevance = line.rstrip('\r\n').split('\t')
            if int(relevance) > 0:
                relevant[claim_id].add(doc_id)
    return dict(relevant)


def usable_claims(claims, relevant):
    """D10: each claim text at most once. Returns {claim_id: text}, sorted by id.
    - A claim without a relevant document is dropped.
    - A text that appears under several ids keeps its lowest id if all of them have the same relevant documents,
      and is dropped if they differ (the ground truth would be ambiguous)."""
    ids_by_text = collections.defaultdict(list)
    for claim_id, text in claims.items():
        if relevant.get(claim_id):
            ids_by_text[text.strip().lower()].append(claim_id)

    usable = {}
    for ids in ids_by_text.values():
        ids.sort(key=int)
        first = ids[0]
        if all(relevant[i] == relevant[first] for i in ids):
            usable[first] = claims[first]
    return dict(sorted(usable.items(), key=lambda item: int(item[0])))


# --- Words ---

def content_words(text):
    """The words of a text (words_of: lowercase, split on non-alphanumeric) without stopwords and numbers,
    each once, in order of first appearance."""
    words = []
    for word in words_of(text):
        if word not in STOPWORDS and not word.isdigit() and word not in words:
            words.append(word)
    return words


def word_stats(docs):
    """Three views of which words are in which documents (words as words_of gives them):
    doc_words = {doc_id: set of words}, df = {word: number of documents}, postings = {word: set of doc ids}."""
    doc_words = {doc_id: set(words_of(text)) for doc_id, text in docs.items()}
    df = collections.Counter(word for words in doc_words.values() for word in words)
    postings = collections.defaultdict(set)
    for doc_id, words in doc_words.items():
        for word in words:
            postings[word].add(doc_id)
    return doc_words, df, postings


def rarest_content_word(text, df):
    """The text's content word found in the fewest documents (ties: alphabetical), or None."""
    known = [word for word in content_words(text) if df[word] > 0]
    if not known:
        return None
    return min(known, key=lambda word: (df[word], word))


def distractors(rule_docs, rarest, postings, relevant_docs):
    """D3 fallback exclusions: documents that match the rule and contain the claim's rarest content word,
    other than the relevant ones."""
    return (rule_docs & postings[rarest]) - relevant_docs


def overlap(text, relevant_texts):
    """D4: (share, words) = the share of the text's content words that occur in at least one relevant document,
    and those words. A paraphrase must at least halve the share of its claim."""
    words = content_words(text)
    in_relevant = set()
    for relevant_text in relevant_texts:
        in_relevant |= set(words_of(relevant_text))
    shared = [word for word in words if word in in_relevant]
    share = len(shared) / len(words) if words else 0.0
    return share, shared


# --- Rules (regular expressions on the raw corpus text, D2) ---

def term_pieces(term):
    """Runs of letters or numbers, lowercase (a decimal point stays inside its number): "IL-6" -> il, 6."""
    return re.findall(r'[a-z]+|\d+(?:\.\d+)?', term.lower())


def term_rule(term):
    """A rule (D2) from a phrase or identifier, as a suggestion: "IL-6" -> \\bil[ -]*6\\b,
    "randomized controlled trial" -> \\brandomized[ -]*controlled[ -]*trial\\b. Between pieces, spaces and
    hyphens are optional, so IL-6, IL 6 and IL6 all match. Spelling variants (randomised) are added by hand."""
    return r'\b' + r'[ -]*'.join(re.escape(piece) for piece in term_pieces(term)) + r'\b'


def term_docs(term, matcher):
    """The documents term_rule(term) matches, found quickly: every match contains all of the term's pieces
    literally, so only documents containing all of them are searched with the rule."""
    return matcher.docs(term_rule(term), must_contain=term_pieces(term))


class RuleMatcher:
    """Finds which documents a rule matches: case-insensitive, on the raw corpus text (D2).

    The whole corpus is searched as one string, one document per line, so a rule runs once, not once per
    document. A rule must not match across a line break (two documents); docs() raises ValueError if one
    does, for example a hand-written rule with \\s or . in it (write a space or [ -] instead)."""

    def __init__(self, docs):
        self.docs_text = docs
        self.lower = {doc_id: text.lower() for doc_id, text in docs.items()}
        self.ids = list(docs)
        self.text = '\n'.join(docs[doc_id] for doc_id in self.ids)
        # starts[i] = where document ids[i] begins in self.text
        self.starts, position = [], 0
        for doc_id in self.ids:
            self.starts.append(position)
            position += len(docs[doc_id]) + 1
        self.cache = {}

    def docs(self, rule, must_contain=()):
        """The set of doc ids the rule matches. must_contain (lowercase pieces of text that every match contains)
        makes it faster: only the documents containing all of them are searched. A search over the whole corpus
        takes about 0.2 s; with must_contain, a few milliseconds."""
        if rule not in self.cache:
            if must_contain:
                self.cache[rule] = self._search_some(rule, must_contain)
            else:
                self.cache[rule] = self._search_all(rule)
        return self.cache[rule]

    def _search_some(self, rule, must_contain):
        """Searches only the documents that contain every piece of must_contain."""
        found = set()
        for doc_id in self.ids:
            if all(piece in self.lower[doc_id] for piece in must_contain):
                if re.search(rule, self.docs_text[doc_id], re.IGNORECASE):
                    found.add(doc_id)
        return found

    def _search_all(self, rule):
        """Searches the whole corpus at once and maps every match back to its document."""
        found = set()
        for match in re.finditer(rule, self.text, re.IGNORECASE):
            if '\n' in match.group():
                raise ValueError(f'rule {rule!r} matched across two documents: {match.group()[:60]!r}')
            document_number = bisect.bisect_right(self.starts, match.start()) - 1
            found.add(self.ids[document_number])
        return found
