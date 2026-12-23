"""
The planner (E1 and E2): an LLM turns a request (a claim, maybe with a constraint sentence) into one Boolean query
for the engine. Used by api/run_planner.py.

  E1  plan():  the model writes one query. A query the engine rejects (ParseError) goes back to the model with the
               engine's message, at most MAX_RETRIES times; a query still rejected after that is a failed query (it
               has no set size; hypotheses.md, H1 clarification).
  E2  relax(): where E1's valid query matched nothing, the same conversation continues: the model is asked for a
               broader query, at most MAX_RELAX_ROUNDS times (hypotheses.md, clarification of 2026-10-27).

The answer is cleaned (code fences and extra lines removed, Greek letters written as names, as in the corpus).
The prompt's examples are train claims that are not base claims of the targeted set, and their constraint sentences
are worded unlike the targeted set's fixed phrasings (api/targeted_draft.py), so the prompt does not rehearse the
targeted set. Each example query was checked to find its claim's relevant document at rank 1 (2026-10-27).
"""
import hashlib
import json
import re

import engine
from common import words_of
from greek import greek_to_names

MAX_RETRIES = 2
MAX_RELAX_ROUNDS = 2

SYSTEM_PROMPT = """You turn a request about scientific findings into ONE Boolean query for an exact-match search engine over scientific abstracts (title and abstract).

Query language (prefix notation; every operator goes inside parentheses):
  (^ A B ...)      AND: documents that contain all of A, B, ...
  (+ A B ...)      OR: documents that contain at least one of A, B, ...
  (- A B ...)      NOT: documents that match A but none of B, ...; it needs at least two operands, and the first one is what you want
  "nitric oxide"   an exact phrase, in double quotes
  vasospasm        one exact word
Words are matched exactly, ignoring case: there is no stemming and there are no synonyms, so write the variants you need with OR, for example (+ tumor tumors tumour tumours). Hyphens and other punctuation separate words, so "g to a" matches G-to-A. Write Greek letters as their names (alpha, beta, kappa).

How to write a good query:
  1. Use 2 or 3 concepts, never more than 3, joined with AND. A concept is a specific thing: a gene, protein, drug, disease, organism, cell type, method or measured quantity.
  2. Never use a general word as a concept on its own, not even inside an OR: effect, role, development, increase, decrease, reduce, upregulation, expression, regulation, level, levels, risk, acute, severe, patients, study, cells, function, activity.
  3. Write each concept as one word, or as an established name of 2 or 3 words that an abstract would use word for word ("nitric oxide", "embryonic stem cells"), with OR of its variants: plural forms, spellings, abbreviations, synonyms. Words that can be written with or without a hyphen or space need both forms: (+ proinflammatory "pro inflammatory"), (+ pd1 "pd 1"). Never put wording copied from the request in quotes.
  4. The claim may say that something does not happen. Words like no, not, lack, absence, without, fails, deficiency, less, lower, negatively are part of the claim: keep the concept they apply to as a normal AND operand, and never write (- ...) for them.
  5. Write (- ...) only when the request adds a separate sentence that rules something out of the results, and then exclude every common form of it. Otherwise the query has no (- ...) at all.
  6. If the request requires a specific term to appear, make that term one of the AND operands (it counts as one of the concepts).
Answer in exactly three lines and nothing else:
  Concepts: the 2 or 3 concepts you chose, separated by ;
  Exclude: what the request explicitly rules out of the results, or none
  Query: the query, on one line (with (- ...) only if Exclude is not none)"""

# (train claim id, request, concepts, exclude, query). Constraint sentences worded unlike the targeted set's phrasings.
EXAMPLES = [
    ('1125', 'Systemic immunosuppressive (IS) therapy does not enhance the chance of cancer mortality in patients '
             'with inflammatory eye disease (IED)',
     'immunosuppressive therapy; cancer; inflammatory eye disease', 'none',
     '(^ (+ immunosuppressive immunosuppression) (+ cancer malignancy) (+ "eye disease" "ocular inflammation" uveitis))'),
    ('334', 'Depletion of nitric oxide is responsible for vasospasm.',
     'nitric oxide; vasospasm', 'none',
     '(^ "nitric oxide" vasospasm)'),
    ('566', 'In S. cerevisiae, the absence of RNA surveillance pathways reduces sensitivity to high iron conditions.',
     'RNA surveillance; iron; S. cerevisiae', 'none',
     '(^ "rna surveillance" iron (+ cerevisiae yeast))'),
    ('326', 'Deletion of ATM and Rad3 related protein leads to acute tissue loss. Ignore any work done in rats.',
     'ATR (ATM and Rad3 related); deletion', 'rats',
     '(- (^ (+ atr "atm and rad3 related") (+ deletion knockout)) (+ rat rats))'),
    ('1209', 'The deamination of cytidine to uridine on the minus strand of viral DNA can inactivate the viral genome '
             'by inducing G-to-A mutations. The paper has to discuss APOBEC3G.',
     'deamination; G-to-A mutation; APOBEC3G (required)', 'none',
     '(^ (+ deamination deaminase) (+ "g to a" hypermutation) apobec3g)'),
]
EXAMPLE_CLAIMS = [example[0] for example in EXAMPLES]

# MS MARCO V2.1 (TREC 2024 RAG topics: questions people asked a web search engine). The same rules, with the
# words about scientific claims and abstracts replaced; the rules for constraint sentences of the targeted set
# (negated claims, required terms) left out, since the topics have none. Draft of 2026-12-22, developed only on
# rag24-dev; examples from rag24-dev topics, each checked to find a grade-3 segment in its top 10.
WEB_SYSTEM_PROMPT = """You turn a question that someone asked a web search engine into ONE Boolean query for an exact-match search engine over web passages (the title of a web page and a passage of its text, about 170 words).

Query language (prefix notation; every operator goes inside parentheses):
  (^ A B ...)        AND: passages that contain all of A, B, ...
  (+ A B ...)        OR: passages that contain at least one of A, B, ...
  (- A B ...)        NOT: passages that match A but none of B, ...; it needs at least two operands, and the first one is what you want
  "climate change"   an exact phrase, in double quotes
  inflation          one exact word
Words are matched exactly, ignoring case: there is no stemming and there are no synonyms, so write the variants you need with OR, for example (+ tax taxes taxation). Hyphens and other punctuation separate words, so "covid 19" matches COVID-19.

How to write a good query:
  1. Use 2 or 3 concepts, never more than 3, joined with AND. A concept is a specific thing that a passage answering the question must mention: a person, place, organization, product, event, condition, substance, activity or measured quantity.
  2. Never use a general word as a concept on its own, not even inside an OR: what, how, why, way, ways, reason, reasons, effect, effects, impact, benefits, advantages, important, difference, use, used, people, best, good, bad, thing.
  3. Write each concept as one word, or as an established name of 2 or 3 words that a web page would use word for word ("social security", "vietnam war"), with OR of its variants: plural forms, spellings, abbreviations, synonyms. Words that can be written with or without a hyphen or space need both forms: (+ healthcare "health care"), (+ ebook "e book"). Never put wording copied from the question in quotes.
  4. Write (- ...) only when the question explicitly rules something out of the results. Otherwise the query has no (- ...) at all.
Answer in exactly three lines and nothing else:
  Concepts: the 2 or 3 concepts you chose, separated by ;
  Exclude: what the question explicitly rules out of the results, or none
  Query: the query, on one line (with (- ...) only if Exclude is not none)"""

# (rag24-dev topic id, question, concepts, exclude, query). Topics from outside the first 60 of the shuffled rag24-dev
# pool (development parts a, b, c of 20 stay clean); each query was checked on the full index (2026-12-22) to find
# grade-3 segments in its top 10 (grades in the top 10: 3 2 3 3 2 . 2 . 3 . / 2 . 3 2 . 3 2 . 2 . /
# 2 . 1 . 3 . 2 2 2 2 / 3 3 . 3 2 2 . . 3 .). The questions are copied as written, misspelling included.
WEB_EXAMPLES = [
    ('2024-25032', 'does aarp tend to be democratic or republican',
     'AARP; political party', 'none',
     '(^ aarp (+ democratic democrats republican republicans partisan nonpartisan bipartisan))'),
    ('2024-40831', 'how does aresenic impact development',
     'arsenic; development of children', 'none',
     '(^ arsenic (+ developmental neurodevelopment "child development" fetal prenatal))'),
    ('2024-34582', 'how can outsourcing contribute to income inequality?',
     'outsourcing; income inequality', 'none',
     '(^ (+ outsourcing offshoring) (+ inequality "income gap" "wage gap"))'),
    ('2024-141453', 'what happens if evidence is lost?',
     'evidence; lost or destroyed; court case', 'none',
     '(^ evidence (+ lost destroyed missing spoliation) (+ court trial case))'),
]

PROMPTS = {'scifact': (SYSTEM_PROMPT, EXAMPLES), 'web': (WEB_SYSTEM_PROMPT, WEB_EXAMPLES)}


def prompt_kind(split):
    """The planner prompt for a split: the web one for MS MARCO (rag24-*, V2.1; dl19, dl20, v1), else SciFact's."""
    return 'web' if split.startswith('rag24-') or split in ('dl19', 'dl20') else 'scifact'


def base_messages(kind='scifact'):
    """The shared start of every conversation: the system prompt and the examples as earlier turns."""
    system, examples = PROMPTS[kind]
    messages = [{'role': 'system', 'content': system}]
    for _, request, concepts, exclude, query in examples:
        answer = f'Concepts: {concepts}\nExclude: {exclude}\nQuery: {query}'
        messages += [{'role': 'user', 'content': request}, {'role': 'assistant', 'content': answer}]
    return messages


def prompt_sha256(kind='scifact'):
    """Fingerprint of the system prompt and the examples, recorded with every run."""
    return hashlib.sha256(json.dumps(base_messages(kind), sort_keys=True).encode('utf-8')).hexdigest()


# --- E1: writing a query ---

def clean(answer):
    """The query from a model answer: code fences removed; the text after "Query:" if there is such a line,
    otherwise the first non-empty line; Greek letters as names."""
    text = re.sub(r'```[a-zA-Z]*', '', answer).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    query_lines = [l for l in lines if l.lower().startswith('query:')]
    line = query_lines[0][len('query:'):].strip() if query_lines else (lines[0] if lines else '')
    return greek_to_names(line)


def retry_hint(error):
    """A short fixed explanation for the engine errors a model most often cannot fix from the message alone."""
    if "'-' needs at least two operands" in error:
        return 'If the request does not ask to rule anything out, remove the (- ...) part entirely. '
    if 'unexpected text after the query' in error:
        return 'The whole query must be one expression: wrap all parts in one (^ ...), and write nothing after it. '
    return ''


def write_queries(conversations, llm, max_retries=MAX_RETRIES):
    """Asks the model for a query at the end of each conversation ({query_id: messages}, each ending with a user
    turn) and sends a rejected query back with the engine's message, at most max_retries times.
    Returns {query_id: {'query', 'ok', 'attempts': [{'answer', 'query', 'error'}]}}; each conversation is extended
    in place with the rejected answers and messages, but not with the last answer."""
    result = {qid: {'query': '', 'ok': False, 'attempts': []} for qid in conversations}
    pending = list(conversations)
    for attempt in range(1 + max_retries):
        if not pending:
            break
        for i, qid in enumerate(pending, start=1):
            answer = llm.chat(conversations[qid])
            query = clean(answer)
            result[qid]['attempts'].append({'answer': answer, 'query': query, 'error': None})
            result[qid]['query'] = query
            if i % 25 == 0:
                print(f'  attempt {attempt + 1}: {i} / {len(pending)} queries written', flush=True)
        errors = engine.parse_errors([(qid, result[qid]['query'] or '(') for qid in pending])
        next_pending = []
        for qid in pending:
            if qid in errors:
                result[qid]['attempts'][-1]['error'] = errors[qid]
                conversations[qid] += [
                    {'role': 'assistant', 'content': result[qid]['attempts'][-1]['answer']},
                    {'role': 'user', 'content': f'The engine rejected this query: {errors[qid]}. '
                                                f'{retry_hint(errors[qid])}Answer again in the same three lines, '
                                                'with a corrected query.'}]
                next_pending.append(qid)
            else:
                result[qid]['ok'] = True
        pending = next_pending
    return result


def plan(requests, llm, kind='scifact'):
    """E1. requests: [(query_id, text)]. Returns (result, conversations): result as in write_queries, and the
    conversations (without the last answer), which E2 continues."""
    conversations = {qid: base_messages(kind) + [{'role': 'user', 'content': text}] for qid, text in requests}
    return write_queries(conversations, llm), conversations


# --- Reading a query back (E2's exclusion check, api/combine_e4_not.py) ---

QUERY_TOKEN = re.compile(r'\(|\)|"[^"]*"|[^\s()"]+')


def parse_tree(query):
    """A query as nested lists: (- (^ a "b c") d) -> ['-', ['^', 'a', '"b c"'], 'd']. Only for queries the engine
    has already accepted, so it does not check the syntax again."""
    tokens = QUERY_TOKEN.findall(query)

    def node(i):
        if tokens[i] != '(':
            return tokens[i], i + 1
        operator, children, i = tokens[i + 1], [], i + 2
        while tokens[i] != ')':
            child, i = node(i)
            children.append(child)
        return [operator] + children, i + 1

    return node(0)[0]


def to_query(node):
    """parse_tree's lists back to query text."""
    return node if isinstance(node, str) else '(' + ' '.join([node[0]] + [to_query(c) for c in node[1:]]) + ')'


def leaves(node):
    """Every word and phrase of a parsed query."""
    return [node] if isinstance(node, str) else [leaf for child in node[1:] for leaf in leaves(child)]


def excluded_words(query):
    """Every word inside the excluded operands (all but the first) of every (- ...) in the query, as the engine
    splits them (lowercase, alphanumeric runs)."""
    found = set()

    def walk(n):
        if isinstance(n, str):
            return
        if n[0] == '-':
            for operand in n[2:]:
                for leaf in leaves(operand):
                    found.update(words_of(leaf.strip('"')))
        for child in n[1:]:
            walk(child)

    walk(parse_tree(query))
    return found


# --- E2: relaxation ---

RELAX_MESSAGE = ('This query is valid but matched no documents. Write a broader query: fewer AND parts, more '
                 'variants and synonyms, shorter phrases. Keep every exclusion (- ...) and every term the request '
                 'requires. Answer again in the same three lines.')


def relax(first, conversations, llm, rounds=MAX_RELAX_ROUNDS):
    """E2 from E1's result and conversations (plan). For each valid E1 query with an empty set: up to `rounds`
    rounds in which the model is asked for a broader query; the first non-empty set ends them. A relaxed query that
    drops a word E1 excluded is rejected. Returns {query_id: {'query' (E2's), 'ok', 'e1_query', 'e1_size',
    'rounds': [{'attempts', 'query', 'ok', 'rejected', 'size'}]}}."""
    valid = [qid for qid in first if first[qid]['ok']]
    e1_sizes = engine.set_sizes([(qid, first[qid]['query']) for qid in valid])
    result = {qid: {'query': first[qid]['query'], 'ok': first[qid]['ok'], 'e1_query': first[qid]['query'],
                    'e1_size': e1_sizes.get(qid), 'rounds': []} for qid in first}
    pending = [qid for qid in valid if e1_sizes[qid] == 0]
    note = {qid: '' for qid in pending}       # a reminder for the next round, after a rejected relaxed query
    last_answer = {qid: first[qid]['attempts'][-1]['answer'] for qid in pending}
    for r in range(rounds):
        if not pending:
            break
        print(f'  relaxation round {r + 1}: {len(pending)} empty queries', flush=True)
        for qid in pending:
            conversations[qid] += [{'role': 'assistant', 'content': last_answer[qid]},
                                   {'role': 'user', 'content': note[qid] + RELAX_MESSAGE}]
        written = write_queries({qid: conversations[qid] for qid in pending}, llm)
        accepted = []
        for qid in pending:
            w = written[qid]
            last_answer[qid] = w['attempts'][-1]['answer']
            entry = {'attempts': w['attempts'], 'query': w['query'], 'ok': w['ok'], 'rejected': None, 'size': None}
            if w['ok']:
                dropped = sorted(excluded_words(result[qid]['e1_query']) - excluded_words(w['query']))
                if dropped:
                    entry['rejected'] = f'dropped the exclusion of: {" ".join(dropped)}'
                    note[qid] = f'Your last query dropped the exclusion of {" ".join(dropped)}; keep it. '
                else:
                    note[qid] = ''
                    accepted.append(qid)
            result[qid]['rounds'].append(entry)
        sizes = engine.set_sizes([(qid, written[qid]['query']) for qid in accepted])
        next_pending = []
        for qid in pending:
            if qid in sizes:
                result[qid]['rounds'][-1]['size'] = sizes[qid]
                result[qid]['query'] = written[qid]['query']
            if sizes.get(qid, 0) == 0:
                next_pending.append(qid)
        pending = next_pending
    return result
