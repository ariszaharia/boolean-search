"""
E4: a multi-call search agent in the style of Clarke & Smucker, "Boolean queries are all you need?" (arXiv
2607.11362, the Vole), adapted to SciFact. Used by api/run_agent.py; H8 (hypotheses.md) compares it with E2.

As in the paper:
  - The model gets instructions, the request and the transcript so far (append-only, so the provider can cache it),
    and answers each step with exactly one JSON action: run a new Boolean query (same language and engine as E1),
    see more results of an earlier query, read a whole abstract, or stop.
  - Every document it is shown, it grades 0-3 with a short reason. Documents already graded are skipped and the model
    is told how many were skipped.
  - The final ranking is the graded documents, by grade and then by the order they were found. External relevance
    judgments are only used afterwards, by the harness.
Adapted to SciFact (a claim has 1 or 2 relevant abstracts, not dozens; abstracts are short; the budget is small):
  - A query or "more" shows SHOW_N results at a time, each as its first SNIPPET_WORDS words (title and start), not one
    200-word snippet per call.
  - At most max_calls model calls (the run's budget) and MAX_JUDGED graded documents per request (a run may set
    another limit: max_judged).
  - Development (train only, results/agent_dev_log.tsv): v1 searched too narrowly (74 of 144 searches empty, 3.7
    documents graded per claim); v2 tells the model to start broad and narrow only on many results, shows 5 results
    instead of 3, and runs up to 20 calls.
  - The model is not told the number of calls left, so the state after b calls is what a budget of b would have
    given: one run at the largest budget also gives the runs at smaller budgets (H8 compares several budgets).
  - A query's results are ranked by shortest substring ranking (SSR, C = 42), as in the paper (cpp/src/ssr_scorer.cpp,
    boolean_cli's ssr option).
"""
import hashlib
import json
import re

import engine
from common import load_documents

SHOW_N = 5          # development v1 (2026-11-24): 3
SNIPPET_WORDS = 60
MAX_JUDGED = 30
ENGINE_K = 100
ANSWER_TOKENS = 400
RANKING = 'ssr'   # how the engine orders a query's results (boolean_cli's last argument)

AGENT_PROMPT = """You are a search agent. You look for the scientific abstracts that are evidence for or against a request (a claim about a scientific finding, sometimes with an extra sentence about which papers to leave out), in a corpus of about 5,000 abstracts (title and abstract). Usually only one or two abstracts are the evidence, and they may word things differently from the request.

Your only search tool is an exact-match Boolean engine. Query language (prefix notation; every operator goes inside parentheses):
  (^ A B ...)      AND: documents that contain all of A, B, ...
  (+ A B ...)      OR: documents that contain at least one of A, B, ...
  (- A B ...)      NOT: documents that match A but none of B, ...; at least two operands, the first one is what you want
  "nitric oxide"   an exact phrase, in double quotes
  vasospasm        one exact word
Words are matched exactly, ignoring case: no stemming and no synonyms, so write the variants you need with OR, for example (+ tumor tumors tumour tumours). Hyphens and other punctuation separate words, so "g to a" matches G-to-A. Write Greek letters as their names (alpha, beta, kappa). The results of a query are ranked by its matches in each document: documents where the parts of the query occur close together, and often, come first.

How to search well:
  - Start broad: AND only the 2 most specific concepts of the request (a gene, protein, drug, disease, organism, cell type, method or measured quantity), each as a large OR of its variants: plurals, spellings, abbreviations, synonyms, broader names (a drug class for a drug). For example (^ urease (+ helicobacter pylori)), not (^ urease (+ helicobacter pylori) (+ subunit subunits) (+ pentamer pentameric)).
  - A search that matches no documents wastes a step. Add a third AND part only when a search matches more than about 50 documents. When a search matches nothing or only a few documents, make the next one broader, never narrower: drop an AND part, add variants, shorten phrases, or use the wording you saw in the abstracts.
  - Look at the results before searching again: "more" shows the next results of a search that worked. Do not repeat a query.
  - If the request rules papers out (for example "Ignore studies in mice"), write (- ...) with every common form of it, and grade such papers 0. A claim that says something does not happen ("no", "not", "lack of") rules nothing out.

Grades, for every document you are shown:
  3  the abstract reports the finding the request is about (it supports or refutes it)
  2  about the same specific question, but not clearly that finding
  1  the same topic only
  0  not relevant, or ruled out by the request

Answer every step with exactly one JSON object and nothing else:
  {"judgments": {"<doc id>": [<grade>, "<reason, at most 10 words>"], ...}, "action": "search", "query": "<Boolean query>"}
  {"judgments": {...}, "action": "more", "search": <number of an earlier search>}
  {"judgments": {...}, "action": "read", "doc": "<doc id>"}
  {"judgments": {...}, "action": "stop"}
"judgments" grades every document shown to you since your last answer (use {} when there are none). "more" shows the next results of that search; "read" shows a whole abstract. Stop when you have found the evidence (grade 3) and more searching is unlikely to find another, or when you cannot find anything more. You have a limited number of steps, so do not waste them."""


# MS MARCO V2.1 (TREC 2024 RAG topics): the same agent, told about web passages and many relevant passages per
# question; the grades are UMBRELA's (the scale of the track's judgments). Draft of 2026-12-22, developed only on
# rag24-dev. The example query is not about any topic. v2 (2026-12-24): the last paragraph asks it to find as many
# passages of grade 2 or 3 as it can and to stop only after several searches find nothing new (as the Vole paper's
# instructions); v1 stopped by itself after about 4 searches (dev part a: 8.1 calls, 18 of 20 stopped).
WEB_AGENT_PROMPT = """You are a search agent. You look for web passages that answer a question someone asked a web search engine, in a corpus of about 113 million passages (each is the title of a web page and about 170 words of its text). A question usually has many relevant passages, often dozens, and they word things in many different ways.

Your only search tool is an exact-match Boolean engine. Query language (prefix notation; every operator goes inside parentheses):
  (^ A B ...)        AND: passages that contain all of A, B, ...
  (+ A B ...)        OR: passages that contain at least one of A, B, ...
  (- A B ...)        NOT: passages that match A but none of B, ...; at least two operands, the first one is what you want
  "climate change"   an exact phrase, in double quotes
  inflation          one exact word
Words are matched exactly, ignoring case: no stemming and no synonyms, so write the variants you need with OR, for example (+ tax taxes taxation). Hyphens and other punctuation separate words, so "covid 19" matches COVID-19. The results of a query are ranked by its matches in each passage: passages where the parts of the query occur close together, and often, come first.

How to search well:
  - Start with the 2 most specific concepts of the question (a person, place, organization, product, event, condition, substance, activity or measured quantity), each as an OR of its variants: plurals, spellings, abbreviations, synonyms. For example (^ (+ "minimum wage" "minimum wages") (+ inflation prices)). Never use general words (what, how, why, ways, reasons, effects, benefits, best) as a concept.
  - The corpus is large, so a search may match thousands of passages; that is fine, the best matches come first. When a search matches nothing or only a few passages, make the next one broader: drop an AND part, add variants, shorten phrases, or use the wording you saw in the passages.
  - Look at the results before searching again: "more" shows the next results of a search that worked. Searches with other wordings of the question find other relevant passages. Do not repeat a query.
  - If the question rules something out, write (- ...) with every common form of it, and grade such passages 0.

Grades, for every passage you are shown:
  3  the passage is dedicated to the question and contains the exact answer
  2  the passage has some answer for the question, but it may be unclear or hidden among other information
  1  the passage is related to the question but does not answer it
  0  the passage has nothing to do with the question

Answer every step with exactly one JSON object and nothing else:
  {"judgments": {"<doc id>": [<grade>, "<reason, at most 10 words>"], ...}, "action": "search", "query": "<Boolean query>"}
  {"judgments": {...}, "action": "more", "search": <number of an earlier search>}
  {"judgments": {...}, "action": "read", "doc": "<doc id>"}
  {"judgments": {...}, "action": "stop"}
"judgments" grades every passage shown to you since your last answer (use {} when there are none). "more" shows the next results of that search; "read" shows a whole passage.
Your goal is to find as many passages of grade 2 or 3 as you can: a question usually has dozens. After a search that found good passages, use "more" to see its next results; then search again with other wordings, other aspects of the question, or the words you saw in good passages. Stop only when several searches in a row, with different wordings, have found no new passage of grade 2 or 3."""

# Development test (2026-12-24, Aris): the same web prompt, with a score 0-100 within the grade, so that the agent's
# own ranking has fewer ties (the grade alone left, say, twenty grade-3 passages in discovery order).
WEB_FINE_AGENT_PROMPT = WEB_AGENT_PROMPT.replace('Grades, for every passage you are shown:\n  3  the passage is dedicated to the question and contains the exact answer\n  2  the passage has some answer for the question, but it may be unclear or hidden among other information\n  1  the passage is related to the question but does not answer it\n  0  the passage has nothing to do with the question\n\nAnswer every step with exactly one JSON object and nothing else:\n  {"judgments": {"<doc id>": [<grade>, "<reason, at most 10 words>"], ...}, "action": "search", "query": "<Boolean query>"}', 'Grades and scores, for every passage you are shown: a grade from 0 to 3,\n  3  the passage is dedicated to the question and contains the exact answer\n  2  the passage has some answer for the question, but it may be unclear or hidden among other information\n  1  the passage is related to the question but does not answer it\n  0  the passage has nothing to do with the question\nand a score from 0 to 100 that orders the passages within a grade: how directly, completely and reliably the passage answers the question, where 100 is the best passage one could hope for. The passages with the highest grade, and within it the highest score, are the ones shown first to the person who asked, so use the whole range and give passages of different quality different scores.\n\nAnswer every step with exactly one JSON object and nothing else:\n  {"judgments": {"<doc id>": [<grade>, <score>, "<reason, at most 10 words>"], ...}, "action": "search", "query": "<Boolean query>"}')
assert WEB_FINE_AGENT_PROMPT != WEB_AGENT_PROMPT

AGENT_PROMPTS = {'scifact': AGENT_PROMPT, 'web': WEB_AGENT_PROMPT, 'web-fine': WEB_FINE_AGENT_PROMPT}


def prompt_sha256(prompt=AGENT_PROMPT):
    return hashlib.sha256(prompt.encode('utf-8')).hexdigest()


def first_object(answer):
    """(the first JSON object in the model's answer, the answer cut right after it). Text before it (code fences,
    prose) is ignored. Whatever follows it is dropped: with thinking on, DeepSeek sometimes went on after its action
    and wrote made-up search results, grades and a stop (2026-12-24: 16% of its answers on rag24-test), which the
    model then took for real on later calls. Only the cut answer is kept in the conversation. An answer with
    nothing after its object is kept whole, as before. (None, answer) if there is no JSON object."""
    start = answer.find('{')
    if start < 0:
        return None, answer
    try:
        action, length = json.JSONDecoder().raw_decode(answer, start)
    except json.JSONDecodeError:
        return None, answer
    if not isinstance(action, dict):
        return None, answer
    rest = re.sub(r'```', '', answer[length:]).strip()
    return action, (answer if not rest else answer[:length])


def parse_action(answer):
    """The first JSON object in the model's answer (code fences and text around it ignored), or None."""
    return first_object(answer)[0]


INVALID_JSON = 'Your answer was not one valid JSON object. Answer again with exactly one JSON object as described.'
INVALID_ACTION = ('That action could not be carried out (unknown action, missing query, no such search number or '
                  'document). Answer with a valid action.')


def doc_id(value):
    """A document id as the model wrote it -> the bare id. The results show documents as "[doc 123]", and a model
    may copy the label ("doc 123", "[doc 123]") instead of the id alone (DeepSeek did, 2026-12-24: in 3 sessions
    every grade was dropped). Bare ids are unchanged, so earlier sessions replay the same."""
    text = str(value).strip()
    m = re.fullmatch(r'\[?\s*doc\s+(\S+?)\s*\]?', text, flags=re.IGNORECASE)
    return m.group(1) if m else text


class Session:
    """One request's search: the transcript, the searches, the graded documents and what the model must grade."""

    def __init__(self, qid, request, prompt=AGENT_PROMPT, max_judged=MAX_JUDGED):
        self.qid, self.request, self.max_judged = qid, request, max_judged
        self.messages = [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': f'Request: {request}'}]
        self.searches = []          # [{'query', 'docs', 'size', 'error', 'next'}]
        self.judged = {}            # doc -> {'grade', 'reason', 'order', 'call'}
        self.shown = []             # docs shown since the last answer, to be graded now
        self.calls, self.done, self.stop_reason = 0, False, None
        self.steps = []             # per call: {'answer', 'action', 'observation'}

    def finish(self, reason):
        self.done, self.stop_reason = True, reason

    def observe(self, text):
        """What the model will be shown after its last answer."""
        self.steps[-1]['observation'] = text

    def take_answer(self, answer, documents):
        """Handles one answer of the model: records its grades and carries out its action. Returns the Boolean query
        to run if the action is a search (the engine runs every session's searches of a step together), else None."""
        self.calls += 1
        action, kept = first_object(answer)
        self.messages.append({'role': 'assistant', 'content': kept})
        self.steps.append({'answer': answer, 'action': action, 'observation': None})
        if action is None:
            self.observe(INVALID_JSON)
            return None
        self.record_judgments(action)
        kind, query = action.get('action'), None
        if kind == 'stop':
            self.finish('model stopped')
        elif kind == 'search' and isinstance(action.get('query'), str) and action['query'].strip():
            query = ' '.join(action['query'].split())
            self.searches.append({'query': query, 'docs': [], 'size': 0, 'error': None, 'next': 0})
        elif kind == 'more' and isinstance(action.get('search'), int) and 1 <= action['search'] <= len(self.searches):
            self.observe(self.show(action['search'], documents))
        elif kind == 'read' and doc_id(action.get('doc')) in documents:
            self.observe(f'[doc {doc_id(action["doc"])}] {documents[doc_id(action["doc"])]}')
        else:
            self.observe(INVALID_ACTION)
        if len(self.judged) >= self.max_judged and not self.done:
            self.finish(f'{self.max_judged} documents graded')
        return query

    def record_judgments(self, action):
        """The grades of the documents shown since the last answer (others are ignored)."""
        judgments = action.get('judgments') if isinstance(action.get('judgments'), dict) else {}
        for doc, value in judgments.items():
            doc = doc_id(doc)
            if doc in self.judged or doc not in self.shown:
                continue
            grade, reason = (value[0], value[1] if len(value) > 1 else '') if isinstance(value, list) else (value, '')
            score = None
            if isinstance(value, list) and len(value) > 2 and isinstance(value[1], (int, float)):
                score, reason = max(0.0, min(100.0, float(value[1]))), value[2]   # [grade, score, reason] (web-fine)
            try:
                grade = max(0, min(3, int(grade)))
            except (TypeError, ValueError):
                continue
            self.judged[doc] = {'grade': grade, 'reason': str(reason)[:200], 'order': len(self.judged),
                                'call': self.calls}
            if score is not None:
                self.judged[doc]['score'] = score
        self.shown = []

    def show(self, number, documents):
        """Observation with the next SHOW_N unjudged results of search `number` (1-based)."""
        s = self.searches[number - 1]
        if s['error']:
            return f'Search {number} was rejected by the engine: {s["error"]}'
        if s['size'] == 0:
            return f'Search {number}: {s["query"]}\nIt matched no documents.'
        lines, skipped = [], 0
        while s['next'] < len(s['docs']) and len(lines) < SHOW_N:
            doc = s['docs'][s['next']]
            s['next'] += 1
            if doc in self.judged or doc in self.shown:
                skipped += 1
                continue
            self.shown.append(doc)
            snippet = ' '.join(documents[doc].split()[:SNIPPET_WORDS])
            lines.append(f'[doc {doc}] (result {s["next"]}) {snippet} ...')
        head = f'Search {number}: {s["query"]}\n{s["size"]} documents match.'
        if skipped:
            head += f' Skipped {skipped} you already graded.'
        if not lines:
            return head + ' No more new results for this search.'
        return head + '\n' + '\n'.join(lines)


def search_agent(requests, llm, max_calls, documents=None, prompt=AGENT_PROMPT, max_judged=MAX_JUDGED):
    """E4 for [(query_id, request)]. All sessions advance one call at a time together, so each step's new queries
    run in one engine call. documents: {doc id: text} (default SciFact's; MS MARCO: rag24.Documents()).
    Returns {query_id: Session}."""
    documents = load_documents() if documents is None else documents
    sessions = {qid: Session(qid, text, prompt, max_judged) for qid, text in requests}
    for step in range(max_calls):
        active = [s for s in sessions.values() if not s.done]
        if not active:
            break
        print(f'  step {step + 1}: {len(active)} active searches', flush=True)
        # 1. Every active session gets the model's next answer; a search is collected, not run yet.
        searches = []
        for s in active:
            query = s.take_answer(llm.chat(s.messages), documents)
            if query is not None:
                searches.append((f'{s.qid}#{len(s.searches)}', query))
        # 2. The engine runs all of this step's searches at once; each session is shown its first results.
        for key, (docs, size, error) in engine.run(searches, 'agent', k=ENGINE_K, ranking=RANKING).items():
            qid, number = key.rsplit('#', 1)
            s = sessions[qid]
            s.searches[int(number) - 1].update({'docs': docs, 'size': size, 'error': error})
            s.observe(s.show(int(number), documents))
        # 3. The observations go into the transcripts of the sessions that go on.
        for s in active:
            if not s.done:
                s.messages.append({'role': 'user', 'content': s.steps[-1]['observation']})
    for s in sessions.values():
        if not s.done:
            s.finish(f'budget of {max_calls} calls')
    return sessions


def ranking(session, budget=None):
    """The session's ranked documents: graded ones by grade, then by score when the agent gave one (web-fine), then
    by discovery order; with budget b, only the
    grades given within the first b calls (what a budget of b would have produced)."""
    judged = [(doc, j) for doc, j in session.judged.items() if budget is None or j['call'] <= budget]
    judged.sort(key=lambda dj: (-dj[1]['grade'], -dj[1].get('score', 0), dj[1]['order']))
    return [(doc, j['grade']) for doc, j in judged]
