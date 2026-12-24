"""
Final ordering of the search agent's documents (2026-12-24, a development test asked by Aris): the agent ranks the
documents it graded by its own grade (0-3), then by the order it found them, so among, say, twenty grade-3 passages
the first ten found make the top 10. This step asks a model once per request to put the agent's first K documents
in order, listwise, in the manner of RankGPT (Sun et al. 2023, "Is ChatGPT Good at Search?"): the passages are
numbered and the model answers with the numbers, most relevant first ("[3] > [1] > ..."). Numbers it leaves out keep
their order after the ones it gave; the documents below K are not touched.

It reads the saved agent sessions, so the agent is not run again: the grades within the first b calls give the
ranking a budget of b would have produced (as api/run_agent.py writes it), and its first K documents are reordered.
The passage shown is the text the agent saw (title and segment), cut to PASSAGE_WORDS words.

    python api/final_order.py --sessions results/dev/E4-deepseek-v4.1-flash-think_rag24-dev_sessions.jsonl
        --split rag24-dev --model deepseek-v4.1-flash-think --budgets 10,20 --k 20 --max-cost 0.05
Writes E4-b<b>-<model>-ord<K>_<split>.tsv next to the sessions file (V2.1 docids for MS MARCO).
"""
import argparse
import hashlib
import json
import os
import re
import sys

from collections_for import web_collection
from common import ROOT
from llm import LLM, MODELS

PASSAGE_WORDS = 120
ANSWER_TOKENS = 300
SYSTEM = 'You are RankGPT, an intelligent assistant that can rank passages based on their relevancy to the query.'
INTRO = ('I will provide you with {n} passages, each indicated by a numerical identifier []. Rank the passages based '
         'on their relevance to the search query: {query}\n\n')
OUTRO = ('\nSearch Query: {query}\nRank the {n} passages above based on their relevance to the search query. The '
         'passages should be listed in descending order using identifiers. The most relevant passages should be '
         'listed first. The output format should be [] > [], e.g., [1] > [2]. Only respond with the ranking results, '
         'do not say any word or explain.')


def prompt_sha256():
    return hashlib.sha256((SYSTEM + '\n' + INTRO + OUTRO).encode('utf-8')).hexdigest()


def agent_ranking(session, budget):
    """The agent's own ranking within the first `budget` calls: by grade, then by discovery order."""
    judged = [(doc, j) for doc, j in session['judged'].items() if j['call'] <= budget]
    judged.sort(key=lambda dj: (-dj[1]['grade'], -dj[1].get('score', 0), dj[1]['order']))
    return [doc for doc, _ in judged]


def order(numbers_text, n):
    """'[3] > [1] > ...' -> 0-based positions, each once, the ones left out appended in their old order."""
    seen = []
    for m in re.finditer(r'\[(\d+)\]', numbers_text):
        i = int(m.group(1)) - 1
        if 0 <= i < n and i not in seen:
            seen.append(i)
    return seen + [i for i in range(n) if i not in seen]


def reorder(llm, query, docs, documents):
    passages = ''.join(f'[{i}] {" ".join(documents[d].split()[:PASSAGE_WORDS])}\n'
                       for i, d in enumerate(docs, start=1))
    text = INTRO.format(n=len(docs), query=query) + passages + OUTRO.format(n=len(docs), query=query)
    answer = llm.chat([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}])
    return [docs[i] for i in order(answer, len(docs))], answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', required=True, help='an agent sessions file (relative to the repository)')
    ap.add_argument('--split', required=True)
    ap.add_argument('--model', required=True, choices=sorted(MODELS))
    ap.add_argument('--budgets', default='10,20')
    ap.add_argument('--k', type=int, default=20, help='how many of the agent\'s first documents are reordered')
    ap.add_argument('--max-cost', type=float, required=True)
    args = ap.parse_args()
    web = web_collection(args.split)
    if web is None:
        sys.exit('For the web splits only.')
    web.activate()
    documents = web.Documents()
    path = os.path.join(ROOT, args.sessions)
    with open(path, encoding='utf-8') as f:
        sessions = [json.loads(line) for line in f if line.strip()]
    out_dir = os.path.dirname(path)
    development = os.path.basename(out_dir) == 'dev'
    llm = LLM(args.model, prompt_sha256(), 1, args.max_cost, development=development, max_tokens=ANSWER_TOKENS)
    log = []
    try:
        for b in [int(x) for x in args.budgets.split(',')]:
            out = os.path.join(out_dir, f'E4-b{b}-{args.model}-ord{args.k}_{args.split}.tsv')
            with open(out, 'w', encoding='utf-8', newline='\n') as f:
                for s in sessions:
                    ranked = agent_ranking(s, b)
                    head, tail = ranked[:args.k], ranked[args.k:]
                    if len(head) > 1:
                        head, answer = reorder(llm, s['request'], head, documents)
                        log.append({'query_id': s['query_id'], 'budget': b, 'k': len(head), 'answer': answer})
                    final = head + tail
                    for rank, doc in enumerate(final, start=1):
                        f.write(f'{s["query_id"]}\t{rank}\t{web.docid(doc)}\t{len(final) - rank + 1}\n')
            print(f'budget {b}: {out}')
    finally:
        print(llm.summary())
    with open(os.path.join(out_dir, f'E4-{args.model}-ord{args.k}_{args.split}_answers.jsonl'), 'w',
              encoding='utf-8', newline='\n') as f:
        for entry in log:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
