"""
The language models: which ones exist, how each is pinned, and a client that caches every call and stops before
spending too much.

  - Every model is reached through the OpenAI-style chat API (the openai package): OpenAI itself, Google's
    OpenAI-compatible endpoint, OpenRouter (open-weights models, paid), and Ollama on this laptop.
  - Every call is cached in results/llm_cache/<alias>.jsonl, one JSON object per line: the key, the messages after
    the shared prompt, the answer, token counts, cost and time. The cache is also the log of every call and of the
    money spent; rerunning with the same settings costs nothing and gives the same answers.
  - Before any call the model is checked against its pinned version (free requests): the Ollama digest, Google's
    version string, OpenAI's id with its creation time (OpenAI lists no dated snapshot for GPT-6 models), or
    OpenRouter's dated model id served by the pinned provider.
"""
import datetime
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

from openai import InternalServerError, OpenAI, RateLimitError

from common import ROOT

MODELS = {
    'qwen2.5-7b': {'model': 'qwen2.5:7b', 'base_url': 'http://localhost:11434/v1', 'api_key_env': None,
                   'version': '845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e',
                   'description': 'Qwen2.5-7B-Instruct, Q4_K_M, local through Ollama'},
    # Free tier. The endpoint rejects seed; 'none' reasoning is rejected, so the lowest level is pinned explicitly
    # (tested 2026-11-11). min_interval: seconds between calls (free-tier requests per minute).
    'gemini-3.5-flash-lite': {'model': 'gemini-3.5-flash-lite',
                              'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
                              'api_key_env': 'GEMINI_API_KEY', 'version': '3.5-flash-lite-07-2026',
                              'params': {'reasoning_effort': 'minimal'}, 'seed': False, 'min_interval': 7,
                              'description': 'Gemini 3.5 Flash-Lite, reasoning effort minimal, Gemini API free tier'},
    # Open weights (Google's Gemma 4, Apache 2.0), reached for free through the Gemini API (the laptop cannot run
    # it). It always thinks first: the API refuses every setting that turns thinking off (tested 2026-12-06), and
    # the thought is written into the answer as <thought>...</thought>, which visible() removes. The thought counts
    # against the answer's token limit, so the limit is fixed high for every caller. The endpoint rejects seed.
    # The 26B mixture of experts (about 4B parameters active per token), not the 31B: on 2026-12-06 the free tier
    # answered every 31B call with 503 (high demand) for several minutes.
    'gemma-4-26b-a4b': {'model': 'gemma-4-26b-a4b-it',
                        'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
                        'api_key_env': 'GEMINI_API_KEY', 'version': '001', 'seed': False, 'min_interval': 2,
                        'max_tokens': 8192,
                        'description': 'Gemma 4 26B A4B IT (open weights, mixture of experts), thinking always on, '
                                       'temperature 0, Gemini API free tier'},
    # Paid (OpenAI). price: dollars per million (input, output) tokens, for the spending limits and the run record;
    # output includes hidden reasoning tokens. GPT-6 models accept temperature only with reasoning effort none.
    'gpt-6-sol': {'model': 'gpt-6-sol', 'base_url': 'https://api.openai.com/v1', 'api_key_env': 'OPENAI_API_KEY',
                  'version': 'gpt-6-sol created 1789405937', 'params': {'reasoning_effort': 'none'},
                  'price': (2.0, 10.0), 'account': 'openai', 'max_tokens_param': 'max_completion_tokens',
                  'description': 'OpenAI GPT-6 Sol, reasoning effort none, temperature 0'},
    # The small, cheap model of the same family (third-party price listings, 2026-11-14: 20x below Sol).
    'gpt-6-luna': {'model': 'gpt-6-luna', 'base_url': 'https://api.openai.com/v1', 'api_key_env': 'OPENAI_API_KEY',
                   'version': 'gpt-6-luna created 1789406102', 'params': {'reasoning_effort': 'none'},
                   'price': (0.10, 0.50), 'account': 'openai', 'max_tokens_param': 'max_completion_tokens',
                   'description': 'OpenAI GPT-6 Luna, reasoning effort none, temperature 0'},
    # The same model with reasoning on (medium), for comparison: the Vole paper's agent (gpt-5.5) leaves reasoning at
    # the API default and records reasoning tokens. Temperature is not sent (refused with reasoning on); the token cap
    # counts the hidden reasoning, so it is raised well above the agent's answer length.
    'gpt-6-luna-think': {'model': 'gpt-6-luna', 'base_url': 'https://api.openai.com/v1', 'api_key_env': 'OPENAI_API_KEY',
                         'version': 'gpt-6-luna created 1789406102',
                         'params': {'reasoning_effort': 'medium', 'temperature': None},
                         'max_tokens': 8000, 'price': (0.10, 0.50), 'account': 'openai',
                         'max_tokens_param': 'max_completion_tokens',
                         'description': 'OpenAI GPT-6 Luna, reasoning effort medium, default temperature'},
    # Open weights (MIT license), paid through OpenRouter; suggested by an advisor (an open model next to GPT-6
    # Luna). The id carries a date, so the weights do not change under it. OpenRouter sends a request to one of many
    # providers, some serving compressed (fp8/fp4) weights: the request is pinned to DeepSeek's own endpoint with no
    # fallback. Thinking is turned off, as for Luna (reasoning effort none). DeepSeek's endpoint takes no seed.
    # The price is DeepSeek's endpoint on OpenRouter (2026-12-22); the cost logged is the one OpenRouter reports.
    'deepseek-v4.1-flash': {'model': 'deepseek/deepseek-v4.1-flash-1214', 'base_url': 'https://openrouter.ai/api/v1',
                            'api_key_env': 'OPENROUTER_API_KEY', 'provider': 'deepseek',
                            'version': 'deepseek/deepseek-v4.1-flash-1214 via deepseek', 'seed': False,
                            'params': {'extra_body': {'provider': {'only': ['deepseek'], 'allow_fallbacks': False},
                                                      'reasoning': {'enabled': False}}},
                            'price': (0.15, 0.60), 'account': 'openrouter',
                            'description': 'DeepSeek V4.1 Flash 1214 (open weights), thinking off, temperature 0, '
                                           "through OpenRouter, DeepSeek's own endpoint"},
    # The same with thinking on, next to gpt-6-luna-think (the web agent's final runs). The token cap counts the
    # thinking, so it is raised well above the agent's answer length; DeepSeek ignores temperature when thinking.
    'deepseek-v4.1-flash-think': {'model': 'deepseek/deepseek-v4.1-flash-1214', 'base_url': 'https://openrouter.ai/api/v1',
                                  'api_key_env': 'OPENROUTER_API_KEY', 'provider': 'deepseek',
                                  'version': 'deepseek/deepseek-v4.1-flash-1214 via deepseek', 'seed': False,
                                  'params': {'extra_body': {'provider': {'only': ['deepseek'], 'allow_fallbacks': False},
                                                            'reasoning': {'enabled': True}},
                                             'temperature': None},
                                  'max_tokens': 8000, 'price': (0.15, 0.60), 'account': 'openrouter',
                                  'description': 'DeepSeek V4.1 Flash 1214 (open weights), thinking on, through '
                                                 "OpenRouter, DeepSeek's own endpoint"},
    # A stronger open model as the agent, a development test (Aris, 2026-12-24: can a newer open model beat dense
    # significantly under Vole's settings). Thinking on at the default effort, as DeepSeek. Pinned to the cheapest
    # endpoint; its mxfp4 weights are the format Moonshot serves the model in on its own endpoint.
    'kimi-k3.1-pro-think': {'model': 'moonshotai/kimi-k3.1-pro', 'base_url': 'https://openrouter.ai/api/v1',
                            'api_key_env': 'OPENROUTER_API_KEY', 'provider': 'kt/mxfp4',
                            'version': 'moonshotai/kimi-k3.1-pro via kt/mxfp4', 'seed': False,
                            'params': {'extra_body': {'provider': {'only': ['kt/mxfp4'], 'allow_fallbacks': False},
                                                      'reasoning': {'enabled': True}},
                                       'temperature': None},
                            'max_tokens': 8000, 'price': (0.30, 8.0), 'account': 'openrouter',
                            'description': 'Kimi K3.1 Pro (open weights), thinking on, through OpenRouter, '
                                           'kt endpoint (mxfp4)'},
    # Candidate hole-filling judges, open weights and neither of the two models the agent runs with (Aris,
    # 2026-12-24: the judge must be independent of both; it is chosen by its agreement with the official grades on
    # the rag24-dev calibration sample). Each pinned to one endpoint without 4-bit weights; thinking off where the
    # endpoint allows it (Mistral's and Tenstorrent's refuse: 'Reasoning is mandatory'), else low.
    'qwen4-35b-a3b': {'model': 'qwen/qwen4-35b-a3b', 'base_url': 'https://openrouter.ai/api/v1',
                      'api_key_env': 'OPENROUTER_API_KEY', 'provider': 'alibaba',
                      'version': 'qwen/qwen4-35b-a3b via alibaba',
                      'params': {'extra_body': {'provider': {'only': ['alibaba'], 'allow_fallbacks': False},
                                                'reasoning': {'enabled': False}}},
                      'price': (0.06, 0.36), 'account': 'openrouter',
                      'description': "Qwen4 35B-A3B (open weights), thinking off, temperature 0, Alibaba's endpoint"},
    'mistral-5-flash': {'model': 'mistralai/mistral-5-flash', 'base_url': 'https://openrouter.ai/api/v1',
                        'api_key_env': 'OPENROUTER_API_KEY', 'provider': 'mistral/zdr',
                        'version': 'mistralai/mistral-5-flash via mistral/zdr',
                        'params': {'extra_body': {'provider': {'only': ['mistral/zdr'], 'allow_fallbacks': False},
                                                  'reasoning': {'effort': 'low'}},
                                   'temperature': None},   # Mistral's endpoint takes no temperature
                        'max_tokens': 4000, 'price': (0.105, 0.30), 'account': 'openrouter',
                        'description': "Mistral 5 Flash (open weights, preview), thinking low (cannot be off), default temperature, "
                                       "Mistral's zero-retention endpoint"},
    'glm-5.3': {'model': 'z-ai/glm-5.3', 'base_url': 'https://openrouter.ai/api/v1',
                'api_key_env': 'OPENROUTER_API_KEY', 'provider': 'tenstorrent/fp8',
                'version': 'z-ai/glm-5.3 via tenstorrent/fp8',
                'params': {'extra_body': {'provider': {'only': ['tenstorrent/fp8'], 'allow_fallbacks': False},
                                          'reasoning': {'effort': 'low'}}},
                'max_tokens': 4000, 'price': (0.40, 0.80), 'account': 'openrouter',
                'description': 'GLM-5.3 (open weights), thinking low (cannot be off), temperature 0, Tenstorrent fp8 (the precision '
                               "of Z.AI's own endpoint)"},
}
TEMPERATURE = 0
SEED = 1
MAX_TOKENS = 200            # the planner's answer limit; the agent and the leakage probe pass their own
CACHE_DIR = os.path.join(ROOT, 'results', 'llm_cache')

# Spending (Aris's prepaid credit: $5 at OpenAI, $10 at OpenRouter). A run stops before a call once it has spent
# max_cost (default DEFAULT_MAX_COST), or once everything ever logged on the model's account reaches the account's
# limit: the development limit for development runs (so the rest stays for the full runs), the total otherwise.
DEFAULT_MAX_COST = 1.0
SPEND_LIMITS = {'openai': {'development': 2.60, 'total': 4.90},   # development raised from 1.80 (2026-12-23, Aris: Luna agent dev test at budget 50), then 2.40 -> 2.60 (2026-12-24, Aris: holes of the DeepSeek dev test; the final rag24-test run counts too)
                'openrouter': {'development': 3.00, 'total': 9.50}}   # development 1.00 -> 2.00 (2026-12-24: the final rag24-test runs and judges count too; Aris: dev test of max judged 100), then 2.00 -> 3.00 (2026-12-24, Aris: Kimi K3.1 Pro agent dev test)
RATE_LIMIT_WAITS = [30, 60, 120]   # seconds to wait after each 429 before giving up (a daily limit does not clear)
EMPTY_RESPONSE_WAITS = [10, 30, 60]   # seconds to wait after an answer with no choices before asking again
BUSY_WAITS = [30, 60, 120, 300, 600]   # seconds to wait after each 503 (the free tier's "high demand")
THOUGHT = re.compile(r'<thought>.*?(</thought>|$)', re.DOTALL)


def visible(answer):
    """The answer without the model's thought (Gemma 4 writes it as <thought>...</thought>; no other model here
    writes one, so their answers are unchanged)."""
    return THOUGHT.sub('', answer).strip() if '<thought>' in answer else answer


def request_settings(alias, max_tokens=None):
    """What is sent with every call besides the messages; also part of the cache key."""
    config = MODELS[alias]
    settings = {'temperature': TEMPERATURE,
                config.get('max_tokens_param', 'max_tokens'): config.get('max_tokens') or max_tokens or MAX_TOKENS}
    if config.get('seed', True):
        settings['seed'] = SEED
    settings.update(config.get('params', {}))
    return {k: v for k, v in settings.items() if v is not None}   # a None param is left out of the request


def get_json(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
        return json.load(r)


def check_version(alias):
    """Stops if the model behind the alias is not the pinned version."""
    config = MODELS[alias]
    url = config['base_url']
    if url.startswith('https://api.openai.com/'):
        key = os.environ[config['api_key_env']]
        try:
            info = get_json('https://api.openai.com/v1/models/' + config['model'], {'Authorization': 'Bearer ' + key})
        except urllib.error.HTTPError as e:
            raise SystemExit(f'{config["model"]}: OpenAI does not list this model id (HTTP {e.code}).')
        found = f'{info["id"]} created {info["created"]}'
    elif url.startswith('https://generativelanguage.googleapis.com/'):
        info = get_json('https://generativelanguage.googleapis.com/v1beta/models/' + config['model'],
                        {'x-goog-api-key': os.environ[config['api_key_env']]})
        found = info.get('version')
    elif url.startswith('https://openrouter.ai/'):
        try:
            info = get_json(f'https://openrouter.ai/api/v1/models/{config["model"]}/endpoints')['data']
        except urllib.error.HTTPError as e:
            raise SystemExit(f'{config["model"]}: OpenRouter does not list this model id (HTTP {e.code}).')
        providers = {endpoint['tag'] for endpoint in info['endpoints']}
        found = f'{info["id"]} via {config["provider"]}' if config['provider'] in providers else \
            f'{info["id"]} without the {config["provider"]} endpoint'
    elif 'localhost:11434' in url:
        tags = get_json('http://localhost:11434/api/tags')
        found = {m['name']: m['digest'] for m in tags['models']}.get(config['model'])
    else:
        return
    if found != config['version']:
        raise SystemExit(f'{config["model"]}: the provider reports "{found}", not the pinned "{config["version"]}". '
                         f'Do not run with another model; pin the new one first.')


def logged_spending(account):
    """Dollars of every call ever logged on one account, over the cache files of its models."""
    total = 0.0
    for alias, config in MODELS.items():
        path = os.path.join(CACHE_DIR, f'{alias}.jsonl')
        if config.get('account') != account or not os.path.isfile(path):
            continue
        with open(path, encoding='utf-8') as f:
            total += sum(json.loads(line).get('cost_usd') or 0 for line in f if line.strip())
    return total


class LLM:
    """Chat completions with a cache. chat() returns the answer text; calls and cache_hits count what happened,
    cost, prompt_tokens and completion_tokens what the new calls used.

    prompt_hash and prompt_len describe the caller's shared prompt (its fingerprint, and how many messages of every
    conversation it is): the log keeps only the messages after it."""

    def __init__(self, alias, prompt_hash, prompt_len, max_cost=None, development=False, max_tokens=None):
        self.alias, self.config = alias, MODELS[alias]
        self.prompt_hash, self.prompt_len = prompt_hash, prompt_len
        self.settings = request_settings(alias, max_tokens)
        self.max_cost = max_cost if max_cost is not None else DEFAULT_MAX_COST
        account = self.config.get('account')
        if account:
            self.spend_limit = SPEND_LIMITS[account]['development' if development else 'total']
            self.spent_before = logged_spending(account)
        self.calls = self.cache_hits = 0
        self.cost, self.prompt_tokens, self.completion_tokens = 0.0, 0, 0
        self.last_call = 0.0
        check_version(alias)
        key = os.environ[self.config['api_key_env']] if self.config['api_key_env'] else 'ollama'
        self.client = OpenAI(base_url=self.config['base_url'], api_key=key)
        os.makedirs(CACHE_DIR, exist_ok=True)
        self.cache_path = os.path.join(CACHE_DIR, f'{alias}.jsonl')
        self.cache = {}
        if os.path.isfile(self.cache_path):
            with open(self.cache_path, encoding='utf-8') as f:
                for line in f:
                    entry = json.loads(line)
                    self.cache[entry['key']] = entry['answer']

    def key(self, messages):
        call = {'model': self.config['model'], 'version': self.config['version'], **self.settings,
                'messages': messages}
        return hashlib.sha256(json.dumps(call, sort_keys=True).encode('utf-8')).hexdigest()

    def chat(self, messages):
        key = self.key(messages)
        if key in self.cache:
            self.cache_hits += 1
            return visible(self.cache[key])
        for wait in EMPTY_RESPONSE_WAITS + [None]:
            r = self.call(messages)
            if r.choices:
                break
            # OpenRouter sometimes answers with no choices (an upstream error in the body, 2026-12-24 with Mistral 5
            # Flash after 953 judge calls): wait and ask again; nothing was cached for this call.
            if wait is None:
                raise SystemExit(f'{self.config["model"]}: no answer after {len(EMPTY_RESPONSE_WAITS) + 1} tries '
                                 f'({getattr(r, "error", None)}). The calls made so far are cached.')
            print(f'  empty response ({getattr(r, "error", None)}); asking again in {wait} s', flush=True)
            time.sleep(wait)
        answer = r.choices[0].message.content or ''
        self.calls += 1
        entry = {'key': key, 'model': self.config['model'], 'version': self.config['version'],
                 'prompt_sha256': self.prompt_hash, 'messages_after_prompt': messages[self.prompt_len:],
                 'answer': answer,
                 'prompt_tokens': r.usage.prompt_tokens if r.usage else None,
                 'completion_tokens': r.usage.completion_tokens if r.usage else None,
                 'time': datetime.datetime.now().isoformat(timespec='seconds')}
        if 'price' in self.config and r.usage:
            details = getattr(r.usage, 'completion_tokens_details', None)
            entry['reasoning_tokens'] = getattr(details, 'reasoning_tokens', None)
            entry['served_model'] = getattr(r, 'model', None)
            if getattr(r, 'provider', None):
                entry['served_provider'] = r.provider
            price_in, price_out = self.config['price']
            reported = getattr(r.usage, 'cost', None)   # OpenRouter reports what the call cost; OpenAI does not
            entry['cost_usd'] = reported if reported is not None else \
                (r.usage.prompt_tokens * price_in + r.usage.completion_tokens * price_out) / 1e6
            self.cost += entry['cost_usd']
            self.prompt_tokens += r.usage.prompt_tokens
            self.completion_tokens += r.usage.completion_tokens
        with open(self.cache_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        self.cache[key] = answer
        return visible(answer)

    def call(self, messages):
        """One API call, after the spending checks, spaced by min_interval; a 429 (too many requests) is waited out
        RATE_LIMIT_WAITS times, then the run stops. Every finished call is already cached, so a rerun continues."""
        if 'price' in self.config:
            if self.cost >= self.max_cost:
                raise SystemExit(f'Cost cap reached: about ${self.cost:.3f} spent in this run ({self.calls} calls, '
                                 f'cap ${self.max_cost:.2f}). The calls are cached; rerun with a higher --max-cost.')
            if self.spent_before + self.cost >= self.spend_limit:
                raise SystemExit(f'Spending limit reached: about ${self.spent_before + self.cost:.3f} logged on the '
                                 f'{self.config["account"]} account (limit ${self.spend_limit:.2f}). Stopped before '
                                 f'the next call; the calls are cached.')
        rate_waits, busy_waits = list(RATE_LIMIT_WAITS), list(BUSY_WAITS)
        while True:
            pause = self.config.get('min_interval', 0) - (time.monotonic() - self.last_call)
            if pause > 0:
                time.sleep(pause)
            try:
                self.last_call = time.monotonic()
                return self.client.chat.completions.create(model=self.config['model'], messages=messages,
                                                           **self.settings)
            except RateLimitError as e:
                if not rate_waits:
                    raise SystemExit(f'Rate limit still reached after {len(RATE_LIMIT_WAITS)} waits ({e}). Probably '
                                     f'the daily limit: rerun later; the {self.calls} calls made so far are cached.')
                wait = rate_waits.pop(0)
                print(f'  rate limit (429), waiting {wait} s', flush=True)
                time.sleep(wait)
            except InternalServerError as e:
                if not busy_waits:
                    raise SystemExit(f'The provider is still busy after {len(BUSY_WAITS)} waits ({e}). Rerun later; '
                                     f'the {self.calls} calls made so far are cached.')
                wait = busy_waits.pop(0)
                print(f'  provider busy ({e.status_code}), waiting {wait} s', flush=True)
                time.sleep(wait)

    def summary(self):
        """How the run used the model, for the printout."""
        text = f'{self.calls} model calls, {self.cache_hits} from the cache'
        return text + (f', about ${self.cost:.3f}' if 'price' in self.config else '')
