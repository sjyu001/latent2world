"""OpenAI-compatible chat/completions wrapper for the M3A agent (API models and vLLM servers).

Env: AW_LLM_BASE_URL (full chat/completions URL), AW_LLM_MODEL, AW_LLM_KEY_ENV (NAME of the variable holding
the key; unset = no Authorization header), AW_LLM_REASONING (low|medium|high, reasoning models only),
AW_LLM_MAX_TOKENS (2048), AW_LLM_TEMPERATURE (0), AW_LLM_TIMEOUT (300 s), AW_LLM_MAX_RETRY (5),
AW_LLM_USAGE_LOG (jsonl, one line per call), AW_LLM_RAW_LOG (jsonl, replies).
"""
import base64
import json
import os
import re
import time
from typing import Any, Optional

import numpy as np
import requests

from android_world.agents.infer import ERROR_CALLING_LLM, LlmWrapper, MultimodalLlmWrapper, array_to_jpeg_bytes

_GOAL_RE = re.compile(r'user goal/request is: (.*)')


class OpenAICompatWrapper(LlmWrapper, MultimodalLlmWrapper):
    """OpenAI-compatible /chat/completions wrapper configured by the AW_LLM_* environment."""

    RETRY_BASE_SECONDS = 5

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 key_env: Optional[str] = None):
        self.base_url = base_url or os.environ.get('AW_LLM_BASE_URL', '')
        self.model = model or os.environ.get('AW_LLM_MODEL', '')
        if not self.base_url or not self.model:
            raise RuntimeError('OpenAICompatWrapper needs AW_LLM_BASE_URL and AW_LLM_MODEL')
        key_env = key_env if key_env is not None else os.environ.get('AW_LLM_KEY_ENV', '')
        self.api_key = os.environ.get(key_env, '') if key_env else ''
        if key_env and not self.api_key:
            raise RuntimeError(f'AW_LLM_KEY_ENV={key_env} but that env var is empty/unset')
        self.reasoning = os.environ.get('AW_LLM_REASONING', '').strip()
        self.max_tokens = int(os.environ.get('AW_LLM_MAX_TOKENS', '2048'))
        self.temperature = float(os.environ.get('AW_LLM_TEMPERATURE', '0'))
        self.timeout = float(os.environ.get('AW_LLM_TIMEOUT', '300'))
        self.max_retry = max(1, int(os.environ.get('AW_LLM_MAX_RETRY', '5')))
        self.usage_log = os.environ.get('AW_LLM_USAGE_LOG', '')
        self.session = requests.Session()
        self.totals = {'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'errors': 0}
        print(f'[OpenAICompatWrapper] url={self.base_url} model={self.model} key_env={key_env or "-"} '
              f'reasoning={self.reasoning or "-"} max_tokens={self.max_tokens} usage_log={self.usage_log or "-"}',
              flush=True)

    @classmethod
    def encode_image(cls, image: np.ndarray) -> str:
        return base64.b64encode(array_to_jpeg_bytes(image)).decode('utf-8')

    def predict(self, text_prompt: str) -> tuple[str, Optional[bool], Any]:
        return self.predict_mm(text_prompt, [])

    def _body(self, text_prompt: str, images: list[np.ndarray]) -> dict:
        content = [{'type': 'text', 'text': text_prompt}]
        for image in images:
            content.append({'type': 'image_url',
                            'image_url': {'url': f'data:image/jpeg;base64,{self.encode_image(image)}'}})
        body = {'model': self.model, 'messages': [{'role': 'user', 'content': content}]}
        if self.reasoning:
            # reasoning models take neither temperature nor max_tokens; hidden reasoning counts against the cap
            body['max_completion_tokens'] = max(4 * self.max_tokens, 4096)
            body['reasoning_effort'] = self.reasoning
        else:
            body['max_tokens'] = self.max_tokens
            body['temperature'] = self.temperature
        return body

    def _log_usage(self, row: dict):
        if not self.usage_log:
            return
        try:
            with open(self.usage_log, 'a') as f:
                f.write(json.dumps(row) + '\n')
        except Exception as e:
            print(f'[OpenAICompatWrapper] usage log write failed: {e}')

    @staticmethod
    def _quota_wait_seconds(err: Any) -> int:
        """Seconds to wait on a per-day quota error (429 with 'PerDay'), else 0."""
        s = json.dumps(err) if not isinstance(err, str) else err
        if 'PerDay' not in s:
            return 0
        rd = 0
        m = re.search(r'retryDelay["\']?:\s*["\']?(\d+(?:\.\d+)?)s', s)
        if m:
            rd = int(float(m.group(1)))
        return min(max(rd, 600), 3600) + 60

    def _log_raw(self, row):
        """Append the reply (<= 4000 chars) to AW_LLM_RAW_LOG, else to the usage log renamed to _llm_raw.jsonl."""
        rl = getattr(self, '_raw_log_path', None)
        if rl is None:
            ul = getattr(self, 'usage_log', '') or ''
            rl = os.environ.get('AW_LLM_RAW_LOG') or (ul.replace('_llm_usage.jsonl', '_llm_raw.jsonl') if ul else '')
            self._raw_log_path = rl
        if not rl:
            return
        try:
            with open(rl, 'a') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        except Exception:            # logging must not break a step
            pass

    def predict_mm(self, text_prompt: str, images: list[np.ndarray]) -> tuple[str, Optional[bool], Any]:
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        body = self._body(text_prompt, images)
        m = _GOAL_RE.search(text_prompt)
        goal = m.group(1).strip()[:80] if m else ''
        kind = 'summary' if '(overall) user goal' in text_prompt else 'action'
        t0 = time.time()
        wait = self.RETRY_BASE_SECONDS
        last_err = ''
        attempts = 0
        quota_sleeps = 0
        while attempts < self.max_retry:
            attempts += 1
            try:
                resp = self.session.post(self.base_url, headers=headers, json=body, timeout=self.timeout)
                try:
                    rj = resp.json()
                except ValueError:
                    rj = {'error': {'message': f'non-JSON reply (HTTP {resp.status_code}): {resp.text[:200]}'}}
                # some endpoints wrap error bodies in a list; normalise so the retry / quota path below sees them
                if isinstance(rj, list):
                    rj = rj[0] if rj and isinstance(rj[0], dict) else {'error': {'message': f'list reply (HTTP {resp.status_code}): {str(rj)[:200]}'}}
                if not isinstance(rj, dict):
                    rj = {'error': {'message': f'unexpected reply type {type(rj).__name__} (HTTP {resp.status_code})'}}
                if resp.ok and 'choices' in rj:
                    choice = rj['choices'][0]
                    text = (choice.get('message') or {}).get('content') or ''
                    u = rj.get('usage') or {}
                    ptok = int(u.get('prompt_tokens') or 0)
                    ctok = int(u.get('completion_tokens') or 0)
                    rtok = int(((u.get('completion_tokens_details') or {}).get('reasoning_tokens')) or 0)
                    # some endpoints report hidden reasoning only through total_tokens
                    ttok = int(u.get('total_tokens') or (ptok + ctok))
                    fr = choice.get('finish_reason')
                    self.totals['calls'] += 1
                    self.totals['prompt_tokens'] += ptok
                    self.totals['completion_tokens'] += ctok
                    self._log_usage({'ts': time.time(), 'kind': kind, 'goal': goal, 'model': self.model,
                                     'prompt_tokens': ptok, 'completion_tokens': ctok, 'reasoning_tokens': rtok,
                                     'total_tokens': ttok,
                                     'latency': round(time.time() - t0, 3), 'attempts': attempts,
                                     'finish_reason': fr, 'status': 'ok', 'n_images': len(images)})
                    if fr not in (None, 'stop'):
                        print(f'[OpenAICompatWrapper] finish_reason={fr} ({len(text)} chars)', flush=True)
                    if not text:
                        # an empty reply (e.g. reasoning budget exhausted) is retried
                        last_err = f'empty content (finish_reason={fr})'
                        print(f'[OpenAICompatWrapper] {last_err}; retry in {wait}s', flush=True)
                        time.sleep(wait); wait *= 2
                        continue
                    self._log_raw({'ts': time.time(), 'kind': kind, 'goal': goal, 'finish_reason': fr,
                                   'completion_tokens': ctok, 'reasoning_tokens': rtok, 'text': text[:4000]})
                    # raw response without the request images: it is pickled into the checkpoint
                    return text, None, {'id': rj.get('id'), 'model': rj.get('model'), 'usage': u, 'finish_reason': fr}
                err = rj.get('error', rj)
                last_err = f'HTTP {resp.status_code}: {json.dumps(err)[:300]}'
                print(f'[OpenAICompatWrapper] {last_err}', flush=True)
                if resp.status_code == 429:
                    qw = self._quota_wait_seconds(err)
                    if qw and quota_sleeps < 4:
                        quota_sleeps += 1
                        attempts -= 1        # a daily-quota wait is not a failed attempt
                        print(f'[OpenAICompatWrapper] DAILY QUOTA: sleeping {qw}s', flush=True)
                        time.sleep(qw)
                        continue
                elif resp.status_code == 400 and 'maximum context length' in str(err) and 'max_tokens' in body:
                    # prompt nearly fills the context window (long UI-element list): shrink the completion cap to fit
                    mm = re.search(r'maximum context length is (\d+) tokens and your request has (\d+) input tokens', str(err))
                    fit = (int(mm.group(1)) - int(mm.group(2)) - 8) if mm else 0
                    if fit >= 128 and body['max_tokens'] > fit:
                        body['max_tokens'] = fit
                        attempts -= 1
                        print(f'[OpenAICompatWrapper] context-fit: max_tokens -> {fit}', flush=True)
                        continue
                    break
                elif 400 <= resp.status_code < 500:
                    break                  # invalid request / auth: retrying cannot help
                time.sleep(wait); wait *= 2
            except (requests.Timeout, requests.ConnectionError) as e:
                last_err = f'{type(e).__name__}: {str(e)[:200]}'
                print(f'[OpenAICompatWrapper] {last_err}; retry in {wait}s', flush=True)
                time.sleep(wait); wait *= 2
            except Exception as e:
                last_err = f'{type(e).__name__}: {str(e)[:200]}'
                print(f'[OpenAICompatWrapper] {last_err}; retry in {wait}s', flush=True)
                time.sleep(wait); wait *= 2
        self.totals['errors'] += 1
        self._log_usage({'ts': time.time(), 'kind': kind, 'goal': goal, 'model': self.model,
                         'prompt_tokens': 0, 'completion_tokens': 0, 'reasoning_tokens': 0, 'total_tokens': 0,
                         'latency': round(time.time() - t0, 3), 'attempts': attempts,
                         'finish_reason': None, 'status': 'error', 'error': last_err, 'n_images': len(images)})
        return ERROR_CALLING_LLM, None, None
