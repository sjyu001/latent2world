"""Online agent of the latent world-action model: M3A with gated candidate rescoring (paper Sec. B.2.3, Algorithm 2).

Replaces only M3A's action-selection LLM call: propose K candidates (Prompt E.2) -> parse -> confidence
gate -> gate open: one judge call picks the index (Prompt E.4); closed: the agent's top candidate -> execute.
Env: JUDGE_URL (http://127.0.0.1:9900/score), JUDGE_TIMEOUT (900 s), CAND_K (3), GATE_CONF (0.95).
"""
import base64
import io
import json
import os
import re
from typing import NamedTuple

import numpy as np
import requests
from PIL import Image

from android_world.agents import m3a
from latent2world.gate import gate_open

JUDGE_URL = os.environ.get("JUDGE_URL", "http://127.0.0.1:9900/score")
JUDGE_TIMEOUT = float(os.environ.get("JUDGE_TIMEOUT", "900"))
K = int(os.environ.get("CAND_K", "3"))
GATE_CONF = float(os.environ.get("GATE_CONF", "0.95"))
MAX_CAND_CHARS = 120        # as in judge training


def candidate_suffix(k: int = K) -> str:
    """Online candidate suffix (paper Prompt E.2); only the number in the first sentence follows K."""
    return (
        "\n\nIMPORTANT — output format for THIS step:\n"
        f"Propose {k} DISTINCT candidate actions to try next (each a possible single next action for the"
        " CURRENT step, not a sequence), each exactly as:\n"
        "CANDIDATE 0\nReason: <one line>\nAction: {json}\nConfidence: <0.1-1.0>\n"
        "CANDIDATE 1\nReason: <one line>\nAction: {json}\nConfidence: <0.1-1.0>\n"
        "CANDIDATE 2\nReason: <one line>\nAction: {json}\nConfidence: <0.1-1.0>\n"
        "Order them best-first. Confidence = how likely that action is the correct next one"
        " (0.8-0.9 strong evidence, 0.6-0.7 some ambiguity, 0.1-0.3 unlikely)."
        " Use the same JSON action schema as instructed above."
    )


_BLOCK = re.compile(
    r"CANDIDATE\s*\d+\s*Reason:\s*(?P<reason>.*?)\s*Action:\s*(?P<action>\{.*?\})"
    r"(?:\s*Confidence:\s*(?P<conf>[0-9.]+))?",
    re.S | re.I,
)
_UIEL = re.compile(r'UI element (\d+): \{(?P<body>.*?)\}\s*$', re.M)


class Candidate(NamedTuple):
    reason: str
    action: dict          # M3A JSON action
    confidence: float     # self-reported; 0.5 when missing


def parse_candidates(reply: str) -> list:
    """Agent reply -> [Candidate], best first; invalid-JSON blocks are skipped, missing confidence = 0.5."""
    cands = []
    for m in _BLOCK.finditer(reply):
        try:
            act = json.loads(m.group("action"))
        except Exception:
            continue
        try:
            conf = float(m.group("conf")) if m.group("conf") else 0.5
        except Exception:
            conf = 0.5
        cands.append(Candidate(m.group("reason").strip(), act, conf))
    return cands


def _field(body: str, key: str):
    m = re.search(rf'"{key}":\s*"(.*?)"', body)
    return m.group(1) if m else None


def valid_indices(prompt: str) -> set:
    """UI element indices listed in the M3A action prompt."""
    return {int(m.group(1)) for m in _UIEL.finditer(prompt)}


def ui_labels(prompt: str) -> dict:
    """index -> label, from the UI element list of the M3A action prompt."""
    out = {}
    for m in _UIEL.finditer(prompt):
        b = m.group("body")
        lab = _field(b, "text") or _field(b, "content_description") or _field(b, "hint_text")
        if lab:
            out[int(m.group(1))] = lab.strip()
    return out


def scalar(v):
    """First number of a possibly list-valued index or coordinate (malformed replies), else None."""
    while isinstance(v, (list, tuple)) and v:
        v = v[0]
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def render_action(action: dict, labels: dict) -> str:
    """M3A JSON action -> step instruction ('Click "Start"'), the candidate text form the judge was trained on."""
    at = action.get("action_type", "")
    idx = scalar(action.get("index"))
    lab = labels.get(idx) if idx is not None else None
    tgt = f'"{lab}"' if lab else (f"element {idx}" if idx is not None else "")
    if at == "click":
        return f"Click {tgt}".strip()
    if at == "long_press":
        return f"Long press {tgt}".strip()
    if at == "input_text":
        return f'Type "{action.get("text","")}" into {tgt}'.strip()
    if at == "scroll":
        return f"Scroll {action.get('direction','down')}"
    if at == "open_app":
        return f"Open {action.get('app_name','the app')}"
    if at == "navigate_back":
        return "Press the back button"
    if at == "navigate_home":
        return "Press the home button"
    if at == "wait":
        return "Wait for the screen to load"
    if at == "answer":
        return f'Answer "{action.get("text","")}"'
    if at == "status":
        return f"Mark the task as {action.get('goal_status','complete')}"
    return at or "unknown action"


def _to_b64(image) -> str:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    buf = io.BytesIO(); image.convert("RGB").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class M3ALatentWAM(m3a.M3A):
    """M3A + candidate suffix + confidence gate + latent world-action judge."""

    def __init__(self, env, llm, judge_url: str = JUDGE_URL, k: int = K,
                 threshold: float = GATE_CONF, **kwargs):
        super().__init__(env, llm, **kwargs)
        self.judge_url = judge_url
        self.k = k
        self.threshold = threshold
        self._suffix = candidate_suffix(k)
        self._goal = ""
        self._action_done = False
        # M3A calls the LLM twice per step (action, then summary); only the first call is replaced.
        self._raw_predict = llm.predict_mm
        llm.predict_mm = self._predict_mm
        self.stats = {"steps": 0, "gate_open": 0, "override": 0, "idx_guard": 0}

    def step(self, goal: str):
        self._goal = goal
        self._action_done = False
        return super().step(goal)

    def propose(self, prompt: str, images: list):
        """M3A action prompt + candidate suffix -> the agent's reply (Prompt E.2)."""
        return self._raw_predict(prompt + self._suffix, images)

    def gate(self, cands: list):
        """Confidence gate (Sec. B.2.3, Algorithm 2) -> (open, reason)."""
        return gate_open([c.action for c in cands], [c.confidence for c in cands],
                         k=self.k, threshold=self.threshold)

    def own_history(self) -> list:
        """The agent's own action history: M3A summaries of the executed steps."""
        return [h.get("summary", "") for h in self.history if h.get("summary")]

    def candidate_text(self, action: dict, labels: dict, screenshot) -> str:
        """Text of one candidate as shown to the judge."""
        return render_action(action, labels)

    def ask_judge(self, prompt: str, screenshot, cands: list) -> int:
        """One judge call (Algorithm 2, Prompt E.4) -> index of the candidate to execute; 0 on any failure."""
        try:
            labels = ui_labels(prompt)
            texts = [self.candidate_text(c.action, labels, screenshot)[:MAX_CAND_CHARS] for c in cands]
            reply = requests.post(self.judge_url, timeout=JUDGE_TIMEOUT, json={
                "image_b64": _to_b64(screenshot), "goal": self._goal, "candidates": texts,
                "history": self.own_history()}).json()
            return max(0, min(int(reply["index"]), len(cands) - 1))
        except Exception as e:
            print(f"[latent-wam] judge error {e}; taking #0")
            return 0

    def guard_index(self, prompt: str, cands: list, pick: int) -> Candidate:
        """Replace a pick whose element index is not on this screen by the first candidate with a valid one."""
        valid = valid_indices(prompt)

        def idx_ok(a):
            i = a.get("index")
            return i is None or (isinstance(i, int) and i in valid)

        chosen = cands[pick]
        if idx_ok(chosen.action):
            return chosen
        self.stats["idx_guard"] += 1
        for c in cands:
            if idx_ok(c.action):
                print(f"[latent-wam] IDX-GUARD: invalid index {chosen.action.get('index')} -> {c.action}")
                return c
        print("[latent-wam] IDX-GUARD: no valid fix, passing through")
        return chosen

    def _predict_mm(self, prompt, images):
        if self._action_done:                       # summary call: untouched
            return self._raw_predict(prompt, images)
        self._action_done = True
        self.stats["steps"] += 1

        reply, is_safe, raw = self.propose(prompt, images)
        if not raw:                                 # the LLM call itself failed
            return reply, is_safe, raw

        cands = parse_candidates(reply)
        if len(cands) < 2:                          # M3A parses the reply itself
            return reply, is_safe, raw

        is_open, why = self.gate(cands)
        pick = 0
        if is_open:
            self.stats["gate_open"] += 1
            pick = self.ask_judge(prompt, images[0], cands)
            if pick != 0:
                self.stats["override"] += 1
            print(f"[latent-wam] GATE OPEN ({why}) -> picked #{pick}")
        else:
            print(f"[latent-wam] gate closed ({why}) -> agent's own #0")

        chosen = self.guard_index(prompt, cands, pick)
        return f"Reason: {chosen.reason}\nAction: {json.dumps(chosen.action)}", is_safe, raw
