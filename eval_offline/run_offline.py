# -*- coding: utf-8 -*-
"""Offline evaluation on AndroidControl, AITZ and GUI-Odyssey (paper Sec. 4.1, Algorithm 2, Tables 1 and 3).

Every step: propose (Agent.propose) -> gate (latent2world.gate.gate_open) -> judge (judge_pick) -> act (walk).

  python eval_offline/run_offline.py --eval data/episodes/androidcontrol_test.jsonl \
      --elements data/episodes/elements.json --selector latent --out runs/ac_latent
"""
import argparse
import base64
import contextlib
import io
import json
import os
import re
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent2world.action_schema import SYSTEM, parse_call, render, step_ok  # noqa: E402
from latent2world.gate import gate_open  # noqa: E402

# ---- 1. propose: the frozen agent returns K candidates with confidences (paper Prompt E.2)

_NWORD = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def candidate_prompt(k=3):
    """Candidate prompt (paper Prompt E.2): `k` candidates, most likely first, each with a confidence."""
    word = _NWORD.get(k, k)
    return (
        f'Now propose exactly {k} DISTINCT candidate actions for the NEXT step - {word} alternatives for this '
        'single step, NOT a sequence - ordered most-likely first. Do NOT output a <tool_call>. Instead output '
        f'ONLY one JSON object of exactly this form (all {word} keys required):\n'
        + '{' + ', '.join('"1": {"Confidence": <number in [0.1, 1.0]>, "Action": {"action": "...", ...}}' if i == 1
                          else f'"{i}": {{"Confidence": ..., "Action": {{...}}}}' for i in range(1, k + 1)) + '}\n'
        'Each "Action" object uses the mobile_use argument schema above (action, coordinate, coordinate2, '
        'text, button, status, time).\n'
        'Confidence semantics: 1.0 = certain; 0.8-0.9 high confidence with strong evidence; 0.6-0.7 moderate '
        'with some ambiguity; 0.4-0.5 low due to significant uncertainty; 0.1-0.3 very low. If you feel there '
        'are no other reasonable candidates for this step, set the confidence of the remaining candidates to 0.1.\n'
        'Begin your reply with "{".')


def parse_candidates(text, sx, sy, k=3):
    """Agent reply -> [(confidence, action)], at most `k`; (sx, sy) scale coordinates to screen pixels."""
    keys = tuple(str(i) for i in range(1, k + 1))
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return []
    try:
        d = json.loads(text[i:j + 1])
    except Exception:
        # Some replies stop one to three closing braces short with all candidates present: re-parse with
        # the missing braces appended.
        body = text[i:j + 1]
        miss = body.count("{") - body.count("}")
        try:
            d = json.loads(body + "}" * miss) if 0 < miss <= 3 else None
        except Exception:
            d = None
        if d is None:
            return []
    if not any(key in d for key in keys) and isinstance(d.get("arguments"), dict):
        act = parse_call('<tool_call>' + json.dumps({"name": "mobile_use", "arguments": d["arguments"]}) +
                         '</tool_call>', sx, sy)     # the model fell back to a plain tool call
        return [(0.5, act)] if act else []
    out = []
    for key in keys:
        v = d.get(key)
        if not isinstance(v, dict):
            continue
        act_args = v.get("Action") if isinstance(v.get("Action"), dict) else v.get("action")
        if not isinstance(act_args, dict):
            continue
        act = parse_call('<tool_call>' + json.dumps({"name": "mobile_use", "arguments": act_args}) +
                         '</tool_call>', sx, sy)
        if not act:
            continue
        try:
            conf = float(v.get("Confidence", v.get("confidence", 0.5)))
        except (TypeError, ValueError):
            conf = 0.5
        out.append((min(max(conf, 0.0), 1.0), act))
    return out[:k]


def smart_resize(h, w, factor=28, min_pixels=56 * 56, max_pixels=200704):
    """(h, w) of the image a Qwen2.5-VL-family model actually sees."""
    import math
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        hb, wb = math.floor(h / beta / factor) * factor, math.floor(w / beta / factor) * factor
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


class Agent:
    """The frozen base GUI agent: in-process Qwen3-VL-8B, or an OpenAI-compatible endpoint (--proposer-url).
    `coord`, the space it answers in: norm1000 (0-1000 grid) | resized (smart-resized input pixels) | pixel."""

    def __init__(self, args, tok, judge=None):
        self.k, self.prompt = args.num_candidates, candidate_prompt(args.num_candidates)
        self.coord, self.tok = args.proposer_coord, tok
        self.url, self.name, self.reasoning = args.proposer_url, args.proposer_name, args.proposer_reasoning
        self.adapter_off = contextlib.nullcontext
        if self.url:
            import requests
            self.session = requests.Session()
            if args.proposer_key_env:
                key = os.environ.get(args.proposer_key_env, "")
                assert key, f"--proposer-key-env {args.proposer_key_env} is set but that env var is empty"
                self.session.headers["Authorization"] = f"Bearer {key}"
        elif judge is not None and args.base_model == args.judge_model:
            # same backbone as the judge: generate with its weights, LoRA adapter switched off
            self.proc, self.llm = judge.model.processor, judge.model.backbone
            self.adapter_off = getattr(self.llm, "disable_adapter", contextlib.nullcontext)
        else:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            from latent2world.model import MAX_PIXELS
            self.proc = AutoProcessor.from_pretrained(args.base_model, max_pixels=MAX_PIXELS)
            self.llm = Qwen3VLForConditionalGeneration.from_pretrained(
                args.base_model, torch_dtype=torch.bfloat16, device_map="cuda").eval()

    def scale(self, row):
        """(sx, sy): agent output coordinates -> screen pixels."""
        if self.coord == "resized":
            hb, wb = smart_resize(row["h"], row["w"])
            return row["w"] / wb, row["h"] / hb
        if self.coord == "pixel":
            return 1.0, 1.0
        return row["w"] / 1000.0, row["h"] / 1000.0

    def system_prompt(self, row):
        w, h = row["w"], row["h"]
        if self.coord == "resized":
            h, w = smart_resize(row["h"], row["w"])       # declare the resolution the model actually sees
        return SYSTEM.replace("{W}x{H}", f"{w}x{h}")

    def history_for_agent(self, hist, row):
        """History with rendered points moved into the agent's coordinate space."""
        if self.coord != "resized":
            return list(hist)
        sx, sy = self.scale(row)
        return [re.sub(r"at point \((-?\d+), (-?\d+)\)",
                       lambda m: f"at point ({int(int(m.group(1)) / sx)}, {int(int(m.group(2)) / sy)})", t)
                for t in hist]

    def generate(self, row, image, user_text, max_new_tokens):
        """One greedy completion for (system prompt, screenshot, user text)."""
        if self.url:
            return self.generate_http(self.system_prompt(row), image, user_text, max_new_tokens)
        import torch
        msgs = [{"role": "system", "content": [{"type": "text", "text": self.system_prompt(row)}]},
                {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": user_text}]}]
        inp = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                            return_dict=True, return_tensors="pt").to("cuda")
        n_in = int(inp["input_ids"].shape[1])
        self.tok["in"] += n_in
        with torch.no_grad(), self.adapter_off():
            g = self.llm.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        self.tok["out"] += int(g.shape[1]) - n_in
        return self.proc.batch_decode(g[:, n_in:], skip_special_tokens=True)[0]

    def generate_http(self, system, image, user_text, max_new_tokens):
        """The same completion through POST <url>/chat/completions; "" after six failed tries."""
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        data = base64.b64encode(buf.getvalue()).decode()
        body = {"model": self.name, "n": 1,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": [
                                 {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}},
                                 {"type": "text", "text": user_text}]}]}
        if self.reasoning:
            # reasoning models reject temperature; the cap must cover hidden reasoning + answer
            body["max_completion_tokens"] = max(max_new_tokens * 4, 4096)
            body["reasoning_effort"] = self.reasoning
        else:
            body["temperature"] = 0.0
            body["max_tokens"] = max_new_tokens
        for attempt in range(6):
            try:
                resp = self.session.post(self.url.rstrip("/") + "/chat/completions", json=body, timeout=600).json()
                if "error" in resp:
                    raise RuntimeError(str(resp["error"])[:120])
                usage = resp.get("usage", {})
                self.tok["in"] += int(usage.get("prompt_tokens", 0))
                self.tok["out"] += int(usage.get("completion_tokens", 0))
                return resp["choices"][0]["message"]["content"] or ""
            except Exception as ex:
                print(f"  [agent http fail {attempt}] {type(ex).__name__}: {str(ex)[:120]}", flush=True)
                time.sleep(min(5 * 2 ** attempt, 60))
        print("  [agent gave up] the step has no candidates", flush=True)
        return ""

    def propose(self, row, image, hist):
        """A_t = pi(s_t, g, H_t): [(confidence, action)], most likely first."""
        hist = self.history_for_agent(hist, row)
        user = (f'The user query: {row["goal"]}\n' +
                (("Previous actions:\n" + "\n".join(f"Step {j+1}: {t}" for j, t in enumerate(hist[-8:])))
                 if hist else "(You have done nothing yet.)"))
        sx, sy = self.scale(row)
        max_new = 384 if self.k <= 3 else 128 * self.k + 64
        cands = parse_candidates(self.generate(row, image, user + "\n" + self.prompt, max_new), sx, sy, self.k)
        if not cands:
            # format fallback: the agent's plain greedy tool call becomes the only candidate
            act = parse_call(self.generate(row, image, user, 128), sx, sy)
            cands = [(0.5, act)] if act else []
        return cands


# ---- 3. judge: the latent world-action model rescores the candidates (paper Sec. 3.1, Eq. 2)

def judge_pick(judge, image, goal, cand_texts, hist):
    """One forward pass over [screenshot, K blank placeholders, scoring prompt (Prompt E.4)]; argmax of the
    index-token logits (Eq. 2). Returns (candidate index, prompt tokens). Candidates are not truncated."""
    import torch
    inputs = judge.model.prepare(image, goal, cand_texts, hist)
    with torch.no_grad():
        _, scores = judge.model(inputs, len(cand_texts), return_hidden=False)
    return int(scores.argmax()), int(inputs["input_ids"].shape[1])


# ---- steps 1-4 over the episode set

def load_episodes(path, limit=0):
    """[(episode_id, [rows ordered by step])], sorted by episode id."""
    eps = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        eps[r["episode_id"]].append(r)
    ids = sorted(eps)
    return [(e, sorted(eps[e], key=lambda r: r["order"])) for e in (ids[:limit] if limit else ids)]


def walk(args, episodes, elements, agent, judge, tok):
    """Walk every episode step by step; the agent's own chosen actions form its history. Returns the records."""
    from PIL import Image
    records = []
    with open(f"{args.out}.jsonl", "w") as w:
        for _, steps in episodes:
            hist = []
            for row in steps:
                t0, tok0 = time.time(), dict(tok)
                image = Image.open(row["image"]).convert("RGB")
                els = elements.get(f'{row["episode_id"]}_{row["step"]}', [])

                # 1. the frozen agent proposes K candidates with confidences
                cands = agent.propose(row, image, hist)
                pool, confs = [a for _, a in cands], [c for c, _ in cands]

                # 2. confidence gate
                is_open, reason = gate_open(pool, confs, args.num_candidates, args.conf_hi)

                # 3. gate open: the judge picks; otherwise the agent's top candidate is kept
                pick, t_pick = (0 if pool else None), 0.0
                if judge is not None and is_open and len(pool) >= 2:
                    t = time.time()
                    pick, n_tok = judge_pick(judge, image, row["goal"], [render(a, els) for a in pool], hist)
                    tok["in"] += n_tok
                    tok["pick_in"] += n_tok
                    t_pick = round(time.time() - t, 3)
                chosen = pool[pick] if pool else None          # None: the agent produced no parsable action

                # 4. the chosen action is scored and joins this run's own history
                hist.append(render(chosen, els) if chosen else "(no action)")
                gt, c = row.get("gt") or {}, chosen or {}
                # `sel` = step success; t_wm, tok_wm, n_wm_calls, pick_raw only keep the record schema stable
                rec = dict(
                    episode_id=row["episode_id"], step=row["step"], order=row["order"],
                    subsplit=row.get("subsplit", "-"), sel=int(bool(step_ok(chosen, row))),
                    pred_type=c.get("action_type"), gt_type=gt.get("action_type"),
                    pred_xy=[c.get("x"), c.get("y")], gt_xy=[gt.get("x"), gt.get("y")],
                    pred_text=(c.get("text") or c.get("app_name")), gt_text=(gt.get("text") or gt.get("app_name")),
                    scr=[row.get("w"), row.get("h")], gate=int(bool(is_open)), gwhy=reason, confs=confs,
                    t_wm=0.0, t_pick=t_pick, t_step=round(time.time() - t0, 3),
                    tok_in=tok["in"] - tok0["in"], tok_out=tok["out"] - tok0["out"], tok_wm=0,
                    tok_pick=tok["pick_in"] - tok0["pick_in"], n_wm_calls=0, pick=pick, pick_raw=pick, cands=pool)
                records.append(rec)
                w.write(json.dumps(rec) + "\n")
                w.flush()
                if len(records) % 50 == 0:
                    print(f"  {len(records)} steps", flush=True)
    return records


def summarize(records):
    """Step-level Type / Grounding / SR (paper App. B.4), episode success, gate-open share, cost per step."""
    n = len(records)
    typed = [x for x in records if x["gt_type"] is not None]
    clicks = [x for x in typed if x["gt_type"] in ("click", "long_press") and x["gt_xy"][0] is not None]

    def grounded(x):        # type correct and the point within 14% of the screen width of the annotated point
        if x["pred_type"] != x["gt_type"] or x["pred_xy"][0] is None or not x["scr"][0]:
            return False
        d = ((x["pred_xy"][0] - x["gt_xy"][0]) ** 2 + (x["pred_xy"][1] - x["gt_xy"][1]) ** 2) ** 0.5
        return d <= 0.14 * x["scr"][0]

    episodes = defaultdict(list)
    for x in records:
        episodes[x["episode_id"]].append(x["sel"])
    return dict(
        steps=n,
        type=100 * sum(x["pred_type"] == x["gt_type"] for x in typed) / max(len(typed), 1),
        grounding=100 * sum(grounded(x) for x in clicks) / max(len(clicks), 1),
        step_sr=100 * sum(x["sel"] for x in records) / max(n, 1),
        episode_sr=100 * sum(all(v) for v in episodes.values()) / max(len(episodes), 1),
        gate_open=100 * sum(x["gate"] for x in records) / max(n, 1),
        tokens_per_step=sum((x["tok_in"] or 0) + (x["tok_out"] or 0) for x in records) / max(n, 1),
        seconds_per_step=sum(x["t_step"] or 0 for x in records) / max(n, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, help="episode set (jsonl) from prepare_episodes.py")
    ap.add_argument("--elements", default=None,
                    help="UI-element file from prepare_episodes.py; clicks are then rendered as element labels")
    ap.add_argument("--selector", required=True, choices=["base", "latent"],
                    help="base: the agent's top candidate; latent: gate + latent world-action judge")
    ap.add_argument("--out", required=True, help="output prefix: <out>.jsonl (records), <out>_summary.json")
    ap.add_argument("--num-candidates", type=int, default=3, help="K, the number of candidates the agent proposes")
    ap.add_argument("--conf-hi", type=float, default=1.0,
                    help="confidence threshold of the gate (paper: 1.0 offline, 0.95 online)")
    ap.add_argument("--limit-eps", type=int, default=0, help="walk only the first N episodes (sorted by id)")
    ap.add_argument("--adapter", default="checkpoints/latent2world", help="LoRA adapter directory of the judge")
    ap.add_argument("--judge-model", default="Qwen/Qwen3-VL-8B-Instruct", help="base model of the judge")
    ap.add_argument("--base-model", default="Qwen/Qwen3-VL-8B-Instruct", help="in-process agent (Qwen3-VL)")
    ap.add_argument("--proposer-url", default="", help="OpenAI-compatible endpoint serving the agent instead "
                                                       "(e.g. http://127.0.0.1:8300/v1 of a vLLM server)")
    ap.add_argument("--proposer-name", default="agent", help="model name at --proposer-url")
    ap.add_argument("--proposer-key-env", default="",
                    help="NAME of the environment variable holding the API key (never the key itself)")
    ap.add_argument("--proposer-coord", choices=["norm1000", "resized", "pixel"], default="norm1000",
                    help="coordinate space the agent answers in (see Agent)")
    ap.add_argument("--proposer-reasoning", default="", choices=["", "minimal", "low", "medium", "high"],
                    help="reasoning effort, for a reasoning API model")
    args = ap.parse_args()

    episodes = load_episodes(args.eval, args.limit_eps)
    # without the file every click would silently be rendered as raw coordinates
    assert not args.elements or os.path.exists(args.elements), f"--elements {args.elements} does not exist"
    elements = json.load(open(args.elements)) if args.elements else {}
    print(f"{len(episodes)} episodes | selector {args.selector} | elements for {len(elements)} screens", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    tok = {"in": 0, "out": 0, "pick_in": 0}     # running token counts: all inputs, all outputs, judge prompts
    judge = None
    if args.selector == "latent":
        from latent2world.model import Judge
        judge = Judge(adapter=args.adapter, base=args.judge_model, max_candidates=args.num_candidates)
    agent = Agent(args, tok, judge)
    summary = summarize(walk(args, episodes, elements, agent, judge, tok))
    json.dump(summary, open(f"{args.out}_summary.json", "w"), indent=1)
    print(" | ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in summary.items())
          + f" -> {args.out}.jsonl", flush=True)


if __name__ == "__main__":
    main()
