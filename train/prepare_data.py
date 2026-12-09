"""Training data, three steps:

  python train/prepare_data.py episodes --bench aitz --data-dir data/AITZ/android_in_the_zoo
  python train/prepare_data.py candidates --episodes data/train/aitz_train.jsonl --out-prefix data/train/aitz_gt_cands
  python train/prepare_data.py latents --data "data/train/*_train.jsonl" --out data/train/latents.pt
"""
import argparse
import glob
import inspect
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NO_MATCH = 4         # `response` of pool rows in which no candidate matches the ground truth
MAX_PIXELS = 200704  # image budget of the base agent's processor


# ---------------------------------------------------------------------------------------- AndroidControl
def androidcontrol_episodes(data_dir, splits, n_eps):
    train_ids = set(json.load(open(splits))["train"])
    by_ep = defaultdict(list)
    for line in open(os.path.join(data_dir, "steps.jsonl")):
        s = json.loads(line)
        if s["episode_id"] in train_ids:
            by_ep[s["episode_id"]].append(s)
    good = []
    for ep, ss in by_ep.items():
        ss = sorted(ss, key=lambda x: x.get("step", x.get("step_id", 0)))
        if not (3 <= len(ss) <= 15):
            continue
        if any(not os.path.exists(os.path.join(data_dir, x["current_frame"])) for x in ss):
            continue
        try:
            actions = [json.loads(x["action"]) if isinstance(x.get("action"), str) else x.get("action", {})
                       for x in ss]
        except Exception:
            continue
        good.append((ep, ss, actions))
    random.seed(7)
    random.shuffle(good)
    rows = []
    for ep, ss, actions in good[:n_eps]:
        for i, (x, a) in enumerate(zip(ss, actions)):
            rows.append(dict(
                episode_id=ep, step=x.get("step", x.get("step_id")), order=i, n_steps=len(ss), subsplit="train",
                image=os.path.join(data_dir, x["current_frame"]), goal=x.get("goal", ""),
                gt=a, w=x.get("width", 1080), h=x.get("height", 2400), bbox=None))
    return rows


def dump_forests(tfrecords, episode_ids, a11y_dir):
    """Dump the accessibility forest of every step of the selected episodes as <episode>_<step+1>.pb."""
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    os.makedirs(a11y_dir, exist_ok=True)
    want, n = set(episode_ids), 0
    for fp in sorted(glob.glob(tfrecords)):
        for raw in tf.data.TFRecordDataset(fp, compression_type="GZIP"):
            ex = tf.train.Example()
            ex.ParseFromString(raw.numpy())
            f = ex.features.feature
            ep = int(f["episode_id"].int64_list.value[0])
            if ep not in want:
                continue
            trees = f["accessibility_trees"].bytes_list.value
            for i, t in enumerate(trees[:-1]):            # the last tree is the final screen, not a step
                with open(os.path.join(a11y_dir, f"{ep}_{i + 1}.pb"), "wb") as w:
                    w.write(t)
            n += 1
            if n == len(want):
                print(f"forests dumped for {n} episodes", flush=True)
                return
    print(f"forests dumped for {n} of {len(want)} episodes", flush=True)


def androidcontrol_elements(rows, a11y_dir):
    """-> {"<episode>_<step>": [[left, top, right, bottom, label, clickable], ...]}"""
    from android_env.proto.a11y import android_accessibility_forest_pb2 as fpb
    elements, missing = {}, 0
    for r in rows:
        p = os.path.join(a11y_dir, f'{r["episode_id"]}_{r["step"] + 1}.pb')
        if not os.path.exists(p):
            missing += 1
            continue
        forest = fpb.AndroidAccessibilityForest()
        forest.ParseFromString(open(p, "rb").read())
        els = []
        for wnd in forest.windows:
            for n in wnd.tree.nodes:
                b = n.bounds_in_screen
                if b.right <= b.left or b.bottom <= b.top:
                    continue
                lab = (n.text or n.content_description or n.hint_text or "").strip()
                if not lab and not n.is_clickable:
                    continue
                els.append([b.left, b.top, b.right, b.bottom, lab[:60], bool(n.is_clickable)])
        elements[f'{r["episode_id"]}_{r["step"]}'] = els
    print(f"elements: {len(elements)} screens, {missing} without a dumped forest", flush=True)
    return elements


# ---------------------------------------------------------------------------------------- AITZ
def aitz_episodes(data_dir, per_domain):
    from PIL import Image
    from latent2world.action_schema import swipe_dir
    random.seed(11)
    rows = []
    for dom in ("general", "install", "google_apps", "web_shopping"):
        files = sorted(glob.glob(os.path.join(data_dir, "train", dom, "*", "*.json")))
        random.shuffle(files)
        kept = 0
        for f in files:
            if kept >= per_domain:
                break
            steps = sorted(json.load(open(f)), key=lambda s: s["step_id"])
            if not (3 <= len(steps) <= 12):
                continue
            imgs = [os.path.join(data_dir, "train", s["image_path"]) for s in steps]
            if any(not os.path.exists(p) for p in imgs):
                continue
            recs, ok = [], True
            for i, (s, ip) in enumerate(zip(steps, imgs)):
                w, h = Image.open(ip).size
                t = s["result_action_type"]
                if t == 4:                                    # dual point: tap or swipe
                    ty, tx = json.loads(s["result_touch_yx"])
                    ly, lx = json.loads(s["result_lift_yx"])
                    if abs(ty - ly) < 0.04 and abs(tx - lx) < 0.04:
                        gt = {"action_type": "click", "x": tx * w, "y": ty * h}
                    else:
                        gt = {"action_type": "scroll", "direction": swipe_dir((ly - ty) * h, (lx - tx) * w)}
                else:
                    gt = {3: {"action_type": "input_text", "text": s.get("result_action_text", "")},
                          5: {"action_type": "navigate_back"}, 6: {"action_type": "navigate_home"},
                          7: {"action_type": "press_enter"}, 10: {"action_type": "terminate"}}.get(t)
                if gt is None:
                    ok = False
                    break
                recs.append(dict(episode_id=f'{dom}-{s["episode_id"]}', step=s["step_id"], order=i,
                                 n_steps=len(steps), subsplit=dom, image=ip,
                                 goal=s.get("instruction", ""), gt=gt, w=w, h=h, bbox=None))
            if ok:
                rows += recs
                kept += 1
    return rows


# ---------------------------------------------------------------------------------------- subcommands
def episodes(args):
    """Episode sets: 800 AndroidControl and 400 AITZ episodes from the official train splits.

    Output <bench>_train.jsonl, one step per line: {episode_id, step, order, n_steps, subsplit, image, goal,
    gt, w, h, bbox: null}; with --a11y-dir also <bench>_train_elements.json (element labels for clicks)."""
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"{args.bench}_train.jsonl")
    if args.bench == "androidcontrol":
        if not args.splits:
            sys.exit("--splits is required for androidcontrol")
        rows = androidcontrol_episodes(args.data_dir, args.splits, args.n_eps or 800)
        if args.tfrecords:
            if not args.a11y_dir:
                sys.exit("--tfrecords needs --a11y-dir")
            dump_forests(args.tfrecords, {r["episode_id"] for r in rows}, args.a11y_dir)
        if args.a11y_dir:
            with open(out.replace(".jsonl", "_elements.json"), "w") as w:
                json.dump(androidcontrol_elements(rows, args.a11y_dir), w)
    else:
        rows = aitz_episodes(args.data_dir, args.n_eps or 100)
    with open(out, "w") as w:
        for r in rows:
            w.write(json.dumps(r) + "\n")
    print(f"[{args.bench} train] episodes {len({r['episode_id'] for r in rows})} | steps {len(rows)} -> {out}")


def candidates(args):
    """Candidate pools: the frozen base agent proposes K = 3 actions per step (paper B.2.2).

    The ground truth is never inserted; `response` is the index of the first candidate that matches it, or 4.
    --history gt / self: the agent sees the ground-truth actions / its own top-ranked actions as history.
    Self-history pools need "_sh" in their file name. Output <out-prefix>_s<shard>.jsonl, one step per line:
    {episode_id, step, subsplit, image, goal, w, h, gt, cand_texts, cands, confs, response, hist}."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from eval_offline.run_offline import candidate_prompt, parse_candidates
    from latent2world.action_schema import SYSTEM, parse_call, render, step_ok

    eps = defaultdict(list)
    for line in open(args.episodes):
        r = json.loads(line)
        eps[r["episode_id"]].append(r)
    for e in eps:
        eps[e].sort(key=lambda r: r["order"])
    ep_ids = sorted(eps, key=str)[args.shard_id::args.num_shards]
    print(f"shard {args.shard_id}/{args.num_shards}: {len(ep_ids)} episodes", flush=True)
    elements = json.load(open(args.elements)) if args.elements else {}

    print("loading base model ...", flush=True)
    proc = AutoProcessor.from_pretrained(args.model, max_pixels=MAX_PIXELS)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    cand_prompt = candidate_prompt(3)

    @torch.no_grad()
    def propose(r, hist):
        """One greedy generation -> up to 3 (confidence, action); plain tool call if the format fails."""
        base_txt = (f'The user query: {r["goal"]}\n' +
                    (("Previous actions:\n" + "\n".join(f"Step {j + 1}: {t}" for j, t in enumerate(hist[-8:])))
                     if hist else "(You have done nothing yet.)"))
        img = Image.open(r["image"]).convert("RGB")
        sx, sy = r["w"] / 1000.0, r["h"] / 1000.0         # Qwen3-VL answers on a 0-1000 grid

        def gen(user_txt, n_tok):
            msgs = [{"role": "system",
                     "content": [{"type": "text", "text": SYSTEM.replace("{W}x{H}", f'{r["w"]}x{r["h"]}')}]},
                    {"role": "user",
                     "content": [{"type": "image", "image": img}, {"type": "text", "text": user_txt}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to("cuda")
            g = model.generate(**inp, max_new_tokens=n_tok, do_sample=False)
            return proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]

        cands = parse_candidates(gen(base_txt + "\n" + cand_prompt, 384), sx, sy, 3)
        if cands:
            return cands
        act = parse_call(gen(base_txt, 128), sx, sy)
        return [(0.5, act)] if act else []

    out_path = f"{args.out_prefix}_s{args.shard_id}.jsonl"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w") as w_out:
        for ei, ep in enumerate(ep_ids):
            hist = []
            for r in eps[ep]:
                els = elements.get(f'{r["episode_id"]}_{r["step"]}')
                cands = propose(r, hist)
                pool = [a for _, a in cands]
                oks = [step_ok(p, r) for p in pool]
                w_out.write(json.dumps(dict(
                    episode_id=r["episode_id"], step=r["step"], subsplit=r["subsplit"], image=r["image"],
                    goal=r["goal"], w=r["w"], h=r["h"], gt=r["gt"],
                    cand_texts=[render(p, els) for p in pool], cands=pool, confs=[c for c, _ in cands],
                    response=oks.index(True) if any(oks) else NO_MATCH,
                    hist=list(hist[-8:]),
                )) + "\n")
                n += 1
                if args.history == "gt":
                    hist.append(render(r["gt"], els))
                else:   # the agent's own top-ranked candidate
                    hist.append(render(pool[0] if pool else r["gt"], els))
                if args.limit and n >= args.limit:
                    break
            if args.limit and n >= args.limit:
                break
            if (ei + 1) % 20 == 0:
                print(f"  ep {ei + 1}/{len(ep_ids)} rows {n}", flush=True)
    print(f"DONE shard {args.shard_id}: {n} rows -> {out_path}", flush=True)


def latents(args):
    """Target latents z_t, z_{t+1} of every training step (frozen target encoder, Eq. 3).

    Output: a list of {episode_id, step, z, z_next}; z_next is the latent of the episode's next screenshot,
    None at the last step. Input rows need episode_id, step, image; pass every (episode, step) once."""
    eps = defaultdict(list)
    for pat in args.data.split(","):
        for f in sorted(glob.glob(pat)):
            for line in open(f):
                r = json.loads(line)
                eps[r["episode_id"]].append(r)
    for e in eps:
        eps[e].sort(key=lambda r: r["step"])
        steps = [r["step"] for r in eps[e]]
        if len(set(steps)) != len(steps):
            sys.exit(f"episode {e}: a step appears more than once in --data; pass every (episode, step) once")
    ep_ids = sorted(eps, key=str)[args.shard_id::args.num_shards]
    print(f"shard {args.shard_id}/{args.num_shards}: {len(ep_ids)} episodes, "
          f"{sum(len(eps[e]) for e in ep_ids)} rows", flush=True)

    import torch
    from PIL import Image
    from latent2world.model import TargetEncoder
    print("loading target encoder ...", flush=True)
    encoder = TargetEncoder()

    out, done = [], 0
    for e in ep_ids:
        zs = [encoder(Image.open(os.path.join(args.image_root, r["image"])).convert("RGB")) for r in eps[e]]
        for i, r in enumerate(eps[e]):
            out.append(dict(episode_id=r["episode_id"], step=r["step"],
                            z=zs[i], z_next=zs[i + 1] if i + 1 < len(zs) else None))
            done += 1
        if done % 200 < len(eps[e]):
            print(f"  {done} rows", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    path = args.out.replace(".pt", f"_s{args.shard_id}.pt") if args.num_shards > 1 else args.out
    torch.save(out, path)
    print(f"DONE shard {args.shard_id}: {len(out)} rows -> {path}", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def command(fn):
        doc = inspect.getdoc(fn)
        p = sub.add_parser(fn.__name__, description=doc, help=doc.split("\n")[0],
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        p.set_defaults(run=fn)
        return p

    p = command(episodes)
    p.add_argument("--bench", required=True, choices=["androidcontrol", "aitz"])
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default="data/train")
    p.add_argument("--n-eps", type=int, default=0,
                   help="0 = default (androidcontrol: 800 episodes; aitz: 100 episodes per domain)")
    p.add_argument("--splits", default=None, help="androidcontrol: splits.json")
    p.add_argument("--a11y-dir", default=None, help="androidcontrol: dumped accessibility forests")
    p.add_argument("--tfrecords", default=None, help="androidcontrol: glob of raw TFRecords to dump forests from")

    p = command(candidates)
    p.add_argument("--episodes", required=True, help="episode file of the `episodes` step")
    p.add_argument("--elements", default=None, help="UI-element file; clicks are then rendered as labels")
    p.add_argument("--out-prefix", required=True)
    p.add_argument("--history", default="gt", choices=["gt", "self"])
    p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="the frozen base agent")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="stop after this many rows (smoke test)")

    p = command(latents)
    p.add_argument("--data", required=True, help="comma-separated globs of jsonl files (episode_id, step, image)")
    p.add_argument("--out", required=True, help="output .pt file")
    p.add_argument("--image-root", default="", help="prefix for relative screenshot paths")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1,
                   help="with more than one shard the output is <out>_s<shard>.pt")
    return ap.parse_args()


def main():
    args = parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
