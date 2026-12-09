# -*- coding: utf-8 -*-
"""Episode sets for offline evaluation: AndroidControl, AITZ, GUI-Odyssey (paper App. B.4).

Writes one jsonl per benchmark, one line per step: {episode_id, step, order, n_steps, subsplit, image, goal, gt,
w, h, bbox, gt_text}, and elements.json: {"<episode_id>_<step>": [[x1, y1, x2, y2, label, clickable], ...]}.
Under --data-root: AndroidControl/ (TFRecords, splits.json, test_subsplits.json), AITZ/android_in_the_zoo/test/,
GUIOdyssey/ (splits/random_split.json, annotations/, screenshots/).

  python eval_offline/prepare_episodes.py androidcontrol-extract --data-root data    # TFRecords -> frames, forests
  python eval_offline/prepare_episodes.py {androidcontrol,aitz,odyssey} --data-root data --out-dir data/episodes
"""
import argparse
import collections
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from latent2world.action_schema import swipe_dir  # noqa: E402


def write_rows(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as w:
        for r in rows:
            w.write(json.dumps(r) + "\n")
    eps = collections.Counter(r["episode_id"] for r in rows)
    print(f"episodes {len(eps)} | steps {len(rows)} | by subsplit "
          f"{dict(collections.Counter(r['subsplit'] for r in rows))} -> {path}")


def update_elements(new, path):
    """Merge `new` into the element file (one file serves all benchmarks; keys do not collide)."""
    elems = json.load(open(path)) if os.path.exists(path) else {}
    elems.update(new)
    json.dump(elems, open(path, "w"))
    print(f"elements: +{len(new)} screens, total {len(elems)} -> {path}")


# ---------------------------------------------------------------- AndroidControl

def androidcontrol_extract(args):
    """TFRecords -> frames + steps.jsonl (all episodes) and the accessibility forests of the test episodes."""
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    src = f"{args.data_root}/AndroidControl"
    dst = f"{args.data_root}/AndroidControl_processed"
    test = set(json.load(open(f"{src}/splits.json"))["test"])
    a11y = args.a11y_dir or f"{args.data_root}/a11y_raw"
    os.makedirs(f"{dst}/frames", exist_ok=True)
    os.makedirs(a11y, exist_ok=True)
    n_eps = n_steps = 0
    with open(f"{dst}/steps.jsonl", "w", encoding="utf-8") as out:
        for fp in sorted(glob.glob(f"{src}/android_control-*-of-*")):
            for raw in tf.data.TFRecordDataset(fp, compression_type="GZIP"):
                ex = tf.train.Example()
                ex.ParseFromString(raw.numpy())
                f = ex.features.feature
                ep = int(f["episode_id"].int64_list.value[0])
                goal = f["goal"].bytes_list.value[0].decode("utf-8")
                shots = list(f["screenshots"].bytes_list.value)
                actions = list(f["actions"].bytes_list.value)
                instr = list(f["step_instructions"].bytes_list.value)
                widths = list(f["screenshot_widths"].int64_list.value)
                heights = list(f["screenshot_heights"].int64_list.value)
                os.makedirs(f"{dst}/frames/{ep}", exist_ok=True)
                frames = []
                for i, png in enumerate(shots):
                    rel = f"frames/{ep}/frame_{i:03d}.png"
                    if not os.path.exists(f"{dst}/{rel}"):
                        with open(f"{dst}/{rel}", "wb") as w:
                            w.write(png)
                    frames.append(rel)
                if ep in test:
                    # Step i acts on screenshot / tree i. Forests are stored 1-based: step i -> <ep>_<i+1>.pb.
                    for i, t in enumerate(f["accessibility_trees"].bytes_list.value[:-1]):
                        with open(f"{a11y}/{ep}_{i + 1}.pb", "wb") as w:
                            w.write(t)
                for t in range(len(shots) - 1):
                    try:
                        action = json.loads(actions[t].decode("utf-8"))
                    except Exception:
                        action = {"action_type": "unknown", "raw": str(actions[t])}
                    out.write(json.dumps({
                        "episode_id": ep, "step": t, "goal": goal,
                        "step_instruction": instr[t].decode("utf-8") if t < len(instr) else "",
                        "action": action, "current_frame": frames[t], "next_frame": frames[t + 1],
                        "width": int(widths[t]), "height": int(heights[t])}, ensure_ascii=False) + "\n")
                    n_steps += 1
                n_eps += 1
    print(f"AndroidControl: {n_eps} episodes, {n_steps} steps -> {dst} | test-split forests -> {a11y}")


def read_forest(path, action):
    """Accessibility forest -> (bbox of the smallest node containing the click point | None, screen elements)."""
    from android_env.proto.a11y import android_accessibility_forest_pb2 as fpb
    forest = fpb.AndroidAccessibilityForest()
    forest.ParseFromString(open(path, "rb").read())
    click = action.get("action_type") in ("click", "long_press")
    x, y = action.get("x"), action.get("y")
    best, barea, els = None, 1e18, []
    for wnd in forest.windows:
        for n in wnd.tree.nodes:
            b = n.bounds_in_screen
            if click and b.left <= x <= b.right and b.top <= y <= b.bottom:
                area = max(1, (b.right - b.left)) * max(1, (b.bottom - b.top))
                if area < barea:
                    barea, best = area, [b.left, b.top, b.right, b.bottom]
            if b.right <= b.left or b.bottom <= b.top:
                continue
            lab = (n.text or n.content_description or n.hint_text or "").strip()
            if not lab and not n.is_clickable:
                continue                            # unlabelled and not interactive: useless for rendering
            els.append([b.left, b.top, b.right, b.bottom, lab[:60], bool(n.is_clickable)])
    return best, els


def androidcontrol(args):
    """Test episodes of 3-15 steps whose click steps all have a target-element box, shuffled per sub-split
    with a fixed seed; `--subset` keeps the first 40 of IDD / task_unseen / app_unseen."""
    per_sub = 40 if args.subset else 10000
    subsplits = ("IDD", "task_unseen", "app_unseen") if args.subset else \
        ("IDD", "task_unseen", "app_unseen", "category_unseen")
    data = f"{args.data_root}/AndroidControl_processed"
    a11y = args.a11y_dir or f"{args.data_root}/a11y_raw"
    test = set(json.load(open(f"{args.data_root}/AndroidControl/splits.json"))["test"])
    ep2split = {}
    for name, ids in json.load(open(f"{args.data_root}/AndroidControl/test_subsplits.json")).items():
        for e in ids:
            ep2split[e] = name            # an episode listed in several sub-splits keeps the last one

    by_ep = collections.defaultdict(list)
    for line in open(f"{data}/steps.jsonl"):
        s = json.loads(line)
        if s["episode_id"] in test:
            by_ep[s["episode_id"]].append(s)

    pools = collections.defaultdict(list)
    info = {}                                             # (episode, step) -> (bbox, elements)
    for ep, ss in by_ep.items():
        ss = sorted(ss, key=lambda x: x.get("step", x.get("step_id", 0)))
        if not (3 <= len(ss) <= 15) or ep2split.get(ep) not in subsplits:
            continue
        if any(not os.path.exists(f'{data}/{x["current_frame"]}') for x in ss):
            continue
        ok = True
        for x in ss:
            a = x.get("action", {})
            st = x.get("step", x.get("step_id"))
            p = f"{a11y}/{ep}_{st + 1}.pb"               # forests are stored 1-based (see androidcontrol_extract)
            bbox, els = read_forest(p, a) if os.path.exists(p) else (None, None)
            if a.get("action_type") in ("click", "long_press") and bbox is None:
                ok = False
                break
            info[(ep, st)] = (bbox if a.get("action_type") in ("click", "long_press") else None, els)
        if ok:
            pools[ep2split[ep]].append((ep, ss))

    random.seed(7)
    rows, elements = [], {}
    for sp in subsplits:
        pool = pools[sp]
        random.shuffle(pool)
        for ep, ss in pool[:per_sub]:
            for i, x in enumerate(ss):
                st = x.get("step", x.get("step_id"))
                bbox, els = info[(ep, st)]
                rows.append(dict(
                    episode_id=ep, step=st, order=i, n_steps=len(ss), subsplit=sp,
                    image=f'{data}/{x["current_frame"]}', goal=x.get("goal", ""),
                    gt=x.get("action", {}), w=x.get("width", 1080), h=x.get("height", 2400), bbox=bbox,
                    gt_text=x.get("step_instruction", "") or x.get("our_action_text", "")))
                if els is not None:
                    elements[f"{ep}_{st}"] = els
    write_rows(rows, f"{args.out_dir}/androidcontrol_test{'_sub' if args.subset else ''}.jsonl")
    if not args.no_elements:
        update_elements(elements, f"{args.out_dir}/elements.json")


# ---------------------------------------------------------------- AITZ

def aitz_elements(step):
    """AITZ ships its own UI annotation: positions are (y, x, height, width); icons are named by type."""
    try:
        pos, txt, typ = json.loads(step["ui_positions"]), json.loads(step["ui_text"]), json.loads(step["ui_types"])
    except Exception:
        return []
    els = []
    for (y, x, hh, ww), t, ty in zip(pos, txt, typ):
        lab = (t or "").strip() or (ty.replace("ICON_", "").title() if ty.startswith("ICON_") else "")
        if lab:
            els.append([x, y, x + ww, y + hh, lab[:60], True])
    return els


def aitz(args):
    """AITZ test episodes (AITW action codes: 4 dual point, 3 type, 5/6/7 back/home/enter, 10 complete;
    touch and lift are relative (y, x)). `--subset`: first 30 episodes of 3-12 steps per domain."""
    from PIL import Image
    per_dom, lmin, lmax = (30, 3, 12) if args.subset else (10000, 1, 100)
    root = f"{args.data_root}/AITZ/android_in_the_zoo/test"
    random.seed(11)
    rows, elements = [], {}
    for dom in ("general", "install", "google_apps", "web_shopping"):
        files = sorted(glob.glob(f"{root}/{dom}/*/*.json"))
        random.shuffle(files)
        kept = 0
        for f in files:
            if kept >= per_dom:
                break
            steps = sorted(json.load(open(f)), key=lambda s: s["step_id"])
            if not (lmin <= len(steps) <= lmax):
                continue
            imgs = [f'{root}/{s["image_path"]}' for s in steps]
            if any(not os.path.exists(p) for p in imgs):
                continue
            recs, els, ok = [], {}, True
            for i, (s, ip) in enumerate(zip(steps, imgs)):
                w, h = Image.open(ip).size
                t = s["result_action_type"]
                if t == 4:
                    ty, tx = json.loads(s["result_touch_yx"])
                    ly, lx = json.loads(s["result_lift_yx"])
                    if abs(ty - ly) < 0.04 and abs(tx - lx) < 0.04:
                        gt = {"action_type": "click", "x": tx * w, "y": ty * h}
                    else:
                        gt = {"action_type": "scroll", "direction": swipe_dir((ly - ty) * h, (lx - tx) * w)}
                elif t == 3:
                    gt = {"action_type": "input_text", "text": s.get("result_action_text", "")}
                elif t == 5:
                    gt = {"action_type": "navigate_back"}
                elif t == 6:
                    gt = {"action_type": "navigate_home"}
                elif t == 7:
                    gt = {"action_type": "press_enter"}
                elif t == 10:
                    gt = {"action_type": "terminate"}
                else:
                    ok = False
                    break
                ep = f'{dom}-{s["episode_id"]}'
                recs.append(dict(episode_id=ep, step=s["step_id"], order=i, n_steps=len(steps), subsplit=dom,
                                 image=ip, goal=s.get("instruction", ""), gt=gt, w=w, h=h, bbox=None, gt_text=""))
                els[f'{ep}_{s["step_id"]}'] = aitz_elements(s)
            if ok:
                rows += recs
                elements.update(els)
                kept += 1
    write_rows(rows, f"{args.out_dir}/aitz_test{'_sub' if args.subset else ''}.jsonl")
    if not args.no_elements:
        update_elements(elements, f"{args.out_dir}/elements.json")


# ---------------------------------------------------------------- GUI-Odyssey

def odyssey_action(s, w, h):
    """GUI-Odyssey annotation -> shared action space (coordinates are given on a 0-1000 grid)."""
    a, info = s["action"], s["info"]
    if a == "CLICK":
        if isinstance(info, str):
            return {"KEY_HOME": {"action_type": "navigate_home"},
                    "KEY_BACK": {"action_type": "navigate_back"}}.get(info)
        x, y = info[0]
        return {"action_type": "click", "x": x / 1000 * w, "y": y / 1000 * h}
    if a == "LONG_PRESS":
        x, y = info[0]
        return {"action_type": "long_press", "x": x / 1000 * w, "y": y / 1000 * h}
    if a == "SCROLL":
        (x1, y1), (x2, y2) = info
        return {"action_type": "scroll", "direction": swipe_dir((y2 - y1), (x2 - x1))}
    if a == "TEXT":
        return {"action_type": "input_text", "text": info if isinstance(info, str) else ""}
    if a in ("COMPLETE", "INCOMPLETE"):
        return {"action_type": "terminate"}
    return None


def odyssey(args):
    """Random-split test episodes of 4-12 steps, fixed-seed shuffle, first `--num-episodes` kept."""
    from PIL import Image
    root = f"{args.data_root}/GUIOdyssey"
    shots = f"{root}/screenshots"
    os.makedirs(shots, exist_ok=True)
    random.seed(11)
    split = json.load(open(f"{root}/splits/random_split.json"))["test"]
    random.shuffle(split)
    repo = {}

    def fetch(name):
        dst = f"{shots}/{name}"
        if os.path.exists(dst):
            return dst
        if args.no_download:
            return None
        import shutil
        from huggingface_hub import HfApi, hf_hub_download
        if not repo:
            for p in HfApi().list_repo_files("OpenGVLab/GUI-Odyssey", repo_type="dataset"):
                repo[os.path.basename(p)] = p
        if name not in repo:
            return None
        try:
            shutil.copyfile(hf_hub_download("OpenGVLab/GUI-Odyssey", repo[name], repo_type="dataset"), dst)
            return dst
        except Exception as e:
            print("  fetch fail", name, e, flush=True)
            return None

    rows, kept = [], 0
    for ep in split:
        if kept >= args.num_episodes:
            break
        f = f"{root}/annotations/{str(ep).removesuffix('.json')}.json"     # split entries carry a .json suffix
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        steps = d["steps"]
        if not (4 <= len(steps) <= 12):
            continue
        paths = []
        for s in steps:
            p = fetch(s["screenshot"])
            if p is None:
                break
            paths.append(p)
        if len(paths) != len(steps):
            continue
        recs, ok = [], True
        for i, (s, ip) in enumerate(zip(steps, paths)):
            try:
                w, h = Image.open(ip).size
            except Exception:
                ok = False
                break
            gt = odyssey_action(s, w, h)
            if gt is None:
                ok = False
                break
            ti = d.get("task_info")
            recs.append(dict(episode_id=str(d["episode_id"]), step=s["step"], order=i, n_steps=len(steps),
                             subsplit="odyssey_test", image=ip,
                             goal=ti.get("instruction", "") if isinstance(ti, dict) else str(d.get("task_info", "")),
                             gt=gt, w=w, h=h, bbox=None, gt_text=""))
        if ok:
            rows += recs
            kept += 1
    write_rows(rows, f"{args.out_dir}/odyssey_test.jsonl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench", choices=["androidcontrol-extract", "androidcontrol", "aitz", "odyssey"])
    ap.add_argument("--data-root", default="data", help="directory holding the datasets (see layout above)")
    ap.add_argument("--out-dir", default="data/episodes")
    ap.add_argument("--subset", action="store_true",
                    help="androidcontrol / aitz: build a smaller set (written with a _sub suffix)")
    ap.add_argument("--no-elements", action="store_true", help="do not add this set's screens to elements.json")
    ap.add_argument("--a11y-dir", default="", help="androidcontrol: accessibility forests "
                                                   "(default <data-root>/a11y_raw)")
    ap.add_argument("--num-episodes", type=int, default=160, help="odyssey: number of episodes")
    ap.add_argument("--no-download", action="store_true",
                    help="odyssey: skip episodes with screenshots that are not on disk instead of downloading them")
    args = ap.parse_args()
    {"androidcontrol-extract": androidcontrol_extract, "androidcontrol": androidcontrol,
     "aitz": aitz, "odyssey": odyssey}[args.bench](args)


if __name__ == "__main__":
    main()
