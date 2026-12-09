"""Train the latent world-action model (paper Algorithm 1). For every training example:

    permute the candidate order and relabel y
    h_t, logits  = W_theta(s_t, g, H_t, {a^k})                                    (Eq. 1)
    L_action     = CE(softmax(logits), y)                                         (Eq. 2)
    z_hat        = TransitionHead(h_t)                                            (Eq. 3)
    L_transition = InfoNCE(z_hat; positive z_{t+1}; negatives {z_t} U B; tau)     (Eq. 4)
    L            = L_action + lambda * L_transition; push (z_{t+1}, z_t) into B   (Eq. 5)

    python train/train.py                                                  # paper configuration
    python train/train.py --transition cosine --out checkpoints/cosine     # ablations: cosine | none
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NUM_SHOWN = 3        # K
NO_MATCH = 4         # `response` of pool rows in which no candidate matches the ground truth
MAX_CAND_CHARS = 120


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cands", default="data/train/*_gt_cands*_s*.jsonl,data/train/*_sh_cands*_s*.jsonl",
                    help="comma-separated globs of candidate-pool jsonl files (prepare_data.py candidates)")
    ap.add_argument("--feats", default="data/train/latents*.pt",
                    help="comma-separated globs of target-latent files (prepare_data.py latents)")
    ap.add_argument("--out", default="checkpoints/latent2world",
                    help="output directory: LoRA adapter + transition head")
    ap.add_argument("--transition", default="contrastive", choices=["none", "cosine", "contrastive"],
                    help="transition objective: contrastive (Eq. 4), cosine (point-wise ablation), none")
    ap.add_argument("--lam", type=float, default=1.0, help="lambda, weight of the transition loss")
    ap.add_argument("--tau", type=float, default=0.07, help="contrastive temperature")
    ap.add_argument("--bank", type=int, default=192, help="memory-bank size in (z_next, z_now) pairs")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--bs", type=int, default=8, help="effective batch size (gradient accumulation)")
    ap.add_argument("--lora-r", type=int, default=16,
                    help="LoRA rank (alpha = 2r); ranks above 16 need more than 48 GB of GPU memory")
    ap.add_argument("--val-frac", type=float, default=0.08, help="fraction of episodes held out")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--image-root", default="", help="prefix for relative screenshot paths in the pools")
    ap.add_argument("--dry-run", action="store_true",
                    help="load the data, print counts and a digest of the example schedule, then exit")
    return ap.parse_args()


# ---------------------------------------------------------------------------------------------- data
def load_rows(cands, feats):
    """Candidate-pool rows joined with their target latents z_t (`z_now`) and z_{t+1} (`z_next`)."""
    import torch
    meta = {}
    for pat in cands.split(","):
        for f in sorted(glob.glob(pat)):
            # Self-history pools ("_sh" files) repeat the steps of the ground-truth-history pools: tag
            # their episode id so both copies are kept; latents stay keyed by the original id.
            tag = "#sh" if "_sh" in os.path.basename(f) else ""
            for line in open(f):
                x = json.loads(line)
                x["_zkey"] = (str(x["episode_id"]), x["step"])
                x["episode_id"] = f'{x["episode_id"]}{tag}'
                meta[(str(x["episode_id"]), x["step"])] = x
    z_next, z_now = {}, {}
    for f in sorted(f for pat in feats.split(",") for f in glob.glob(pat)):
        for r in torch.load(f, weights_only=True):
            key = (str(r["episode_id"]), r["step"])
            z_now[key] = r["z"]
            if r["z_next"] is not None:
                z_next[key] = r["z_next"]
    rows = []
    for m in meta.values():
        if not m.get("cand_texts"):
            continue
        m = dict(m)
        m["z_next"] = z_next.get(m["_zkey"])             # None at the last step of an episode
        m["z_now"] = z_now.get(m["_zkey"])
        rows.append(m)
    return rows


def has_target(r):
    """A candidate matched the ground truth and there is more than one candidate to choose from."""
    return r["response"] < NO_MATCH and len(r["cand_texts"][:NUM_SHOWN]) >= 2


def split_by_episode(rows, val_frac):
    """Episode-level hold-out; validation keeps only rows with a matching candidate and >= 2 candidates."""
    eps = sorted({str(r["episode_id"]) for r in rows}, key=str)
    random.shuffle(eps)
    val_eps = set(eps[:max(3, int(len(eps) * val_frac))])
    train = [r for r in rows if str(r["episode_id"]) not in val_eps]
    val = [r for r in rows if str(r["episode_id"]) in val_eps
           and r["response"] < NO_MATCH and len(r["cand_texts"]) >= 2]
    return train, val


def permuted_examples(train):
    """One shuffled epoch of (row, perm, y): candidate `perm[i]` is shown at position i, target is y.
    Rows without a matching candidate, or with a single one, keep the agent's order and target 0."""
    random.shuffle(train)
    for r in train:
        n = len(r["cand_texts"][:NUM_SHOWN])
        if has_target(r):
            perm = random.sample(range(n), n)
            y = perm.index(min(r["response"], n - 1))
        else:
            perm, y = list(range(n)), 0
        yield r, perm, y


def dry_run(train, epochs):
    from latent2world.model import pick_text
    h = hashlib.sha256()
    for ep in range(epochs):
        for r, perm, y in permuted_examples(train):
            cts = [r["cand_texts"][j] for j in perm]
            h.update(json.dumps([ep, r["episode_id"], r["step"], perm, y,
                                 pick_text(r["goal"], r.get("hist"), cts, MAX_CAND_CHARS)]).encode())
    print(f"schedule digest ({epochs} epochs, {epochs * len(train)} examples): {h.hexdigest()}", flush=True)


# ---------------------------------------------------------------------------------------------- training
def main():
    args = parse_args()
    random.seed(args.seed)
    rows = load_rows(args.cands, args.feats)
    if not rows:
        sys.exit(f"no training rows found for --cands {args.cands}")
    train, val = split_by_episode(rows, args.val_frac)
    print(f"train {len(train)} (with z_next: {sum(1 for r in train if r['z_next'] is not None)}) | "
          f"val paired {len(val)}", flush=True)
    if args.dry_run:
        dry_run(train, args.epochs)
        return

    import torch
    from PIL import Image
    from latent2world.losses import (MemoryBank, action_loss, contrastive_transition_loss,
                                     cosine_transition_loss)
    from latent2world.model import LatentWorldActionModel

    torch.manual_seed(args.seed)
    model = LatentWorldActionModel.from_pretrained(lora_r=args.lora_r, with_transition_head=True)
    model.backbone.print_trainable_parameters()
    bank = MemoryBank(args.bank)

    def encode_row(r, perm=None):
        cts = r["cand_texts"][:NUM_SHOWN]
        if perm is not None:
            cts = [cts[j] for j in perm]
        image = Image.open(os.path.join(args.image_root, r["image"])).convert("RGB")
        return model.prepare(image, r["goal"], cts, r.get("hist"), max_cand_chars=MAX_CAND_CHARS), len(cts)

    @torch.no_grad()
    def evaluate():
        """Action-head accuracy on held-out rows; `hard` = target is not the agent's top-ranked candidate."""
        model.eval()
        ok = n = hard_ok = hard_n = 0
        for r in val:
            inputs, k = encode_row(r)
            _, logits = model(inputs, k, return_hidden=False)
            pred = int(logits.argmax())
            ok += int(pred == r["response"])
            n += 1
            if r["response"] != 0:
                hard_n += 1
                hard_ok += int(pred == r["response"])
        model.train()
        return ok / max(n, 1), hard_ok, hard_n

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=0.0)
    acc, h0, h1 = evaluate()
    print(f"pre-train: val acc {acc:.4f} | hard {h0}/{h1}", flush=True)
    best = 0.0
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.train()
    for ep in range(args.epochs):
        opt.zero_grad()
        for i, (r, perm, y) in enumerate(permuted_examples(train)):
            inputs, k = encode_row(r, perm)
            h_t, logits = model(inputs, k)
            loss = action_loss(logits, y)
            # the last step of an episode has no next screen
            if (args.transition != "none" and args.lam > 0
                    and r["z_next"] is not None and r["z_now"] is not None):
                z_hat = model.predict_next_latent(h_t)
                z_next = r["z_next"].to(model.device).float()
                z_now = r["z_now"].to(model.device).float()
                if args.transition == "contrastive":
                    loss = loss + args.lam * contrastive_transition_loss(z_hat, z_next, z_now, bank, args.tau)
                    bank.push(z_next, z_now)             # after the loss
                else:
                    loss = loss + args.lam * cosine_transition_loss(z_hat, z_next)
            (loss / args.bs).backward()
            if (i + 1) % args.bs == 0:
                opt.step()
                opt.zero_grad()
        acc, h0, h1 = evaluate()
        print(f"epoch {ep}: val acc {acc:.4f} | hard {h0}/{h1}", flush=True)
        if acc > best:
            best = acc
            model.save_pretrained(args.out)
    print(f"BEST val acc {best:.4f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
