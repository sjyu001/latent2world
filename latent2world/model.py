"""Latent world-action model (paper Sec. 3): model, scoring prompt, inference wrapper, target encoder.

    h_t        = W_theta(s_t, g, H_t, A_t)   last-layer hidden state at the final prompt token   (Eq. 1)
    scores_k   = w_k^T h_t                   LM output layer at the index tokens "0".."K-1"       (Eq. 2)
    z_hat_next = Linear(h_t)                 transition head, 4096 -> 4096, training only         (Eq. 3)
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ------------------------------------------------------------------ scoring prompt (Prompt E.4)
# Do not edit the strings: the adapter is trained on exactly this text.
PICK_PROMPT = (
    'This is the current mobile-GUI screen (first image). Goal: "{goal}".\n'
    'Steps already completed:\n{hist}\n'
    'Candidate next actions, each followed by a world model\'s prediction of the resulting screen:\n{cands}\n'
    'Which candidate best advances the goal? Answer with ONLY the number (0-{last}).')
NO_HIST = "  (none - this is the first step)"

HISTORY_LEN = 6          # most recent own actions shown
HISTORY_CHARS = 100      # characters per history entry
BLANK_SIZE = (256, 512)  # placeholder image after each candidate
BLANK_COLOR = (240, 240, 240)


def format_history(hist):
    if not hist:
        return NO_HIST
    return "\n".join(f"  Step {j + 1}: {x[:HISTORY_CHARS]}" for j, x in enumerate(hist[-HISTORY_LEN:]))


def format_candidates(cand_texts, max_chars=None):
    """Numbered list. Training and the online service use max_chars=120."""
    return "\n".join(f"{i}. {t[:max_chars] if max_chars else t}" for i, t in enumerate(cand_texts))


def pick_text(goal, hist, cand_texts, max_chars=None):
    return PICK_PROMPT.format(goal=goal, hist=format_history(hist),
                              cands=format_candidates(cand_texts, max_chars), last=len(cand_texts) - 1)


# ------------------------------------------------------------------ model
BASE_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
MAX_PIXELS = 200704                 # per image
LATENT_DIM = 4096                   # target-encoder latent
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TRANSITION_HEAD_FILE = "aux.pt"     # saved next to the LoRA adapter
BLANK = Image.new("RGB", BLANK_SIZE, BLANK_COLOR)


def index_token_ids(tokenizer, n, device="cuda"):
    """Token ids of "0".."n-1" (the rows of the latent action head)."""
    return torch.tensor([tokenizer(str(k), add_special_tokens=False)["input_ids"][0] for k in range(n)],
                        device=device)


def build_content(image, goal, cand_texts, hist, max_cand_chars=None):
    """Prompt content: screenshot, one blank placeholder image per candidate, scoring text."""
    content = [{"type": "image", "image": image}]
    content += [{"type": "image", "image": BLANK} for _ in cand_texts]
    content.append({"type": "text", "text": pick_text(goal, hist, cand_texts, max_cand_chars)})
    return content


def encode(proc, content, device="cuda"):
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                    add_generation_prompt=True, return_dict=True,
                                    return_tensors="pt").to(device)


class LatentWorldActionModel(nn.Module):
    """LoRA-adapted backbone + latent action head + optional transition head. Used for training and inference."""

    def __init__(self, backbone, processor, transition_head=None, max_index_tokens=5, device="cuda"):
        super().__init__()
        self.backbone = backbone
        self.processor = processor
        self.transition_head = transition_head
        self.device = device
        self.index_ids = index_token_ids(processor.tokenizer, max_index_tokens, device)

    # ------------------------------------------------------------------ construction / persistence
    @classmethod
    def from_pretrained(cls, base=BASE_MODEL, adapter=None, with_transition_head=False, lora_r=None,
                        lora_alpha=None, lora_dropout=0.05, max_pixels=MAX_PIXELS, max_index_tokens=5,
                        device="cuda"):
        """adapter: saved LoRA adapter directory (inference). lora_r: fresh LoRA of this rank (training).
        Neither: the unadapted backbone. with_transition_head: attach the head (loaded from `adapter` if saved)."""
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(base, max_pixels=max_pixels)
        llm = Qwen3VLForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16,
                                                              device_map=device)
        if adapter:
            from peft import PeftModel
            backbone = PeftModel.from_pretrained(llm, adapter)
        elif lora_r:
            from peft import LoraConfig, get_peft_model
            backbone = get_peft_model(llm, LoraConfig(
                r=lora_r, lora_alpha=lora_alpha if lora_alpha is not None else 2 * lora_r,
                lora_dropout=lora_dropout, task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
        else:
            backbone = llm
        head = None
        if with_transition_head:
            cfg = llm.config
            hidden = cfg.text_config.hidden_size if hasattr(cfg, "text_config") else cfg.hidden_size
            head = nn.Linear(hidden, LATENT_DIM).to(device).to(torch.float32)
            saved = os.path.join(adapter, TRANSITION_HEAD_FILE) if adapter else None
            if saved and os.path.exists(saved):
                head.load_state_dict(torch.load(saved, map_location=device, weights_only=True))
        model = cls(backbone, proc, head, max_index_tokens, device)
        return model if (lora_r and not adapter) else model.eval()

    def save_pretrained(self, out_dir):
        """Save the LoRA adapter and, if attached, the transition head."""
        self.backbone.save_pretrained(out_dir)
        if self.transition_head is not None:
            torch.save(self.transition_head.state_dict(), os.path.join(out_dir, TRANSITION_HEAD_FILE))

    def trainable_parameters(self):
        """LoRA matrices, then the transition head."""
        params = [p for p in self.backbone.parameters() if p.requires_grad]
        if self.transition_head is not None:
            params += list(self.transition_head.parameters())
        return params

    # ------------------------------------------------------------------ forward
    def prepare(self, image, goal, cand_texts, hist, max_cand_chars=None):
        """Encode one scoring prompt."""
        return encode(self.processor,
                      build_content(image, goal, cand_texts, hist, max_cand_chars), self.device)

    def forward(self, inputs, num_candidates, return_hidden=True):
        """One forward pass -> (h_t [hidden] or None, action_logits [num_candidates])."""
        out = self.backbone(**inputs, output_hidden_states=return_hidden)
        action_logits = out.logits[0, -1][self.index_ids[:num_candidates]].float()
        h_t = out.hidden_states[-1][0, -1].float() if return_hidden else None
        return h_t, action_logits

    def predict_next_latent(self, h_t):
        """z_hat_{t+1} = TransitionHead(h_t) (Eq. 3), not normalised."""
        return self.transition_head(h_t)


# ------------------------------------------------------------------ inference
class Judge:
    """Scores the K candidates of one step. `adapter=None`: unadapted backbone."""

    def __init__(self, adapter=None, base=BASE_MODEL, max_candidates=3, device="cuda"):
        self.model = LatentWorldActionModel.from_pretrained(
            base=base, adapter=adapter, with_transition_head=False,
            max_index_tokens=max(5, max_candidates), device=device)
        self.max_candidates = max_candidates

    @torch.no_grad()
    def scores(self, image, goal, cand_texts, hist, max_cand_chars=None):
        """One logit per candidate."""
        cts = cand_texts[:self.max_candidates]
        inputs = self.model.prepare(image, goal, cts, hist, max_cand_chars)
        _, logits = self.model(inputs, len(cts), return_hidden=False)
        return logits

    def pick(self, image, goal, cand_texts, hist, max_cand_chars=None):
        """Index of the candidate to execute."""
        return int(self.scores(image, goal, cand_texts, hist, max_cand_chars).argmax())


# ------------------------------------------------------------------ frozen target encoder (Eq. 3, App. B.2.2)
TARGET_MAX_PIXELS = 448 * 896
# Constant text after the screenshot. It is pooled with the image tokens: keep it unchanged.
TEXT_STUB = "Action: . Goal: "


class TargetEncoder:
    def __init__(self, base=BASE_MODEL, max_pixels=TARGET_MAX_PIXELS, device="cuda"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(base, max_pixels=max_pixels)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        self.model.eval().requires_grad_(False).to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, image):
        """PIL image -> [4096] unit-norm latent (CPU)."""
        content = [{"type": "image", "image": image}, {"type": "text", "text": TEXT_STUB}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=False)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt", padding=True).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                             pixel_values=inputs["pixel_values"].to(torch.bfloat16),
                             image_grid_thw=inputs["image_grid_thw"],
                             mm_token_type_ids=inputs.get("mm_token_type_ids"),
                             output_hidden_states=True, return_dict=True)
            hs = out.hidden_states[-1].float()
            keep = (inputs["attention_mask"] != 0).float().unsqueeze(-1)
            z = (hs * keep).sum(1) / keep.sum(1).clamp_min(1)
            return F.normalize(z, dim=-1)[0].cpu()
