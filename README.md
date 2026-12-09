# Latent World-Action Model for GUI Agents

A frozen GUI agent proposes K candidate actions; when it is uncertain, a LoRA-adapted Qwen3-VL-8B judge
scores all candidates in **one forward pass** and the best one is executed. The judge is trained with an
extra head that predicts the latent of the next screen. No future screen is generated at inference.

| file | content | paper |
|---|---|---|
| `latent2world/model.py` | model (`h_t`, latent action head, transition head), scoring prompt, `Judge`, target encoder | Sec. 3.1, Eq. 1-3 |
| `latent2world/losses.py` | action loss, memory bank, contrastive transition loss | Eq. 2, 4, 5 |
| `latent2world/gate.py` | confidence gate | Algorithm 2 |
| `latent2world/action_schema.py` | action space of the offline benchmarks | App. B.4 |
| `train/prepare_data.py`, `train/train.py` | training data, training loop | Algorithm 1 |
| `eval_offline/` | AndroidControl, AITZ, GUI-Odyssey | Tables 1, 3 |
| `eval_online/` | AndroidWorld (M3A agent) | Table 2 |

```bash
pip install -r requirements.txt   # Python 3.11, PyTorch 2.6, transformers 5.9, peft 0.19
```

## Model

```python
from latent2world.model import LatentWorldActionModel

model = LatentWorldActionModel.from_pretrained(lora_r=16, with_transition_head=True)
inputs = model.prepare(screenshot, goal, candidate_texts, history)
h_t, action_logits = model(inputs, num_candidates=3)      # Eq. 1, 2
z_hat = model.predict_next_latent(h_t)                    # Eq. 3, training only
```

- **Input**: current screenshot, one blank placeholder image per candidate, scoring prompt (goal, last 6 own actions, K candidates).
- **`h_t`**: last-layer hidden state at the final prompt token.
- **Latent action head**: LM output layer restricted to the index tokens `"0".."K-1"`; no extra parameters.
- **Transition head**: one linear layer 4096 -> 4096 on `h_t`; training only.
- **Target encoder**: original Qwen3-VL-8B, mean-pooled last-layer states of a screenshot; frozen.

## Training

```
permute the candidates, move the target index with them
h_t, logits  = model(screenshot, goal, history, candidates)
L_action     = CE(logits, target)                                           Eq. 2
L_transition = InfoNCE(TransitionHead(h_t); + z_next; - {z_now} and bank)   Eq. 4
L            = L_action + lambda * L_transition                             Eq. 5
push (z_next, z_now) into the FIFO bank
```

```bash
# 1. episodes: 800 AndroidControl + 400 AITZ train episodes (CPU)
python train/prepare_data.py episodes --bench androidcontrol --data-dir data/AndroidControl_processed \
    --splits data/AndroidControl/splits.json --a11y-dir data/a11y_raw   # --tfrecords "<glob>" dumps the forests first
python train/prepare_data.py episodes --bench aitz --data-dir data/AITZ/android_in_the_zoo
# 2. candidate pools: frozen agent, K = 3, under ground-truth and self history (self-history files need "_sh")
python train/prepare_data.py candidates --episodes data/train/aitz_train.jsonl --history gt   --out-prefix data/train/aitz_gt_cands
python train/prepare_data.py candidates --episodes data/train/aitz_train.jsonl --history self --out-prefix data/train/aitz_sh_cands
#    androidcontrol: the same two commands plus --elements data/train/androidcontrol_train_elements.json
# 3. target latents z_t, z_{t+1}
python train/prepare_data.py latents --data "data/train/*_train.jsonl" --out data/train/latents.pt
# 4. train (one 48 GB GPU, ~31 GiB, 6-8 h); defaults are the paper configuration
python train/train.py                                                  # -> checkpoints/latent2world
python train/train.py --transition cosine --out checkpoints/cosine     # ablation: cosine | none
python train/train.py --dry-run                                        # CPU: row counts only
```

- A candidate matches the ground truth and there are >= 2 candidates: order permuted, target = new position of the match.
- Otherwise: agent order, target = position 0 (the agent's top candidate).
- Transition loss only on steps with a next screen; the bank is updated after the loss.
- Output: LoRA adapter + `aux.pt` (transition head), checkpoint with the best validation accuracy.

## Inference

1. **Propose**: the agent returns K candidates, best first, each with a confidence.
2. **Gate**: keep the agent's top candidate if fewer than K candidates, the top one is terminal, exactly one reaches the threshold, or the top two are identical.
3. **Judge**: otherwise one forward pass picks the candidate.

```python
from latent2world.gate import gate_open
from latent2world.model import Judge

judge = Judge(adapter="checkpoints/latent2world")
is_open, _ = gate_open(actions, confidences, k=3, threshold=0.95)
pick = judge.pick(screenshot, goal, candidate_texts, history) if is_open else 0
```

### Offline (AndroidControl, AITZ, GUI-Odyssey)

```bash
python eval_offline/prepare_episodes.py androidcontrol-extract --data-root data     # needs tensorflow
python eval_offline/prepare_episodes.py androidcontrol --data-root data --out-dir data/episodes
python eval_offline/prepare_episodes.py aitz    --data-root data --out-dir data/episodes
python eval_offline/prepare_episodes.py odyssey --data-root data --out-dir data/episodes

E=data/episodes
python eval_offline/run_offline.py --eval $E/androidcontrol_test.jsonl --elements $E/elements.json --selector base   --out runs/ac_base
python eval_offline/run_offline.py --eval $E/androidcontrol_test.jsonl --elements $E/elements.json --selector latent --out runs/ac_latent
# AITZ: --eval $E/aitz_test.jsonl --elements $E/elements.json      GUI-Odyssey: --eval $E/odyssey_test.jsonl
# another agent behind an OpenAI-compatible endpoint: --proposer-url http://127.0.0.1:8300/v1 --proposer-name <model>
#   [--proposer-key-env OPENAI_API_KEY] [--proposer-coord norm1000|resized|pixel] [--proposer-reasoning medium]
```

Output: `runs/<name>.jsonl` (one record per step) and `runs/<name>_summary.json` (type, grounding, step success rate, gate-open share).
Gate threshold: `--conf-hi 1.0` (default).

### Online (AndroidWorld)

Needs an installed AndroidWorld tree and a set-up emulator (tested with the unmodified `android_world` tree
of https://github.com/AMAP-ML/Code2World at commit `f01a98f`); `export AW_ROOT=<that tree>`.

```bash
# agent: any OpenAI-compatible endpoint, here Qwen3-VL-8B on vLLM
vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8300 --served-model-name agent --max-model-len 16384 \
  --limit-mm-per-prompt '{"image":4}' --mm-processor-kwargs '{"max_pixels":200704}'
export AW_LLM_BASE_URL=http://127.0.0.1:8300/v1/chat/completions AW_LLM_MODEL=agent
# judge service (port 9900)
JUDGE_ADAPTER=checkpoints/latent2world python eval_online/judge_service.py
# base = M3A; latent = M3A + candidate suffix + gate + judge. Re-run to resume.
PYTHONPATH=$AW_ROOT python eval_online/run_online.py --agent base   --checkpoint_dir results_online/base
PYTHONPATH=$AW_ROOT python eval_online/run_online.py --agent latent --checkpoint_dir results_online/latent
```

| variable | default | meaning |
|---|---|---|
| `CAND_K` | 3 | number of candidates K (start the judge with `JUDGE_MAXC=K`) |
| `GATE_CONF` | 0.95 | confidence threshold of the gate |
| `JUDGE_URL` | `http://127.0.0.1:9900/score` | judge service |
| `AW_LLM_BASE_URL`, `AW_LLM_MODEL`, `AW_LLM_KEY_ENV` | required, required, unset | chat-completions URL, model name, name of the variable holding the API key |
| `AW_LLM_REASONING`, `AW_LLM_MAX_TOKENS` | unset, 2048 | reasoning effort for reasoning models, reply cap |
