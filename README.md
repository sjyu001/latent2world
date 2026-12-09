<div align="center">

# 🌐 Latent World-Action Model for GUI Agents

**World-model knowledge at training time. One forward pass at inference.**

A frozen GUI agent proposes K candidate actions.<br>
When it is uncertain, a small judge scores all of them at once and the best one is executed.

[![arXiv](https://img.shields.io/badge/arXiv-2610.14228-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.14228)

[🔧 Setup](#-0-setup) · [📦 Datasets](#-1-datasets) · [🔥 Training](#-2-training) · [📊 Offline](#-3-offline-evaluation) · [📱 Online](#-4-online-evaluation) · [🧩 Python API](#-python-api) · [📚 Citation](#-citation) · [📬 Contact](#-contact)

</div>

---

Run the steps in order, every command from the repository root.

## 🔧 0. Setup

```bash
git clone https://github.com/sjyu001/latent2world.git
cd latent2world
pip install -r requirements.txt
```

## 📦 1. Datasets

```bash
# AndroidControl: TFRecords and split files
mkdir -p data/AndroidControl
gsutil -m cp "gs://gresearch/android_control/*" data/AndroidControl/

# GUI-Odyssey: splits and annotations (screenshots are fetched on demand in step 3)
huggingface-cli download OpenGVLab/GUI-Odyssey --repo-type dataset \
    --include "splits/*" "annotations/*" --local-dir data/GUIOdyssey
```

AITZ: download `android_in_the_zoo` from the [CoAT repository](https://github.com/IMNearth/CoAT) and unzip it into `data/AITZ/`.

```
data/
├── AndroidControl/               android_control-*-of-00020, splits.json, test_subsplits.json
├── AITZ/android_in_the_zoo/      train/, test/
└── GUIOdyssey/                   splits/, annotations/
```

Unpack AndroidControl into frames and per-step records (once, used by steps 2 and 3):

```bash
pip install tensorflow
python eval_offline/prepare_episodes.py androidcontrol-extract --data-root data
```

> AndroidControl element labels also need [`android_env`](https://github.com/google-deepmind/android_env), installed from source.

## 🔥 2. Training

**2.1 Training episodes**

```bash
python train/prepare_data.py episodes --bench androidcontrol --data-dir data/AndroidControl_processed \
    --splits data/AndroidControl/splits.json \
    --tfrecords "data/AndroidControl/android_control-*-of-*" --a11y-dir data/a11y_raw
python train/prepare_data.py episodes --bench aitz --data-dir data/AITZ/android_in_the_zoo
```

**2.2 Candidate pools** — the frozen agent proposes K = 3 actions per step, under ground-truth and self history

```bash
python train/prepare_data.py candidates --history gt   --episodes data/train/androidcontrol_train.jsonl \
    --elements data/train/androidcontrol_train_elements.json --out-prefix data/train/androidcontrol_gt_cands
python train/prepare_data.py candidates --history self --episodes data/train/androidcontrol_train.jsonl \
    --elements data/train/androidcontrol_train_elements.json --out-prefix data/train/androidcontrol_sh_cands
python train/prepare_data.py candidates --history gt   --episodes data/train/aitz_train.jsonl --out-prefix data/train/aitz_gt_cands
python train/prepare_data.py candidates --history self --episodes data/train/aitz_train.jsonl --out-prefix data/train/aitz_sh_cands
```

**2.3 Target latents** — frozen target encoder on every training screenshot

```bash
python train/prepare_data.py latents --data "data/train/*_train.jsonl" --out data/train/latents.pt
```

**2.4 Train**

```bash
python train/train.py --dry-run     # row counts only
python train/train.py               # writes checkpoints/latent2world
```

> **Model**: Qwen3-VL-8B + LoRA. Input = screenshot, one blank image per candidate, scoring prompt (goal, last 6 own actions, K candidates).<br>
> **h<sub>t</sub>**: last-layer hidden state at the final prompt token.<br>
> **L<sub>action</sub>** = CE over the index tokens "0".."K-1" &nbsp;(Eq. 2); candidates are permuted and the target index moves with them.<br>
> **L<sub>transition</sub>** = InfoNCE(TransitionHead(h<sub>t</sub>); positive z<sub>next</sub>; negatives z<sub>now</sub> and a FIFO bank) &nbsp;(Eq. 4)<br>
> **L** = L<sub>action</sub> + λ · L<sub>transition</sub> &nbsp;(Eq. 5). The transition head is used in training only.

<details>
<summary>🧩 <b>How one training example is built</b></summary>

- A candidate matches the ground truth and there are ≥ 2 candidates: order permuted, target = new position of the match.
- Otherwise: agent order, target = position 0 (the agent's top candidate).
- Transition loss only on steps with a next screen; the bank is updated after the loss.
- The checkpoint with the best validation accuracy is kept.
- Ablation: `python train/train.py --transition cosine --out checkpoints/cosine` (`cosine` or `none`).

</details>

## 📊 3. Offline evaluation

**3.1 Test episodes**

```bash
python eval_offline/prepare_episodes.py androidcontrol --data-root data --out-dir data/episodes
python eval_offline/prepare_episodes.py aitz           --data-root data --out-dir data/episodes
python eval_offline/prepare_episodes.py odyssey        --data-root data --out-dir data/episodes
```

**3.2 Run** — `base` = the agent alone, `latent` = agent + gate + judge (uses `checkpoints/latent2world` from step 2)

```bash
E=data/episodes
for S in base latent; do
  python eval_offline/run_offline.py --selector $S --eval $E/androidcontrol_test.jsonl --elements $E/elements.json --out runs/ac_$S
  python eval_offline/run_offline.py --selector $S --eval $E/aitz_test.jsonl           --elements $E/elements.json --out runs/aitz_$S
  python eval_offline/run_offline.py --selector $S --eval $E/odyssey_test.jsonl        --out runs/odyssey_$S
done
```

Results: `runs/<name>_summary.json` (type, grounding, step success rate, gate-open share), `runs/<name>.jsonl` (one record per step).

> **1. Propose**: the agent returns K candidates, best first, each with a confidence.<br>
> **2. Gate**: the agent's top candidate is kept if there are fewer than K candidates, the top one is terminal, exactly one reaches the threshold, or the top two are identical.<br>
> **3. Judge**: otherwise one forward pass picks the candidate.

<details>
<summary>⚙️ <b>Options</b></summary>

| | |
|---|---|
| gate threshold | `--conf-hi 1.0` (default) |
| another checkpoint | `--adapter <dir>` |
| another agent | `--proposer-url http://127.0.0.1:8300/v1 --proposer-name <model>` (any OpenAI-compatible endpoint), plus `--proposer-key-env`, `--proposer-coord norm1000\|resized\|pixel`, `--proposer-reasoning` |
| quick check | `--limit-eps 8` |

</details>

## 📱 4. Online evaluation

AndroidWorld with the M3A agent.

**4.1 AndroidWorld** — install it and create the emulator as in the [AndroidWorld README](https://github.com/google-research/android_world#installation), then start the emulator

```bash
emulator -avd AndroidWorldAvd -no-snapshot -grpc 8554
```

**4.2 Agent server** (terminal 2; any OpenAI-compatible endpoint works)

```bash
pip install vllm
vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8300 --served-model-name agent --max-model-len 16384 \
    --limit-mm-per-prompt '{"image":4}' --mm-processor-kwargs '{"max_pixels":200704}'
```

**4.3 Judge service** (terminal 3)

```bash
JUDGE_ADAPTER=checkpoints/latent2world python eval_online/judge_service.py
```

**4.4 Run** (terminal 4)

```bash
export AW_ROOT=<path to the AndroidWorld tree>
export AW_LLM_BASE_URL=http://127.0.0.1:8300/v1/chat/completions AW_LLM_MODEL=agent

PYTHONPATH=$AW_ROOT python eval_online/run_online.py --agent base   --checkpoint_dir results_online/base --perform_emulator_setup
PYTHONPATH=$AW_ROOT python eval_online/run_online.py --agent latent --checkpoint_dir results_online/latent
```

> `--perform_emulator_setup` is needed only the first time. Each run prints the success rate by difficulty and skips finished tasks when restarted.

<details>
<summary>⚙️ <b>Variables</b></summary>

| variable | default | meaning |
|---|---|---|
| `CAND_K` | 3 | number of candidates K (start the judge with `JUDGE_MAXC=K`) |
| `GATE_CONF` | 0.95 | confidence threshold of the gate |
| `JUDGE_URL` | `http://127.0.0.1:9900/score` | judge service |
| `AW_LLM_BASE_URL`, `AW_LLM_MODEL`, `AW_LLM_KEY_ENV` | required, required, unset | chat-completions URL, model name, name of the variable holding the API key |
| `AW_LLM_REASONING`, `AW_LLM_MAX_TOKENS` | unset, 2048 | reasoning effort for reasoning models, reply cap |

</details>

## 🧩 Python API

Gate and judge on one step:

```python
from PIL import Image
from latent2world.gate import gate_open
from latent2world.model import Judge

screenshot = Image.open("screenshot.png").convert("RGB")
goal = "Turn Wi-Fi off"
history = ["open Settings"]                                   # the agent's previous actions
actions = [{"action_type": "click", "x": 540, "y": 410},      # K candidates, best first
           {"action_type": "click", "x": 540, "y": 980},
           {"action_type": "scroll", "direction": "down"}]
texts = ['click "Network & internet"', 'click "Connected devices"', "scroll down"]
confidences = [0.5, 0.3, 0.2]

judge = Judge(adapter="checkpoints/latent2world")
is_open, reason = gate_open(actions, confidences, k=3, threshold=0.95)
pick = judge.pick(screenshot, goal, texts, history) if is_open else 0
print(reason, actions[pick])
```

The training-time model, continuing from the variables above:

```python
from latent2world.model import LatentWorldActionModel

model = LatentWorldActionModel.from_pretrained(lora_r=16, with_transition_head=True)
inputs = model.prepare(screenshot, goal, texts, history)
h_t, action_logits = model(inputs, num_candidates=3)      # Eq. 1, 2
z_hat = model.predict_next_latent(h_t)                    # Eq. 3, training only
```

## 📚 Citation

```bibtex
@article{yu2026latent,
  title={Latent World Action Model for GUI Agents},
  author={Yu, Seungjun and Choi, Hojun and Park, Seojeong and Shin, Jaeyo and Shim, Hyunjung},
  journal={arXiv preprint arXiv:2610.14228},
  year={2026}
}
```

## 📬 Contact

Questions and issues: [seungjunyu@kaist.ac.kr](mailto:seungjunyu@kaist.ac.kr)
