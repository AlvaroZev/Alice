# Alice

Reaching AGI by using external services to mimic a body.

A general intelligence needs a world that pushes back. Animals get that world from a body: eyes, hands, pain, habit, and a life that continues after one thought ends. Alice gets it from services. Search, files, browsers, calendars, devices, and other models stand in for senses and limbs. A small local model stays the nervous system. It remembers, takes correction, and grows a skill only when that skill still holds. The body can be swapped. The mind stays.

This repository is that nervous system, running on one machine.

## Mind and body

The mind is local and small on purpose.

| Piece | Role |
| --- | --- |
| Frozen base model | `Qwen/Qwen2.5-3B-Instruct`, loaded in 4-bit on the GPU. Weights are never rewritten. |
| LoRA adapters | Small, versioned skills. A new adapter is kept only when a fixed eval suite still passes. |
| Memory | Episodic, semantic, and procedural notes in SQLite, retrieved into the prompt. Retrieval does not change weights. |
| Conversations and feedback | What was said, what was corrected, and which corrections are allowed to become training examples. |
| Local API | The spinal cord. Anything that can speak an OpenAI-shaped chat request can attach. |

The body is everything outside those weights. A service that can call `POST /chat/completions`, write a memory, or send feedback is already a limb: it brings a situation in and carries an answer back out. A browser, a repo, a calendar, a second model, or a device driver can sit on that same socket. The mind does not have to contain the world. It has to stay in contact with services that do.

That split is the path. Scale the body by adding services. Scale the mind by keeping what those services teach, in memory first and in an adapter only after evaluation.

## What the process does

`main.py` serves a FastAPI app on `127.0.0.1:8765`. There is no network login. Binding to anything other than loopback logs a warning and still serves the same unauthenticated API.

A chat turn:

1. Stores the user message.
2. Writes a memory only when the text is an explicit request (`remember that ...`) or a standing preference (`I prefer ...`, `always respond ...`, `from now on ...`). Ordinary chat is not treated as fact.
3. Retrieves up to four memories above the similarity threshold and places them in the prompt as context.
4. Generates with the frozen base plus the active adapter.
5. Returns an OpenAI-style chat completion, plus `conversation_id`, `message_id`, the adapter version, and the memories used.

Feedback (`positive`, `negative`, `correction`) can approve a turn for training. Positive feedback and corrections are approved by default. A correction must include a replacement answer. Approved examples wait in the database. Training does not start by itself (`auto_train` is false). It starts from `POST /training/start` once 20 approved examples are waiting, or immediately when `force` is true.

A training cycle mixes new examples with older ones, runs QLoRA, scores the candidate against `data/datasets/fixtures/eval_suite.json`, and activates the adapter only if preference holds and regression stays inside the allowed drop. A rejected adapter stays on disk and does not become active. `POST /adapters/rollback` restores the previous active version.

Training and generation share one GPU. While a run is in progress, chat returns busy. The scheduler refuses to train on CPU.

## Run

Python 3.11, an NVIDIA GPU, and a CUDA build of PyTorch. The audited machine is a Windows laptop with an RTX 4060 Laptop (8 GB). Training expects at least 4500 MB free VRAM and keeps the GPU for several minutes on a 55 W power limit.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe main.py
```

`scripts/check_env.py` exits if CUDA is missing. Copy `.env.example` to `.env` only to override the host or port. The public base model does not need a Hugging Face token.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Proof scripts, each one a single check: `scripts/prove_inference.py`, `scripts/prove_lora.py`, `scripts/prove_behavior.py`, `scripts/prove_persistence.py`, `scripts/prove_rollback.py`.

## API

Chat follows the OpenAI chat-completion shape. Destructive operations require the header `X-Local-Confirm: yes`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Process, model, adapter, GPU mode, pending examples |
| `GET` | `/system/hardware` | Local CPU, GPU, disk, and memory probe |
| `GET` | `/model/status` | Whether the base model is loaded, and on which adapter |
| `POST` | `/chat/completions` | One turn. Optional `conversation_id` continues a session |
| `POST` | `/chat/feedback` | Score or correct a turn, and optionally approve it for training |
| `GET` | `/memory` | List memories. Filter with `category` and `status` |
| `POST` | `/memory` | Add episodic, semantic, or procedural memory |
| `DELETE` | `/memory/{id}` | Delete one memory. Requires the confirm header |
| `GET` | `/training/status` | Pending examples, threshold, and the latest run |
| `POST` | `/training/start` | Start a background QLoRA cycle. Requires the confirm header |
| `POST` | `/training/stop` | Ask the running cycle to stop. Requires the confirm header |
| `GET` | `/adapters` | Version list |
| `GET` | `/adapters/active` | Active adapter and its metadata |
| `POST` | `/adapters/{version}/activate` | Make a stored adapter active. Requires the confirm header |
| `POST` | `/adapters/rollback` | Restore the previous adapter. Requires the confirm header |

```powershell
curl http://127.0.0.1:8765/health

curl http://127.0.0.1:8765/chat/completions `
  -H "Content-Type: application/json" `
  -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Remember that the call sign is Alice.\"}]}"
```

Send the `conversation_id` and `message_id` from that response back as feedback. When pending examples reach the threshold, start training:

```powershell
curl -X POST http://127.0.0.1:8765/training/start `
  -H "Content-Type: application/json" `
  -H "X-Local-Confirm: yes" `
  -d "{\"force\":false}"
```

## Layout

```
app/api            HTTP surface other services attach to
app/core           config, database, logging, training controller
app/conversations  sessions, explicit memory capture, feedback
app/memory         embeddings and the three memory kinds
app/inference      frozen-base generation and the GPU lock
app/training       dataset build and QLoRA
app/adapters       versioned adapters, activation, rollback
app/evaluation     acceptance against the fixed suite
app/hardware       local machine probe
config/            model, system, and training settings
data/              SQLite database and dataset fixtures (created at runtime)
models/adapters/   adapter versions (created by training, not committed)
scripts/           environment check and proof runs
```

Base weights stay in the Hugging Face cache. `models/adapters/base/` is only a marker so those weights are never written next to adapters.

## What stays off this repo

The virtualenv, Hugging Face cache, adapter weights, conversation database, logs, and dataset runs are local. They are the life of one body, and they belong on the machine that lived them.
