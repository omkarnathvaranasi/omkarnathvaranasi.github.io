# Fine-Tuning an Agent AI Model — Learning Project

A hands-on guide to fine-tuning an open-source LLM into a **tool-using coding assistant agent**.

---

## What You Will Learn

1. How to choose a model and fine-tuning strategy
2. How to prepare training and evaluation datasets for agent/tool-use tasks
3. How to run QLoRA fine-tuning efficiently on a single GPU
4. How to evaluate your fine-tuned model
5. How to serve the model locally for inference

---

## The Use Case: Tool-Using Coding Assistant

We fine-tune the model to act as a coding assistant that can:
- **Call tools**: search docs, run code, read files
- **Follow a structured thought process**: think → call tool → observe → answer
- **Refuse gracefully** when it doesn't know something

This is the foundation of every agent AI system. Master this and you understand how ChatGPT plugins, Claude tools, and LangChain agents work under the hood.

---

## Model Choice: Qwen2.5-7B-Instruct

| Property | Detail |
|---|---|
| Parameters | 7 billion |
| License | Apache 2.0 (free for commercial use) |
| VRAM needed (QLoRA) | ~8 GB (fits on RTX 3080 / T4 / A10G) |
| Why this model | Best open-source model for tool-use/function-calling as of 2025 |
| HuggingFace | `Qwen/Qwen2.5-7B-Instruct` |

**Alternatives:**
- `meta-llama/Llama-3.1-8B-Instruct` — great general model, slightly weaker at tool use
- `mistralai/Mistral-7B-Instruct-v0.3` — fast, good at instruction following
- `Qwen/Qwen2.5-3B-Instruct` — if you only have 4 GB VRAM

---

## Fine-Tuning Strategy: QLoRA

```
Full Fine-Tuning:  update all 7B parameters  → needs 80GB+ VRAM
LoRA:              update ~50M adapter params → needs ~24GB VRAM
QLoRA:             LoRA + 4-bit quantization  → needs ~8GB VRAM  ✓ We use this
```

### How QLoRA Works

1. **Quantize** the base model to 4-bit (NF4 format) — reduces memory by ~4x
2. **Freeze** all original weights — they are never updated
3. **Inject LoRA adapters** into attention layers — small low-rank matrices
4. **Train only the adapters** — ~0.5% of total parameters
5. **Merge adapters** back at inference time (optional)

The math: if a weight matrix W has shape (d, k), LoRA adds two small matrices A (d×r) and B (r×k) where r << d. Only A and B are trained.

---

## Project Structure

```
finetuning/
├── README.md                    ← You are here
├── setup/
│   ├── requirements.txt         ← Python dependencies
│   └── install.sh               ← One-command setup script
├── data/
│   ├── README.md                ← Dataset format explained
│   ├── prepare_dataset.py       ← Build train/eval splits from raw data
│   ├── sample_train.jsonl       ← 20 training examples
│   └── sample_eval.jsonl        ← 5 evaluation examples
├── training/
│   ├── README.md                ← Training concepts explained
│   ├── config.yaml              ← All hyperparameters in one place
│   └── finetune.py              ← Main training script (Unsloth + TRL)
├── evaluation/
│   ├── README.md                ← How to evaluate agents
│   └── evaluate.py              ← Runs model on eval set, reports metrics
└── inference/
    ├── README.md                ← Serving options explained
    └── serve.py                 ← Local inference server (FastAPI)
```

---

## Quick Start

```bash
# 1. Install dependencies (needs Python 3.10+, CUDA 12+)
cd finetuning/setup
bash install.sh

# 2. Prepare the dataset
cd ../data
python prepare_dataset.py

# 3. Run fine-tuning (~2-4 hours on a single T4 GPU)
cd ../training
python finetune.py

# 4. Evaluate the model
cd ../evaluation
python evaluate.py --model_path ../training/outputs/final

# 5. Serve locally
cd ../inference
python serve.py --model_path ../training/outputs/final
```

---

## Hardware Requirements

| GPU | VRAM | Batch Size | Training Time (est.) |
|---|---|---|---|
| RTX 3080 / 3090 | 10–24 GB | 2–8 | 1–2 hours |
| T4 (Google Colab) | 16 GB | 2 | 2–4 hours |
| A10G (AWS/Modal) | 24 GB | 8 | 1 hour |
| A100 (AWS/Modal) | 40–80 GB | 16+ | 30 min |
| CPU only | — | — | Not recommended |

**Free GPU options:**
- Google Colab (T4, 15 GB free tier)
- Kaggle Notebooks (T4 x2, 30h/week free)
- Modal.com (free credits)
- Vast.ai (cheap spot GPUs)

---

## Learning Path

Start here and work through in order:

1. `data/README.md` — understand the dataset format first
2. `data/prepare_dataset.py` — see how raw data becomes training examples
3. `training/README.md` — understand LoRA and the training loop
4. `training/finetune.py` — run the actual training
5. `evaluation/README.md` — understand how to measure agent quality
6. `evaluation/evaluate.py` — run evaluation
7. `inference/README.md` — understand deployment options
8. `inference/serve.py` — serve your model

---

## Key Concepts Glossary

| Term | Meaning |
|---|---|
| **SFT** | Supervised Fine-Tuning — train on (input, output) pairs |
| **LoRA** | Low-Rank Adaptation — train small adapter matrices, not full weights |
| **QLoRA** | Quantized LoRA — LoRA on a 4-bit quantized base model |
| **PEFT** | Parameter-Efficient Fine-Tuning — umbrella term for LoRA and similar |
| **TRL** | Transformer Reinforcement Learning — HuggingFace library for fine-tuning |
| **Unsloth** | Library that makes QLoRA 2x faster with less memory |
| **Tool use** | Model outputs a structured JSON function call instead of plain text |
| **ReAct** | Reasoning + Acting — the most common agent prompting pattern |
| **JSONL** | JSON Lines format — one JSON object per line, used for datasets |
| **Adapter** | Small trainable module inserted into frozen base model |
| **Merge** | Combining adapter weights back into base model for faster inference |
