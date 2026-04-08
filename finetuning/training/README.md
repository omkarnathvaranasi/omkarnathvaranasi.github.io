# Training

Everything you need to understand about the training process before running it.

---

## How QLoRA Fine-Tuning Works (Step by Step)

```
Base Model (7B params, frozen)
    │
    ▼
4-bit Quantization (NF4)
    Weights stored as 4-bit integers
    Memory: 7B × 4 bits ÷ 8 = ~3.5 GB
    │
    ▼
LoRA Adapters Injected
    For each attention layer, add:
      W_original (frozen) + (A × B) where A: [d, r], B: [r, d], r << d
    Trainable params: ~0.5% of total (~35M out of 7B)
    │
    ▼
Training Loop (SFTTrainer)
    For each batch:
      1. Forward pass through quantized base + adapters
      2. Compute cross-entropy loss on assistant tokens only
      3. Backward pass — gradients flow only through adapters
      4. Update adapter weights with optimizer
    │
    ▼
Saved Adapter Weights (~100-300 MB)
    Can merge back into base model for faster inference
```

---

## Key Hyperparameters Explained

### Learning Rate (`1e-4` to `3e-4`)
Controls how fast the adapters update. Too high → loss spikes. Too low → slow convergence.
- Start with `2e-4` for LoRA
- Use a cosine schedule with warmup (avoids early instability)

### LoRA Rank (`r`)
Higher rank = more expressiveness but more memory and compute.
- `r=8`: Fast, less memory, good for simple tasks
- `r=16`: Our default — good balance
- `r=32`: For complex tasks with lots of data
- `r=64`: Rarely needed

### LoRA Alpha (`lora_alpha`)
Scaling factor for LoRA updates. Convention: set to `2 × r`.
- `r=16, alpha=32` → effective learning rate multiplier of 2.0

### LoRA Target Modules
Which layers to inject adapters into. For Qwen2.5:
- `q_proj, k_proj, v_proj, o_proj` — attention layers (most important)
- `gate_proj, up_proj, down_proj` — MLP layers (add for more capacity)

### Batch Size & Gradient Accumulation
Real batch size = `per_device_batch_size × gradient_accumulation_steps`
- Real batch of 32 with 4 GPU: `4 × 8 = 32`
- Real batch of 32 with 1 GPU: `1 × 32 = 32` (but 32 forward passes)

### Max Sequence Length
Longer = more context but exponentially more memory (attention is O(n²)).
- 2048 tokens covers most coding conversations
- 4096 if you have many long examples

---

## Training Loss Interpretation

```
Loss 2.5+    → Model hasn't learned the format yet (normal in first epoch)
Loss 1.5-2.0 → Model is learning the format
Loss 1.0-1.5 → Model is learning the content
Loss 0.5-1.0 → Good generalization (for SFT)
Loss < 0.3   → Likely overfitting — the model is memorizing training data
```

Watch both **training loss** and **eval loss**. If training loss keeps dropping
but eval loss starts rising, you're overfitting. Stop training.

---

## The SFT Objective (What We're Optimizing)

We compute cross-entropy loss only on **assistant tokens** (not user/system tokens).
This is called "completion-only training" and is the standard approach.

Why? We only want the model to learn HOW TO RESPOND, not to predict what the user
said. The TRL library's `DataCollatorForCompletionOnlyLM` handles this automatically.

---

## Files

- `config.yaml` — All hyperparameters in one place
- `finetune.py` — Main training script

---

## Common Issues

| Issue | Cause | Fix |
|---|---|---|
| CUDA OOM | Batch size too large | Reduce `per_device_batch_size`, enable gradient checkpointing |
| Loss NaN | Learning rate too high | Reduce lr by 10x |
| Loss not decreasing | LR too low, or data issues | Increase lr, check data format |
| Slow training | Not using Unsloth | Install Unsloth, enable Flash Attention |
| Poor generation | Overfitting or underfitting | Adjust epochs, check eval loss |
