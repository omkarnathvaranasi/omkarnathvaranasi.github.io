"""
finetune.py — QLoRA fine-tuning with Unsloth + TRL SFTTrainer

This script:
1. Loads the base model in 4-bit quantization (QLoRA)
2. Attaches LoRA adapters to attention and MLP layers
3. Loads the processed dataset from disk
4. Runs supervised fine-tuning (SFT) using TRL's SFTTrainer
5. Saves the adapter weights and optionally merges them into the base model

Usage:
    python finetune.py                       # use config.yaml defaults
    python finetune.py --config config.yaml  # explicit config path
    python finetune.py --merge               # merge adapters into base model after training

Requirements:
    Unsloth must be installed (see setup/install.sh)
    Processed dataset must exist (run data/prepare_dataset.py first)
"""

import os
import argparse
from pathlib import Path

import yaml
import torch
from datasets import load_from_disk
from rich.console import Console
from rich.panel import Panel

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model_and_tokenizer(cfg: dict):
    """
    Load the base model + tokenizer using Unsloth.

    Unsloth's FastLanguageModel:
    - Automatically applies 4-bit quantization (NF4)
    - Uses FlashAttention-2 for faster attention computation
    - Applies kernel fusion for faster forward/backward passes
    - Requires ~2x less memory than vanilla transformers + bitsandbytes
    """
    model_cfg = cfg["model"]

    console.print(f"\n[bold]Loading base model:[/bold] {model_cfg['name']}")
    console.print("This downloads ~4GB of model weights on first run...")

    # Try Unsloth first (faster), fall back to standard HuggingFace
    try:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_cfg["name"],
            max_seq_length=model_cfg["max_seq_length"],
            load_in_4bit=model_cfg["load_in_4bit"],
            dtype=None,  # auto-detect bfloat16/float16 based on GPU
        )
        console.print("[green]✓ Loaded with Unsloth (fast mode)[/green]")
        use_unsloth = True

    except ImportError:
        console.print("[yellow]Unsloth not found. Using standard transformers (slower).[/yellow]")
        console.print("[yellow]Install Unsloth for 2x faster training: see setup/install.sh[/yellow]")

        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quant_config = None
        if model_cfg["load_in_4bit"]:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,  # nested quantization saves ~0.4 bits/param
            )

        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["name"],
            quantization_config=quant_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
        use_unsloth = False

    # Ensure padding token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Right-padding is important for batch processing
    tokenizer.padding_side = "right"

    return model, tokenizer, use_unsloth


# ─────────────────────────────────────────────────────────────────────────────
# LoRA adapter injection
# ─────────────────────────────────────────────────────────────────────────────

def apply_lora(model, cfg: dict, use_unsloth: bool):
    """
    Inject LoRA adapters into the model.

    LoRA works by adding two small matrices A and B alongside each frozen
    weight matrix W. During the forward pass: output = W·x + (B·A)·x·(alpha/r)
    Only A and B are updated during training.
    """
    lora_cfg = cfg["lora"]

    console.print(f"\n[bold]Applying LoRA adapters[/bold]")
    console.print(f"  Rank (r):    {lora_cfg['r']}")
    console.print(f"  Alpha:       {lora_cfg['lora_alpha']}")
    console.print(f"  Target mods: {lora_cfg['target_modules']}")

    if use_unsloth:
        from unsloth import FastLanguageModel
        model = FastLanguageModel.get_peft_model(
            model,
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["lora_alpha"],
            lora_dropout=lora_cfg["lora_dropout"],
            target_modules=lora_cfg["target_modules"],
            bias=lora_cfg["bias"],
            use_gradient_checkpointing="unsloth",  # Unsloth's optimized checkpointing
            random_state=42,
        )
    else:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        # Prepare model for k-bit training (enables gradient computation on quantized model)
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
        )

        peft_config = LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["lora_alpha"],
            lora_dropout=lora_cfg["lora_dropout"],
            target_modules=lora_cfg["target_modules"],
            bias=lora_cfg["bias"],
            task_type=lora_cfg["task_type"],
        )
        model = get_peft_model(model, peft_config)

    # Print parameter count
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    console.print(
        f"  Trainable params: {trainable:,} / {total:,} "
        f"({100 * trainable / total:.2f}%)"
    )

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(model, tokenizer, cfg: dict):
    """
    Run supervised fine-tuning using TRL's SFTTrainer.

    SFTTrainer is a wrapper around HuggingFace Trainer that:
    - Handles formatting of the dataset
    - Applies completion-only training (loss on assistant tokens only)
    - Packs short examples together to maximize GPU utilization
    """
    from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
    from transformers import TrainingArguments

    train_cfg = cfg["training"]
    eval_cfg = cfg["eval"]
    logging_cfg = cfg["logging"]
    data_cfg = cfg["data"]

    # ── Load processed dataset ───────────────────────────────────────────────
    console.print(f"\n[bold]Loading dataset...[/bold]")
    train_dataset = load_from_disk(data_cfg["train_dataset_path"])
    eval_dataset = load_from_disk(data_cfg["eval_dataset_path"])
    console.print(f"  Train: {len(train_dataset)} examples")
    console.print(f"  Eval:  {len(eval_dataset)} examples")

    # ── Completion-only data collator ────────────────────────────────────────
    # This ensures loss is computed ONLY on assistant responses, not on
    # the user/system prompts. This is critical for correct SFT training.
    #
    # The collator identifies assistant tokens by looking for the
    # response template string in each example.
    response_template = "<|im_start|>assistant"  # Qwen2.5 chat format
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
        mlm=False,  # we're doing CLM, not masked LM
    )

    # ── Training arguments ───────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        optim=train_cfg["optim"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        max_grad_norm=train_cfg["max_grad_norm"],
        fp16=train_cfg["fp16"],
        bf16=train_cfg["bf16"],
        evaluation_strategy=eval_cfg["eval_strategy"],
        eval_steps=eval_cfg["eval_steps"],
        save_strategy=eval_cfg["save_strategy"],
        save_steps=eval_cfg["save_steps"],
        save_total_limit=eval_cfg["save_total_limit"],
        load_best_model_at_end=eval_cfg["load_best_model_at_end"],
        metric_for_best_model=eval_cfg["metric_for_best_model"],
        greater_is_better=eval_cfg["greater_is_better"],
        logging_steps=logging_cfg["logging_steps"],
        report_to=logging_cfg["report_to"],
        # Always log to console
        logging_dir=f"{train_cfg['output_dir']}/logs",
        run_name="agent-finetune",
    )

    # ── SFTTrainer ───────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        dataset_text_field=data_cfg["dataset_text_field"],
        max_seq_length=cfg["model"]["max_seq_length"],
        # packing=True would concatenate short examples to fill context window
        # Set to True for large datasets, False for small datasets to avoid mixing
        packing=False,
    )

    # ── Run training ─────────────────────────────────────────────────────────
    console.print(Panel(
        "[bold green]Starting training...[/bold green]\n"
        f"Epochs: {train_cfg['num_train_epochs']}\n"
        f"Effective batch size: "
        f"{train_cfg['per_device_train_batch_size'] * train_cfg['gradient_accumulation_steps']}\n"
        "Watch training/eval loss in the output below.",
        title="Training",
    ))

    trainer_stats = trainer.train()

    console.print(f"\n[bold green]✓ Training complete![/bold green]")
    console.print(f"  Total steps: {trainer_stats.global_step}")
    console.print(f"  Training time: {trainer_stats.metrics.get('train_runtime', 0):.1f}s")
    console.print(f"  Final train loss: {trainer_stats.metrics.get('train_loss', 0):.4f}")

    return trainer


# ─────────────────────────────────────────────────────────────────────────────
# Saving
# ─────────────────────────────────────────────────────────────────────────────

def save_model(model, tokenizer, output_dir: str, merge: bool = False):
    """
    Save the trained model.

    Two options:
    1. Save adapters only (~100-300MB): Fast, load base model + adapters at inference
    2. Merge + save full model (~14GB): Slower save, faster inference (no adapter overhead)
    """
    final_dir = Path(output_dir) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    if merge:
        console.print(f"\n[bold]Merging adapters into base model...[/bold]")
        console.print("This produces a standalone model (~14GB) with no adapter overhead.")

        try:
            # Unsloth merge path
            model.save_pretrained_merged(
                str(final_dir),
                tokenizer,
                save_method="merged_16bit",  # save in float16 for efficiency
            )
        except AttributeError:
            # Standard PEFT merge path
            merged_model = model.merge_and_unload()
            merged_model.save_pretrained(str(final_dir))
            tokenizer.save_pretrained(str(final_dir))

        console.print(f"[green]✓ Merged model saved to {final_dir}[/green]")
    else:
        console.print(f"\n[bold]Saving adapter weights...[/bold]")
        console.print("Adapters only. Load with: model.load_adapter(path)")
        model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        console.print(f"[green]✓ Adapters saved to {final_dir}[/green]")

    console.print("\nNext steps:")
    console.print("  Evaluate: cd ../evaluation && python evaluate.py")
    console.print("  Serve:    cd ../inference && python serve.py")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    # Print GPU info
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        console.print(f"[bold]GPU:[/bold] {gpu_name} ({vram_gb:.1f} GB VRAM)")
    else:
        console.print("[red]WARNING: No GPU detected. Training on CPU will be very slow.[/red]")
        console.print("Consider using Google Colab (free T4 GPU) or Kaggle Notebooks.")

    # Load config
    cfg = load_config(args.config)

    # Load model + tokenizer
    model, tokenizer, use_unsloth = load_model_and_tokenizer(cfg)

    # Apply LoRA adapters
    model = apply_lora(model, cfg, use_unsloth)

    # Train
    trainer = train(model, tokenizer, cfg)

    # Save
    save_model(
        trainer.model,
        tokenizer,
        cfg["training"]["output_dir"],
        merge=args.merge,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning script")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge adapters into base model after training (produces standalone model)",
    )
    args = parser.parse_args()
    main(args)
