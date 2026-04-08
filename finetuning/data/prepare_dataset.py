"""
prepare_dataset.py — Transform raw JSONL data into a fine-tuning ready dataset.

What this script does:
1. Loads raw conversations from JSONL files
2. Applies the model's chat template (converts messages to a single string)
3. Filters out examples that are too long
4. Creates train/eval splits
5. Saves the processed dataset to disk

Run:
    python prepare_dataset.py
    python prepare_dataset.py --train_file my_data.jsonl --max_length 2048
"""

import json
import argparse
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer
from rich.console import Console
from rich.table import Table

console = Console()

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"  # must match the training model
MAX_LENGTH = 2048        # examples longer than this are filtered out
EVAL_FRACTION = 0.1      # hold out 10% for evaluation if no eval file provided

# Tool definitions — injected into the system prompt
TOOLS = [
    {
        "name": "search_docs",
        "description": "Search official Python/library documentation",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "run_code",
        "description": "Execute a Python code snippet and return stdout/stderr",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to run"},
                "timeout": {
                    "type": "integer",
                    "description": "Max seconds to run",
                    "default": 10,
                },
            },
            "required": ["code"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the contents of a file from the user's project",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path"},
            },
            "required": ["path"],
        },
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list[dict]:
    """Load all JSON objects from a JSONL file."""
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as e:
                console.print(f"[red]Line {line_num}: invalid JSON — {e}[/red]")
    return examples


# ─────────────────────────────────────────────────────────────────────────────
# Formatting
# ─────────────────────────────────────────────────────────────────────────────

def format_example(example: dict, tokenizer) -> dict | None:
    """
    Convert a raw example dict into the format needed for SFT training.

    The SFTTrainer expects a 'text' field containing the full conversation
    formatted with the model's chat template.

    The chat template handles:
    - Adding special tokens (BOS, EOS)
    - Formatting each message role correctly
    - Adding generation prompts

    Returns None if the example is malformed.
    """
    messages = example.get("messages")
    if not messages or not isinstance(messages, list):
        return None

    # Apply the model's chat template
    # This converts the messages list into a single string like:
    # <|im_start|>system\nYou are...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n...
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,         # return string, not token IDs
            add_generation_prompt=False,  # don't add the final assistant prompt
        )
    except Exception as e:
        console.print(f"[yellow]Skipping example: chat template error — {e}[/yellow]")
        return None

    return {
        "text": text,
        "messages": messages,
        # preserve metadata if present
        "category": example.get("category", "unknown"),
        "expected_tool_calls": example.get("expected_tool_calls", -1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Filtering
# ─────────────────────────────────────────────────────────────────────────────

def filter_by_length(examples: list[dict], tokenizer, max_length: int) -> list[dict]:
    """
    Remove examples that are longer than max_length tokens.

    Long examples cause:
    - OOM errors during training
    - Slower training
    - Gradient issues with very long sequences
    """
    filtered = []
    too_long = 0

    for ex in examples:
        token_count = len(tokenizer.encode(ex["text"]))
        if token_count <= max_length:
            filtered.append({**ex, "token_count": token_count})
        else:
            too_long += 1

    if too_long:
        console.print(
            f"[yellow]Filtered out {too_long} examples exceeding {max_length} tokens[/yellow]"
        )
    return filtered


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────

def print_dataset_stats(examples: list[dict], label: str):
    """Print a summary of the dataset."""
    if not examples:
        console.print(f"[red]{label}: empty dataset[/red]")
        return

    token_counts = [ex.get("token_count", 0) for ex in examples]
    categories = {}
    for ex in examples:
        cat = ex.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

    table = Table(title=f"{label} Dataset Stats")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total examples", str(len(examples)))
    table.add_row("Min tokens", str(min(token_counts)) if token_counts else "—")
    table.add_row("Max tokens", str(max(token_counts)) if token_counts else "—")
    table.add_row(
        "Avg tokens",
        f"{sum(token_counts) / len(token_counts):.0f}" if token_counts else "—",
    )
    for cat, count in sorted(categories.items()):
        table.add_row(f"  [{cat}]", str(count))

    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load tokenizer ────────────────────────────────────────────────────
    console.print(f"\n[bold]Loading tokenizer:[/bold] {args.model_name}")
    console.print("(First run will download ~500MB of tokenizer files)")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # ── 2. Load raw data ─────────────────────────────────────────────────────
    console.print(f"\n[bold]Loading training data:[/bold] {args.train_file}")
    raw_train = load_jsonl(args.train_file)
    console.print(f"Loaded {len(raw_train)} raw training examples")

    raw_eval = []
    if args.eval_file:
        console.print(f"[bold]Loading eval data:[/bold] {args.eval_file}")
        raw_eval = load_jsonl(args.eval_file)
        console.print(f"Loaded {len(raw_eval)} raw eval examples")

    # ── 3. Format with chat template ─────────────────────────────────────────
    console.print("\n[bold]Applying chat template...[/bold]")
    formatted_train = [
        fmt
        for ex in raw_train
        if (fmt := format_example(ex, tokenizer)) is not None
    ]
    formatted_eval = [
        fmt
        for ex in raw_eval
        if (fmt := format_example(ex, tokenizer)) is not None
    ]

    # ── 4. Filter by length ──────────────────────────────────────────────────
    console.print(f"\n[bold]Filtering examples longer than {args.max_length} tokens...[/bold]")
    train_examples = filter_by_length(formatted_train, tokenizer, args.max_length)

    if formatted_eval:
        eval_examples = filter_by_length(formatted_eval, tokenizer, args.max_length)
    else:
        # Auto-split: hold out EVAL_FRACTION of train for eval
        split_idx = max(1, int(len(train_examples) * (1 - EVAL_FRACTION)))
        eval_examples = train_examples[split_idx:]
        train_examples = train_examples[:split_idx]
        console.print(
            f"[yellow]No eval file provided. Auto-split: "
            f"{len(train_examples)} train / {len(eval_examples)} eval[/yellow]"
        )

    # ── 5. Print statistics ──────────────────────────────────────────────────
    console.print()
    print_dataset_stats(train_examples, "Train")
    print_dataset_stats(eval_examples, "Eval")

    # ── 6. Save to disk ──────────────────────────────────────────────────────
    console.print(f"\n[bold]Saving to:[/bold] {output_dir}")

    train_dataset = Dataset.from_list(train_examples)
    eval_dataset = Dataset.from_list(eval_examples)

    train_dataset.save_to_disk(str(output_dir / "train"))
    eval_dataset.save_to_disk(str(output_dir / "eval"))

    # Also save as JSONL for easy inspection
    with open(output_dir / "train_processed.jsonl", "w") as f:
        for ex in train_examples:
            f.write(json.dumps({"text": ex["text"], "category": ex["category"]}) + "\n")

    console.print("\n[bold green]✓ Dataset preparation complete![/bold green]")
    console.print(f"  Train: {len(train_examples)} examples → {output_dir}/train")
    console.print(f"  Eval:  {len(eval_examples)} examples → {output_dir}/eval")
    console.print("\nNext step: cd ../training && python finetune.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare fine-tuning dataset")
    parser.add_argument("--train_file", default="sample_train.jsonl")
    parser.add_argument("--eval_file", default="sample_eval.jsonl")
    parser.add_argument("--model_name", default=DEFAULT_MODEL)
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH)
    parser.add_argument("--output_dir", default="processed")
    args = parser.parse_args()
    main(args)
