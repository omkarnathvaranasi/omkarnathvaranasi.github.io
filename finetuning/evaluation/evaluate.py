"""
evaluate.py — Evaluate a fine-tuned model on the held-out eval set.

Computes:
  - Tool call accuracy (precision, recall, F1)
  - Tool format compliance (valid JSON, correct schema)
  - ROUGE scores (text quality)
  - Per-category breakdown

Usage:
    python evaluate.py --model_path ../training/outputs/final
    python evaluate.py --model_path ../training/outputs/final --base_model_compare
    python evaluate.py --model_path Qwen/Qwen2.5-7B-Instruct  # evaluate base model
"""

import re
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from rouge_score import rouge_scorer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    question: str
    reference_answer: str
    generated_answer: str
    expected_tool_calls: int
    actual_tool_calls: int
    tool_calls_match: bool
    format_valid: bool
    rouge_l: float
    category: str = "unknown"
    error: str = ""


@dataclass
class AggregateMetrics:
    total: int = 0
    tool_precision: float = 0.0
    tool_recall: float = 0.0
    tool_f1: float = 0.0
    format_compliance: float = 0.0
    rouge_l_mean: float = 0.0
    per_category: dict = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(model_path: str, base_model_name: str | None = None):
    """
    Load a model for evaluation.

    If model_path contains adapter weights (has adapter_config.json),
    loads base_model_name + adapters.
    Otherwise, loads model_path directly.
    """
    adapter_config = Path(model_path) / "adapter_config.json"

    if adapter_config.exists():
        # This is an adapter-only save — need to load base model + adapters
        console.print(f"[bold]Loading base model:[/bold] {base_model_name}")
        console.print(f"[bold]Loading adapters from:[/bold] {model_path}")

        from peft import PeftModel

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=quant_config,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base, model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    else:
        # Full model or base model
        console.print(f"[bold]Loading model:[/bold] {model_path}")
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quant_config,
            device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)

    model.eval()
    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# Generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_response(
    model,
    tokenizer,
    messages: list[dict],
    max_new_tokens: int = 512,
) -> str:
    """
    Generate a response from the model given a conversation history.

    We use greedy decoding for evaluation (temperature=0, no sampling)
    so results are deterministic and reproducible.
    """
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # add the <|im_start|>assistant prompt
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,       # greedy decoding — deterministic
            temperature=1.0,       # ignored when do_sample=False
            repetition_penalty=1.1, # slightly penalize repetition
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens (not the input)
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

TOOL_CALL_PATTERN = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL
)

REQUIRED_TOOL_FIELDS = {"name", "arguments"}
VALID_TOOL_NAMES = {"search_docs", "run_code", "read_file"}


def extract_tool_calls(text: str) -> list[dict]:
    """Extract all tool calls from generated text."""
    calls = []
    for match in TOOL_CALL_PATTERN.finditer(text):
        try:
            call = json.loads(match.group(1))
            calls.append(call)
        except json.JSONDecodeError:
            pass
    return calls


def is_tool_call_valid(call: dict) -> bool:
    """Check if a tool call matches our expected schema."""
    # Must have required fields
    if not REQUIRED_TOOL_FIELDS.issubset(call.keys()):
        return False
    # Tool name must be one of our defined tools
    if call.get("name") not in VALID_TOOL_NAMES:
        return False
    # Arguments must be a dict
    if not isinstance(call.get("arguments"), dict):
        return False
    return True


def compute_tool_metrics(
    generated: str,
    expected_tool_calls: int,
) -> tuple[int, bool, bool]:
    """
    Returns:
        actual_tool_calls: number of tool calls found in generated text
        tool_calls_match: True if actual count == expected count
        format_valid: True if all tool calls are schema-valid
    """
    calls = extract_tool_calls(generated)
    actual_count = len(calls)
    count_match = actual_count == expected_tool_calls
    format_valid = all(is_tool_call_valid(c) for c in calls) if calls else (expected_tool_calls == 0)
    return actual_count, count_match, format_valid


def compute_rouge(generated: str, reference: str) -> float:
    """Compute ROUGE-L score between generated and reference text."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(reference, generated)
    return scores["rougeL"].fmeasure


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_example(model, tokenizer, example: dict) -> EvalResult:
    """Run evaluation on a single example."""
    messages = example["messages"]

    # Extract the last user message (the question) and last assistant message (reference)
    user_messages = [m for m in messages if m["role"] == "user"]
    assistant_messages = [m for m in messages if m["role"] == "assistant"]

    if not user_messages or not assistant_messages:
        return EvalResult(
            question="",
            reference_answer="",
            generated_answer="",
            expected_tool_calls=0,
            actual_tool_calls=0,
            tool_calls_match=False,
            format_valid=False,
            rouge_l=0.0,
            error="Malformed example",
        )

    question = user_messages[-1]["content"]
    reference = assistant_messages[-1]["content"]
    expected_tools = example.get("expected_tool_calls", -1)

    # Feed only user/system messages (not the reference assistant response)
    # to get the model's own generation
    eval_messages = [m for m in messages if m["role"] in ("system", "user")]

    try:
        generated = generate_response(model, tokenizer, eval_messages)
    except Exception as e:
        return EvalResult(
            question=question,
            reference_answer=reference,
            generated_answer="",
            expected_tool_calls=expected_tools,
            actual_tool_calls=0,
            tool_calls_match=False,
            format_valid=False,
            rouge_l=0.0,
            category=example.get("category", "unknown"),
            error=str(e),
        )

    actual_tools, count_match, format_valid = compute_tool_metrics(generated, expected_tools)
    rouge_l = compute_rouge(generated, reference)

    return EvalResult(
        question=question,
        reference_answer=reference,
        generated_answer=generated,
        expected_tool_calls=expected_tools,
        actual_tool_calls=actual_tools,
        tool_calls_match=count_match,
        format_valid=format_valid,
        rouge_l=rouge_l,
        category=example.get("category", "unknown"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation & Reporting
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_results(results: list[EvalResult]) -> AggregateMetrics:
    """Compute aggregate metrics from individual results."""
    valid_results = [r for r in results if not r.error]
    if not valid_results:
        return AggregateMetrics()

    # Tool precision/recall
    # Precision: of the tool calls made, how many were correct (matched expected count)
    # Recall: of the expected tool calls, how many were made
    tp = sum(1 for r in valid_results if r.tool_calls_match and r.expected_tool_calls > 0)
    fp = sum(1 for r in valid_results if not r.tool_calls_match and r.actual_tool_calls > 0)
    fn = sum(1 for r in valid_results if r.expected_tool_calls > 0 and r.actual_tool_calls == 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    format_compliance = sum(1 for r in valid_results if r.format_valid) / len(valid_results)
    rouge_l_mean = sum(r.rouge_l for r in valid_results) / len(valid_results)

    # Per-category breakdown
    categories = {}
    for r in valid_results:
        cat = r.category
        if cat not in categories:
            categories[cat] = {"count": 0, "format_valid": 0, "rouge_l_sum": 0.0}
        categories[cat]["count"] += 1
        categories[cat]["format_valid"] += int(r.format_valid)
        categories[cat]["rouge_l_sum"] += r.rouge_l

    return AggregateMetrics(
        total=len(valid_results),
        tool_precision=precision,
        tool_recall=recall,
        tool_f1=f1,
        format_compliance=format_compliance,
        rouge_l_mean=rouge_l_mean,
        per_category=categories,
    )


def print_results(metrics: AggregateMetrics, results: list[EvalResult], verbose: bool):
    """Print evaluation results to console."""
    # Summary table
    table = Table(title="Evaluation Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", style="green")
    table.add_column("Interpretation", style="dim")

    table.add_row("Total examples", str(metrics.total), "")
    table.add_row(
        "Tool Precision",
        f"{metrics.tool_precision:.3f}",
        "Of tool calls made, how many were appropriate",
    )
    table.add_row(
        "Tool Recall",
        f"{metrics.tool_recall:.3f}",
        "Of needed tool calls, how many were made",
    )
    table.add_row(
        "Tool F1",
        f"{metrics.tool_f1:.3f}",
        "Harmonic mean of precision and recall",
    )
    table.add_row(
        "Format Compliance",
        f"{metrics.format_compliance:.3f}",
        "Fraction of tool calls with valid JSON schema",
    )
    table.add_row(
        "ROUGE-L (mean)",
        f"{metrics.rouge_l_mean:.3f}",
        "Text similarity to reference answers",
    )
    console.print(table)

    # Per-category breakdown
    if metrics.per_category:
        cat_table = Table(title="Per-Category Breakdown")
        cat_table.add_column("Category", style="cyan")
        cat_table.add_column("Count", style="green")
        cat_table.add_column("Format OK", style="green")
        cat_table.add_column("ROUGE-L", style="green")

        for cat, stats in sorted(metrics.per_category.items()):
            cat_table.add_row(
                cat,
                str(stats["count"]),
                f"{stats['format_valid'] / stats['count']:.2f}",
                f"{stats['rouge_l_sum'] / stats['count']:.3f}",
            )
        console.print(cat_table)

    # Individual examples (verbose mode)
    if verbose:
        for i, r in enumerate(results):
            console.print(Panel(
                f"[bold]Q:[/bold] {r.question[:200]}\n"
                f"[bold]Expected tools:[/bold] {r.expected_tool_calls}  "
                f"[bold]Actual:[/bold] {r.actual_tool_calls}  "
                f"[bold]Format valid:[/bold] {r.format_valid}  "
                f"[bold]ROUGE-L:[/bold] {r.rouge_l:.3f}\n\n"
                f"[dim]Reference:[/dim]\n{r.reference_answer[:300]}\n\n"
                f"[dim]Generated:[/dim]\n{r.generated_answer[:300]}"
                + (f"\n\n[red]Error: {r.error}[/red]" if r.error else ""),
                title=f"Example {i+1} [{r.category}]",
            ))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    # Load model
    model, tokenizer = load_model(args.model_path, args.base_model)

    # Load eval dataset
    eval_path = args.eval_dataset or "../data/processed/eval"
    console.print(f"\n[bold]Loading eval dataset:[/bold] {eval_path}")
    eval_dataset = load_from_disk(eval_path)
    console.print(f"  {len(eval_dataset)} examples")

    # Run evaluation
    console.print(f"\n[bold]Running evaluation...[/bold]")
    results = []
    for i, example in enumerate(eval_dataset):
        console.print(f"  [{i+1}/{len(eval_dataset)}] {example.get('category', 'unknown')}")
        result = evaluate_example(model, tokenizer, example)
        results.append(result)

    # Aggregate and print
    metrics = aggregate_results(results)
    console.print()
    print_results(metrics, results, verbose=args.verbose)

    # Save results to JSON
    output_file = Path(args.output) if args.output else Path("eval_results.json")
    with open(output_file, "w") as f:
        json.dump(
            {
                "model_path": args.model_path,
                "metrics": {
                    "total": metrics.total,
                    "tool_precision": metrics.tool_precision,
                    "tool_recall": metrics.tool_recall,
                    "tool_f1": metrics.tool_f1,
                    "format_compliance": metrics.format_compliance,
                    "rouge_l_mean": metrics.rouge_l_mean,
                },
                "per_category": metrics.per_category,
                "examples": [
                    {
                        "question": r.question[:500],
                        "expected_tool_calls": r.expected_tool_calls,
                        "actual_tool_calls": r.actual_tool_calls,
                        "format_valid": r.format_valid,
                        "rouge_l": r.rouge_l,
                        "category": r.category,
                    }
                    for r in results
                ],
            },
            f,
            indent=2,
        )
    console.print(f"\n[green]Results saved to {output_file}[/green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model")
    parser.add_argument("--model_path", required=True, help="Path to model or adapter weights")
    parser.add_argument(
        "--base_model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Base model name (needed if model_path is adapters-only)",
    )
    parser.add_argument("--eval_dataset", help="Path to eval dataset (default: ../data/processed/eval)")
    parser.add_argument("--output", help="Path to save JSON results")
    parser.add_argument("--verbose", action="store_true", help="Print individual example results")
    args = parser.parse_args()
    main(args)
