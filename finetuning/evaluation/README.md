# Evaluation

How to measure whether your fine-tuned agent is actually better than the base model.

---

## Why Evaluation is Hard for Agents

Unlike classification (accuracy = % correct), evaluating agents is nuanced:
- The model might use a different tool but still get the right answer
- The exact wording of an answer can vary and both be correct
- The model might give a correct answer without using tools at all

So we use multiple complementary metrics.

---

## Metrics We Use

### 1. Tool Call Accuracy
Does the model call a tool when it should, and skip tools when it shouldn't?

```
Tool Precision = correct tool calls / total tool calls made
Tool Recall    = correct tool calls / total tool calls expected
Tool F1        = harmonic mean of precision and recall
```

A model that never calls tools has precision=1.0 but recall=0.0.
A model that always calls tools has high recall but low precision.

### 2. Format Compliance
Does the tool call follow the exact JSON schema?
- Is the JSON valid?
- Are all required fields present?
- Are the argument types correct?

This is binary: 1.0 if valid, 0.0 if not.

### 3. ROUGE Score
Measures overlap between generated text and reference answers.
- **ROUGE-1**: Unigram overlap (individual words)
- **ROUGE-2**: Bigram overlap (word pairs)
- **ROUGE-L**: Longest common subsequence

Ranges from 0 to 1. For code answers, 0.4+ is good.

### 4. BERTScore (optional, GPU-intensive)
Measures semantic similarity using contextual embeddings.
Better than ROUGE for capturing meaning even when words differ.

---

## Evaluation Process

1. For each example in the eval set:
   - Feed the user's question to the model
   - Let the model generate a response (up to 3 tool call rounds)
   - Compare against the reference response
2. Aggregate metrics across all examples
3. Compare base model vs fine-tuned model side by side

---

## What Good Results Look Like

| Metric | Base Model | After Fine-Tuning |
|---|---|---|
| Tool F1 | 0.3–0.5 | 0.7–0.9 |
| Format Compliance | 0.4–0.6 | 0.85–0.99 |
| ROUGE-L | 0.2–0.3 | 0.4–0.6 |

The biggest gains are usually in **format compliance** — the base model
often produces tool calls that look plausible but don't match the schema.
Fine-tuning fixes this.

---

## Files

- `evaluate.py` — Main evaluation script
