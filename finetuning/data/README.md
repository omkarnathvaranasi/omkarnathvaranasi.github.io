# Dataset Preparation

Understanding the dataset format is the most important step. Everything else flows from it.

---

## The Agent Data Format

We use the **ReAct** (Reasoning + Acting) pattern. The model learns to:

1. **Think** — reason about what to do
2. **Act** — call a tool with structured JSON
3. **Observe** — receive the tool's output
4. **Repeat** — until it has enough info to answer
5. **Answer** — give the final response to the user

### Conversation Structure

Each training example is a multi-turn conversation in HuggingFace's chat format:

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a coding assistant with access to tools..."
    },
    {
      "role": "user",
      "content": "How do I read a file in Python?"
    },
    {
      "role": "assistant",
      "content": "<think>This is a simple question I know the answer to. No tool needed.</think>\n\nYou can read a file in Python using the built-in `open()` function:\n\n```python\nwith open('filename.txt', 'r') as f:\n    content = f.read()\nprint(content)\n```"
    }
  ]
}
```

### Tool Call Format

When the model needs to use a tool, it outputs a special JSON block:

```
<tool_call>
{"name": "search_docs", "arguments": {"query": "Python asyncio tutorial"}}
</tool_call>
```

The tool result is injected back as a "tool" role message:

```json
{
  "role": "tool",
  "content": "{\"result\": \"asyncio is Python's built-in async framework...\"}"
}
```

---

## Available Tools (for our training)

```json
[
  {
    "name": "search_docs",
    "description": "Search official Python/library documentation",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {"type": "string", "description": "Search query"}
      },
      "required": ["query"]
    }
  },
  {
    "name": "run_code",
    "description": "Execute a Python code snippet and return stdout/stderr",
    "parameters": {
      "type": "object",
      "properties": {
        "code": {"type": "string", "description": "Python code to run"},
        "timeout": {"type": "integer", "description": "Max seconds to run", "default": 10}
      },
      "required": ["code"]
    }
  },
  {
    "name": "read_file",
    "description": "Read the contents of a file from the user's project",
    "parameters": {
      "type": "object",
      "properties": {
        "path": {"type": "string", "description": "Relative path to the file"}
      },
      "required": ["path"]
    }
  }
]
```

---

## Dataset Composition Strategy

A good training dataset for an agent should have a mix of:

| Type | % of data | Purpose |
|---|---|---|
| Direct answer (no tools) | 30% | Model learns when NOT to use tools |
| Single tool call | 40% | Core tool-use behavior |
| Multi-step tool chain | 20% | Complex reasoning across tool calls |
| Tool error recovery | 10% | Graceful handling of tool failures |

**Why include "no tool" examples?** Without them, the model will call tools even when it doesn't need to (over-triggering). Balance is key.

---

## Data Quality Rules

1. **Diverse queries** — Don't repeat similar questions. Diversity > quantity.
2. **Realistic tool outputs** — Tool results should look like real API responses.
3. **Show reasoning** — The `<think>` block should demonstrate real thought, not fluff.
4. **Correct final answers** — The answer after tool use must actually be correct.
5. **Consistent format** — Tool call JSON must always be valid and follow the schema.

---

## Dataset Sizes

For SFT (Supervised Fine-Tuning), you need surprisingly little data if it's high quality:

| Examples | Expected improvement |
|---|---|
| 50–100 | Model learns the format |
| 500–1000 | Noticeable skill improvement |
| 5000+ | Strong, robust performance |
| 50,000+ | State-of-the-art territory |

We use 20 examples here to demonstrate the format. Scale up by generating synthetic data using a larger model (GPT-4, Claude) or curating from open datasets.

---

## Open Datasets to Explore

- **glaive-function-calling-v2** — 113k tool-use conversations
- **ToolBench** — 126k real API calls across 16,000+ tools
- **APIBench** — 1,700 API calls from TorchHub, HuggingFace, TensorFlow
- **agent-flan** — Curated agent reasoning dataset from Google
- **OpenHermes-2.5** — 1M diverse instruction-following examples

---

## Files

- `prepare_dataset.py` — Loads raw data, applies chat template, creates train/eval splits
- `sample_train.jsonl` — 20 hand-crafted training examples
- `sample_eval.jsonl` — 5 held-out evaluation examples
