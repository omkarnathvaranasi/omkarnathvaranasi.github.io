"""
serve.py — Local inference server for your fine-tuned model.

Provides a FastAPI REST API with:
  - Simple single-turn chat endpoint
  - Agentic multi-turn endpoint with tool execution loop

Usage:
    python serve.py --model_path ../training/outputs/final
    python serve.py --model_path Qwen/Qwen2.5-7B-Instruct  # test with base model

Then query with:
    curl -X POST http://localhost:8000/chat \
         -H "Content-Type: application/json" \
         -d '{"message": "How do I sort a list in Python?"}'
"""

import re
import json
import time
import argparse
import subprocess
from pathlib import Path
from contextlib import asynccontextmanager

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from rich.console import Console

console = Console()

# ─────────────────────────────────────────────────────────────────────────────
# Globals (loaded once at startup)
# ─────────────────────────────────────────────────────────────────────────────

MODEL = None
TOKENIZER = None

SYSTEM_PROMPT = """\
You are a helpful coding assistant. You have access to the following tools:

search_docs: Search official Python/library documentation. Args: {"query": string}
run_code: Execute a Python code snippet. Args: {"code": string, "timeout": int}
read_file: Read a file from the user's project. Args: {"path": string}

To call a tool, output:
<tool_call>
{"name": "tool_name", "arguments": {...}}
</tool_call>

The tool result will be provided and then you continue. \
If you don't need a tool, answer directly.\
"""

TOOL_CALL_PATTERN = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(model_path: str, base_model: str | None):
    """Load model + tokenizer at startup."""
    global MODEL, TOKENIZER

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )

    adapter_config = Path(model_path) / "adapter_config.json"
    if adapter_config.exists() and base_model:
        console.print(f"Loading base model: {base_model}")
        console.print(f"Loading adapters: {model_path}")
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=quant_config, device_map="auto"
        )
        MODEL = PeftModel.from_pretrained(base, model_path)
        TOKENIZER = AutoTokenizer.from_pretrained(model_path)
    else:
        console.print(f"Loading model: {model_path}")
        MODEL = AutoModelForCausalLM.from_pretrained(
            model_path, quantization_config=quant_config, device_map="auto"
        )
        TOKENIZER = AutoTokenizer.from_pretrained(model_path)

    MODEL.eval()
    if TOKENIZER.pad_token is None:
        TOKENIZER.pad_token = TOKENIZER.eos_token

    console.print("[green]✓ Model loaded[/green]")


# ─────────────────────────────────────────────────────────────────────────────
# Tool implementations
# These are REAL tool implementations for the serving demo.
# In production, these would call external APIs.
# ─────────────────────────────────────────────────────────────────────────────

def tool_search_docs(query: str) -> str:
    """Simulated doc search (replace with real search in production)."""
    # In a real system, this would call a vector database, Elasticsearch, or
    # a documentation API. For demo purposes, we return a placeholder.
    return json.dumps({
        "query": query,
        "result": f"[Demo] Documentation search results for '{query}'. "
                  "In production, connect this to a real documentation source "
                  "such as a vector DB with embedded Python docs, or the "
                  "official docs.python.org API.",
    })


def tool_run_code(code: str, timeout: int = 10) -> str:
    """Execute Python code in a subprocess sandbox."""
    try:
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return json.dumps({
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.returncode,
        })
    except subprocess.TimeoutExpired:
        return json.dumps({"error": f"Code timed out after {timeout} seconds"})
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_read_file(path: str) -> str:
    """Read a file (restricted to current directory for safety)."""
    # Security: only allow reading within current directory
    safe_path = Path(path).resolve()
    cwd = Path(".").resolve()
    if not str(safe_path).startswith(str(cwd)):
        return json.dumps({"error": "Access denied: path outside working directory"})
    try:
        content = safe_path.read_text(encoding="utf-8")
        return json.dumps({"content": content[:5000]})  # limit to 5KB
    except FileNotFoundError:
        return json.dumps({"error": f"File not found: {path}"})
    except Exception as e:
        return json.dumps({"error": str(e)})


TOOLS = {
    "search_docs": lambda args: tool_search_docs(args.get("query", "")),
    "run_code": lambda args: tool_run_code(args.get("code", ""), args.get("timeout", 10)),
    "read_file": lambda args: tool_read_file(args.get("path", "")),
}


def execute_tool(call: dict) -> str:
    """Execute a tool call and return the result as a JSON string."""
    name = call.get("name")
    arguments = call.get("arguments", {})

    if name not in TOOLS:
        return json.dumps({"error": f"Unknown tool: {name}. Available: {list(TOOLS.keys())}"})

    return TOOLS[name](arguments)


# ─────────────────────────────────────────────────────────────────────────────
# Generation
# ─────────────────────────────────────────────────────────────────────────────

def generate(messages: list[dict], max_new_tokens: int = 512, temperature: float = 0.0) -> str:
    """Generate a response from the model."""
    text = TOKENIZER.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = TOKENIZER(text, return_tensors="pt").to(MODEL.device)

    with torch.no_grad():
        output_ids = MODEL.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else 1.0,
            repetition_penalty=1.1,
            eos_token_id=TOKENIZER.eos_token_id,
            pad_token_id=TOKENIZER.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return TOKENIZER.decode(new_tokens, skip_special_tokens=True).strip()


def agentic_loop(
    user_message: str,
    system: str | None = None,
    max_tool_rounds: int = 5,
    temperature: float = 0.0,
) -> tuple[str, list[dict]]:
    """
    Run the ReAct agent loop:
    1. Generate model response
    2. If it contains tool calls, execute them
    3. Add tool results to context
    4. Repeat until no tool calls or max rounds reached
    5. Return final answer

    Returns:
        final_answer: the model's final text response
        trajectory: the full conversation including tool calls and results
    """
    messages = [
        {"role": "system", "content": system or SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    for round_num in range(max_tool_rounds):
        response = generate(messages, temperature=temperature)
        messages.append({"role": "assistant", "content": response})

        # Check for tool calls in the response
        tool_calls = []
        for match in TOOL_CALL_PATTERN.finditer(response):
            try:
                call = json.loads(match.group(1))
                tool_calls.append(call)
            except json.JSONDecodeError:
                pass

        if not tool_calls:
            # No tool calls — this is the final answer
            break

        # Execute each tool call and add results to context
        for call in tool_calls:
            tool_result = execute_tool(call)
            messages.append({
                "role": "tool",
                "content": tool_result,
            })
            console.print(
                f"  [dim]Tool call:[/dim] {call.get('name')} "
                f"→ {tool_result[:100]}..."
            )

    return response, messages


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

# Request/Response schemas
class ChatRequest(BaseModel):
    message: str = Field(..., description="User's message")
    system: str | None = Field(None, description="Override system prompt")
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_new_tokens: int = Field(512, ge=1, le=2048)


class ChatResponse(BaseModel):
    response: str
    latency_ms: float


class AgentRequest(BaseModel):
    message: str = Field(..., description="User's message")
    system: str | None = Field(None, description="Override system prompt")
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tool_rounds: int = Field(5, ge=1, le=10)


class AgentResponse(BaseModel):
    response: str
    tool_calls_made: int
    trajectory: list[dict]
    latency_ms: float


# App initialization
def create_app(model_path: str, base_model: str | None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_model(model_path, base_model)
        yield
        # Cleanup (nothing needed here)

    app = FastAPI(
        title="Agent Fine-Tuning — Inference Server",
        description="Serves your fine-tuned coding assistant model",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": MODEL is not None}

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        """Simple single-turn chat. No tool use."""
        if MODEL is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        start = time.perf_counter()
        messages = [
            {"role": "system", "content": req.system or SYSTEM_PROMPT},
            {"role": "user", "content": req.message},
        ]
        response = generate(messages, max_new_tokens=req.max_new_tokens, temperature=req.temperature)
        latency_ms = (time.perf_counter() - start) * 1000

        return ChatResponse(response=response, latency_ms=round(latency_ms, 1))

    @app.post("/chat/with_tools", response_model=AgentResponse)
    def chat_with_tools(req: AgentRequest):
        """Agentic chat with tool execution loop."""
        if MODEL is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        start = time.perf_counter()
        response, trajectory = agentic_loop(
            user_message=req.message,
            system=req.system,
            max_tool_rounds=req.max_tool_rounds,
            temperature=req.temperature,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        # Count tool calls in trajectory
        tool_calls_made = sum(1 for m in trajectory if m["role"] == "tool")

        return AgentResponse(
            response=response,
            tool_calls_made=tool_calls_made,
            trajectory=trajectory,
            latency_ms=round(latency_ms, 1),
        )

    return app


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    app = create_app(args.model_path, args.base_model)

    console.print(f"\n[bold green]Starting inference server[/bold green]")
    console.print(f"  Model: {args.model_path}")
    console.print(f"  URL:   http://localhost:{args.port}")
    console.print(f"\n  Endpoints:")
    console.print(f"    GET  /health")
    console.print(f"    POST /chat")
    console.print(f"    POST /chat/with_tools")
    console.print(f"\n  API docs: http://localhost:{args.port}/docs\n")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local inference server")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(args)
