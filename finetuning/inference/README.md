# Inference & Serving

How to run your fine-tuned model locally after training.

---

## Serving Options

### 1. `serve.py` (This project — FastAPI)
A minimal REST API that wraps your model. Good for:
- Testing your model interactively
- Building a simple chatbot UI on top
- Integration testing

### 2. vLLM (Production — recommended for real deployments)
High-throughput inference server with PagedAttention.
- 10-24x faster than naive transformers inference
- Handles concurrent requests efficiently
- Supports tensor parallelism across GPUs
```bash
pip install vllm
vllm serve ./training/outputs/final --tensor-parallel-size 1
```

### 3. Ollama (Easiest — for local use)
Convert your model to GGUF format and run with Ollama.
```bash
# After merging adapters, convert to GGUF:
pip install llama-cpp-python
python -m llama_cpp.server --model ./model.gguf
```

### 4. HuggingFace Text Generation Inference (TGI)
Docker-based, production-grade, used by HuggingFace Inference API.
```bash
docker run --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-generation-inference \
  --model-id ./training/outputs/final
```

---

## Running `serve.py`

```bash
# With merged model (standalone, faster)
python serve.py --model_path ../training/outputs/final

# With adapter weights (loads base model + adapters)
python serve.py --model_path ../training/outputs/final \
                --base_model Qwen/Qwen2.5-7B-Instruct
```

The server runs at `http://localhost:8000`.

### API Endpoints

```
GET  /health              → {"status": "ok"}
POST /chat                → Send a message, get a response
POST /chat/with_tools     → Send a message, model can call tools, you execute them
```

### Example Usage

```python
import httpx

# Simple chat
response = httpx.post("http://localhost:8000/chat", json={
    "message": "How do I reverse a string in Python?",
    "system": "You are a helpful coding assistant."
})
print(response.json()["response"])

# With tools (agentic loop)
response = httpx.post("http://localhost:8000/chat/with_tools", json={
    "message": "Run this code: print(2 + 2)",
    "tools": ["run_code", "search_docs"]
})
```
