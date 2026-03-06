# llama-swap API Quick Reference

## Base URL
```
http://localhost:8080
```

## List Available Models

```bash
curl http://localhost:8080/v1/models
```

## Chat Completions (Instruct Models)

### Basic Completion
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-4b",
    "messages": [
      {"role": "user", "content": "Write a haiku about programming"}
    ]
  }'
```

### Streaming Completion
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-4b",
    "messages": [
      {"role": "user", "content": "Tell me a story"}
    ],
    "stream": true
  }'
```

### With System Prompt
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "phi4",
    "messages": [
      {"role": "system", "content": "You are a helpful coding assistant"},
      {"role": "user", "content": "How do I reverse a string in Python?"}
    ]
  }'
```

### With Temperature Control
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-24b",
    "messages": [
      {"role": "user", "content": "Generate creative product names"}
    ],
    "temperature": 0.9,
    "max_tokens": 200
  }'
```

## Embeddings

### Single Text
```bash
curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-embed-8b-q8",
    "input": "The quick brown fox jumps over the lazy dog"
  }'
```

### Multiple Texts (Batch)
```bash
curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-embed-8b-q4",
    "input": [
      "First document to embed",
      "Second document to embed",
      "Third document to embed"
    ]
  }'
```

## OCR Models

### OCR Request
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "olmocr-7b-q8",
    "messages": [
      {
        "role": "user", 
        "content": "Extract all text from this image",
        "images": ["base64_encoded_image_here"]
      }
    ]
  }'
```

## Reasoning Models

### Phi-4 Reasoning (requires --jinja flag in config)
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "phi4-reasoning",
    "messages": [
      {"role": "user", "content": "Solve this step by step: If x + 2 = 5, what is x?"}
    ],
    "temperature": 0.1
  }'
```

### Qwen3 Thinking
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-thinking-4b",
    "messages": [
      {"role": "user", "content": "Think through this problem carefully: What are the ethical implications of AI in healthcare?"}
    ]
  }'
```

## Reranking

Reranker models work like regular chat models but are optimized for scoring relevance:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-rerank-8b-q8",
    "messages": [
      {"role": "user", "content": "Query: machine learning\nDocument: Deep learning is a subset of machine learning"}
    ]
  }'
```

## Common Parameters

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `temperature` | float | Randomness (0.0-2.0) | 0.7 |
| `max_tokens` | int | Maximum tokens to generate | Model default |
| `top_p` | float | Nucleus sampling (0.0-1.0) | 1.0 |
| `top_k` | int | Top-k sampling | 0 |
| `stream` | bool | Stream responses | false |
| `stop` | array | Stop sequences | null |
| `presence_penalty` | float | Penalize repeated tokens (-2.0-2.0) | 0.0 |
| `frequency_penalty` | float | Penalize frequent tokens (-2.0-2.0) | 0.0 |

## Python Examples

### Using OpenAI SDK
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed"
)

# Chat completion
response = client.chat.completions.create(
    model="qwen3-4b",
    messages=[
        {"role": "user", "content": "Hello!"}
    ]
)
print(response.choices[0].message.content)

# Embedding
embedding = client.embeddings.create(
    model="qwen3-embed-8b-q8",
    input="Text to embed"
)
print(embedding.data[0].embedding)
```

### Using Requests
```python
import requests

url = "http://localhost:8080/v1/chat/completions"
data = {
    "model": "phi4",
    "messages": [
        {"role": "user", "content": "Explain quantum computing"}
    ]
}

response = requests.post(url, json=data)
print(response.json()["choices"][0]["message"]["content"])
```

## Switching Models On-The-Fly

llama-swap automatically loads the requested model:

```bash
# First request loads qwen3-4b
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-4b", "messages": [{"role": "user", "content": "Hi"}]}'

# Next request swaps to mistral-24b
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mistral-24b", "messages": [{"role": "user", "content": "Hi"}]}'
```

The first request to a new model takes longer as it loads into memory.

## Troubleshooting

### Check Server Status
```bash
curl http://localhost:8080/health
```

### View Loaded Models
```bash
curl http://localhost:8080/v1/models
```

### Monitor Logs
llama-swap outputs logs to stdout showing model loading and request handling.

### Common Issues

**"Model not found"**: Check that the model name matches exactly what's in your config file.

**Connection refused**: Make sure llama-swap is running on port 8080 (or adjust the port in your commands).

**Slow responses**: First request to a model takes time to load. Subsequent requests are faster.

**Out of memory**: Try:
- Using smaller quantizations (Q4 instead of Q8)
- Reducing context size in config
- Loading fewer models at once
- Using smaller models
