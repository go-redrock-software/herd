# Adding Models to Herd

## Interactive Add (Recommended)

The `herd add` command walks you through adding a model from HuggingFace:

```bash
# With a known repo
herd add unsloth/Qwen3-4B-Instruct-2507-GGUF

# Or fully interactive
herd add
```

The command will:
1. Validate the HuggingFace repository
2. Detect context length from model metadata
3. List available GGUF files (filtering sub-4-bit quants)
4. Auto-detect model type, special flags, and category
5. Preview the entry before adding

### Wildcard Support

For split GGUFs, use a wildcard pattern for the file:
- `*.gguf` — download all GGUF files in the repo
- `model-*.gguf` — download files matching a prefix

When using wildcards, you'll be prompted for the exact filename to use in the config (e.g., the first split part).

### Vision Models

If the repo contains mmproj files (multimodal projection), `herd add` will detect them and offer to include the best one automatically.

## Manual Add

You can also add models by editing the YAML files directly:

```yaml
# models/instruct.yaml
my-model:
  path: instruct/my-model-q8/Model-Name-Q8_0.gguf
  repo: author/Model-GGUF
  file: Model-Name-Q8_0.gguf
  ctx: 32768
  tags:
  - q8
  - small
```

Then rebuild the config:

```bash
herd build --output config.yaml
```

## Scanning for Orphaned Models

If you've downloaded GGUFs manually, `herd scan` will find files on disk that aren't in the registry and propose entries:

```bash
# Preview what would be added
herd scan --dry-run

# Add all orphaned models to the registry
herd scan
```

## Auto-Detection

When adding models, Herd automatically detects:

**Model Type** (from filename/repo patterns):
- `ocr` — olmocr, nanonets, donut, trocr, got-ocr, chandra
- `embedding` — embed, bge-, e5-, gte-, instructor, nomic-embed
- `reranker` — rerank, bge-reranker, cohere-rerank
- `reasoning` — reasoning, thinking, cot, r1, qwq
- `instruct` — everything else (default)

**Special Flags**:
- `--embedding` for embedding models
- `--reranking` for reranker models
- `--jinja` for Phi-4 reasoning models
- `--chat-template chatml` for OLMo models

**Context Length**: Fetched from HuggingFace (GGUF metadata, config.json, or base model).

## After Adding

Rebuild and restart:

```bash
herd build --output config.yaml
llama-swap --config config.yaml
```

Or use the convenience script:

```bash
./scripts/server.sh
```
