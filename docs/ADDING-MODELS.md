# Adding New Models to llama-swap

There are two tools for adding models, depending on your workflow:

## Tool 1: add-model-complete.sh (Recommended for New Models)

**Use this when**: You want to add a brand new model from HuggingFace that isn't downloaded yet.

**What it does**:
- Adds the download command to `scripts/download_models.sh`
- Adds the model config to `config.yaml`
- Interactive prompts guide you through the process
- Auto-detects category, context size, and special flags

**Usage**:
```bash
./scripts/add-model-complete.sh
```

Then follow the prompts to enter:
1. HuggingFace repo (e.g., `meta-llama/Llama-3.2-1B-Instruct-GGUF`)
2. GGUF filename or pattern (e.g., `Llama-3.2-1B-Instruct-Q8_0.gguf` or `*.gguf`)
3. If using wildcards, specify the exact config filename
4. Category (auto-detected with confirmation)
5. Model ID (auto-generated with override option)
6. Context size (auto-suggested with override)
7. Special flags (auto-detected with override)

**Wildcard Support:**
- Use `*.gguf` to download all GGUF files (useful for split GGUFs)
- Use `*Q8_0*.gguf` to download specific quantizations
- Use `model-*.gguf` to download files with a specific prefix
- For split GGUFs, the tool will prompt you to specify the first part for the config (e.g., `model-00001-of-00003.gguf`)

The tool will preview all changes before applying them and create backups of both files.

## Tool 2: add-model.sh (For Already Downloaded Models)

**Use this when**: You've already downloaded a model and just need to add it to the config.

Quick guide for using the `add-model` tool to automatically configure new models.

## Quick Start

### Interactive Mode (Easiest)

Just run without arguments for a guided walkthrough:

```bash
./add-model.sh
```

It will ask you for:
1. Path to your model file
2. Model type (auto-detected but you can override)
3. Model ID (auto-generated but you can customize)
4. Context size (recommended based on type)
5. Where to save the config

### Automatic Mode (Fast)

Point it at your model file and let it auto-add:

```bash
# Add a single model
./add-model.sh ~/llama-models/instruct/new-model-7b-q8.gguf --auto-add

# Add multiple models at once
./add-model.sh ~/llama-models/instruct/*.gguf --auto-add

# Preview without making changes
./add-model.sh ~/llama-models/instruct/*.gguf --auto-add --dry-run
```

## How It Works

### Automatic Detection

The tool automatically detects:

**Model Type** (from filename/path):
- `ocr` - olmocr, nanonets, donut, trocr
- `embedding` - embed, bge-, e5-, gte-, instructor
- `reranker` - rerank, bge-reranker
- `reasoning` - reasoning, thinking, cot, r1
- `instruct` - everything else (default)

**Model Size** (from filename):
- Extracts numbers like `7b`, `1.7b`, `30b`
- Categorizes as small (<10B), medium (10-25B), or large (25B+)

**Special Flags**:
- `--embedding` for embedding models
- `--jinja` for reasoning-plus models
- `--chat-template chatml` for OLMo models

### File Routing

Models are automatically added to:
- `ocr.yaml` - OCR models
- `embedding.yaml` - Embedding models
- `reranker.yaml` - Reranker models
- `reasoning.yaml` - Reasoning models
- `instruct-small.yaml` - Instruct models < 10B
- `instruct-medium.yaml` - Instruct models 10-25B
- `instruct-large.yaml` - Instruct models > 25B

You can also add to `master.yaml` when prompted.

## Examples

### Example 1: Add a new instruct model

```bash
./add-model.sh ~/llama-models/instruct/deepseek-r1-8b-q8.gguf --auto-add
```

Output:
```
Processing: deepseek-r1-8b-q8.gguf
  Type: reasoning, Category: reasoning
✅ Added 'deepseek-r1-8b-q8' to reasoning.yaml
```

### Example 2: Add embedding model

```bash
./add-model.sh ~/llama-models/embedding/nomic-embed-text-v1.5-q8.gguf --auto-add
```

Automatically detects it's an embedding model and adds `--embedding` flag.

### Example 3: Batch add downloaded models

```bash
# Download new models
hf download someauthor/new-model-GGUF --include "*.gguf" --local-dir ~/llama-models/temp/

# Add them all at once
./add-model.sh ~/llama-models/temp/*.gguf --auto-add
```

### Example 4: Preview before adding

```bash
./add-model.sh ~/llama-models/instruct/llama-4-70b-q6.gguf --auto-add --dry-run
```

Shows what would be added without making changes.

### Example 5: Manual control

```bash
./add-model.sh ~/llama-models/instruct/custom-model.gguf
```

Generates the config and shows you the YAML to manually copy/paste.

## Generated Config Format

The tool generates configs like:

```yaml
  "model-name-7b-q8":
    cmd: |
      llama-server \
        --model ~/llama-models/instruct/model-name-7b-q8.gguf \
        --port ${PORT} \
        --ctx-size 16384 \
        --n-gpu-layers 99
```

## Advanced Usage

### Custom config directory

```bash
./add-model.sh ~/llama-models/new-model.gguf --auto-add --config-dir /custom/path
```

### Override auto-detection in interactive mode

When prompted, you can override:
- Model type
- Model ID/name
- Context size

### Handling edge cases

If the auto-detection gets it wrong, use interactive mode:

```bash
./add-model.sh
# Then manually specify the correct type
```

Or edit the generated config manually after adding.

## Tips

1. **Naming conventions**: Use descriptive filenames like `modelname-size-quantization.gguf` for best auto-detection
2. **Dry run first**: Use `--dry-run` to preview on new models
3. **Batch processing**: Process entire directories at once for efficiency
4. **Check results**: After auto-adding, verify with `cat ~/llama-swap-configs/category.yaml`

## Troubleshooting

### "PyYAML not found"
```bash
pip3 install pyyaml
```

### "Model already exists"
The tool will ask if you want to overwrite. Choose 'n' to skip.

### Wrong category detected
Use interactive mode or manually move the entry between YAML files.

### Model won't load
Check:
- File path is correct
- Context size isn't too large for your RAM
- Model file isn't corrupted

## Quick Reference

```bash
# Interactive mode
./add-model.sh

# Auto-add one model
./add-model.sh /path/to/model.gguf --auto-add

# Auto-add many models
./add-model.sh /path/to/models/*.gguf --auto-add

# Preview first (dry run)
./add-model.sh /path/to/model.gguf --auto-add --dry-run

# Just show the config (no files modified)
./add-model.sh /path/to/model.gguf
```

## After Adding Models

Restart llama-swap to use the new models:

```bash
# Stop current instance (Ctrl+C)
# Start with updated config
llama-swap --config ~/llama-swap-configs/master.yaml
```

Or use the category-specific config:

```bash
llama-swap --config ~/llama-swap-configs/instruct-small.yaml
```
