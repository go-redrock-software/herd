# Recommended Sampling Parameters Reference

Per-model recommended inference parameters sourced from official HuggingFace model cards, `generation_config.json` files, vendor documentation, and community-tested presets. Parameters not listed for a model means no official recommendation exists — use llama-server defaults.

**Legend:**
- **Official** = from model card or generation_config.json
- **Inherited** = from base model's official settings
- **Community** = from community testing / model card discussions
- **N/A** = model type doesn't use sampling (embeddings, rerankers)

---

## OCR Models

### olmocr-7b-q8 / olmocr-7b-0225
| Param | Value | Source |
|-|-|-|
| temperature | 0.1 | Official (escalates 0.1→1.0 on retries) |
| top_p | 0.001 | Official (generation_config) |
| top_k | 1 | Official |
| repeat_penalty | 1.0 | Official |
| max_tokens | 8000 | Official |

> Near-deterministic for faithful OCR. Pipeline uses dynamic temperature scaling.

### nanonets-ocr-3b
| Param | Value | Source |
|-|-|-|
| temperature | 0 | Official (greedy) |
| do_sample | false | Official |
| repeat_penalty | 1.05 | Official (1.0 for complex tables) |
| max_tokens | 4096 | Official (15000 for complex docs) |

### chandra-ocr-9b-fp16 / chandra-ocr-9b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Official |
| top_k | 20 | Official |
| top_p | 0.8 | Official |
| max_tokens | 8192 | Official |

### glm-ocr-q8 / glm-ocr-fp16
No official sampling params published (GLM-Edge-V). Use low temperature for OCR tasks.
| Param | Value | Source |
|-|-|-|
| temperature | 0.3 | Suggested (OCR use case) |

---

## Embedding Models

### qwen3-embed-8b-q6 / qwen3-embed-8b-q8 / qwen3-embed-8b-q4
**N/A** — Embedding models produce dense vectors, not generated text.

### jina-embeddings-v4-text-retrieval-q8
**N/A** — Embedding model (2048-dim vectors via mean pooling).

---

## Reranker Models

### qwen3-rerank-8b-q8 / qwen3-rerank-8b-q6 / qwen3-rerank-4b
**N/A** — Reranker models output relevance scores, not generated text.

### bge-rerank-m3
**N/A** — Cross-encoder reranker outputting relevance scores via sigmoid.

---

## Reasoning Models

### qwen3-thinking-4b
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official (thinking mode) |
| top_p | 0.95 | Official |
| top_k | 20 | Official |
| min_p | 0 | Official |

> **Never use temperature=0** — causes degradation and infinite loops with Qwen3.

### phi4-reasoning
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official (required) |
| top_k | 50 | Official |
| top_p | 0.95 | Official |

> Model card states these settings are *required* to fully leverage capabilities.

### olmo-3-7b-think-q8 / olmo-3-7b-think-q6 / olmo-3-32b-think-q8 / olmo-3-32b-think-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official |
| top_p | 0.95 | Official |

### ministral-3-14b-reasoning-2512-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Official |
| top_p | 0.95 | Official |

> Higher temperature than other Mistral models for chain-of-thought exploration.

### deepseek-r1-distill-qwen-7b-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official (range 0.5–0.7) |
| top_p | 0.95 | Official |

> Avoid system prompts. Force `<think>` token at start of generation.

---

## Instruct Models — Qwen Family

### qwen3-4b
Qwen3-4B-Instruct-2507 (non-thinking only):
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Official |
| top_p | 0.8 | Official |
| top_k | 20 | Official |
| min_p | 0 | Official |

### qwen3-30b
Qwen3-30B (2507 variant, non-thinking only):
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Official |
| top_p | 0.8 | Official |
| top_k | 20 | Official |
| min_p | 0 | Official |

### qwen3-nemotron-32b-rlbff-q6
Uses standard Qwen3 thinking-mode parameters:
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official (thinking mode) |
| top_p | 0.95 | Official |
| top_k | 20 | Official |
| min_p | 0 | Official |

### qwen3-next-80b-a3b-instruct-q6
Instruct-only (no thinking mode):
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Official |
| top_p | 0.8 | Official |
| top_k | 20 | Official |
| min_p | 0 | Official |

### qwen3-14b-claude-4-5-opus-distill-q4
Base: Qwen3-14B. Inherit Qwen3 thinking-mode defaults:
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Inherited (Qwen3 thinking) |
| top_p | 0.95 | Inherited |
| top_k | 20 | Inherited |
| min_p | 0 | Inherited |

### qwen3-the-josiefied-omega-directive-22b-uncensored-abliterated-d-au-q6
Base: Qwen3. DavidAU abliterated variant:
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Community (DavidAU) |
| top_k | 20 | Inherited (Qwen3) |
| top_p | 0.8 | Inherited (Qwen3) |
| repeat_penalty | 1.05 | Community (DavidAU) |
| smoothing_factor | 1.5 | Community (DavidAU, if supported) |

### qwen3-horror-instruct-uncensored-262k-ctx-4b-q8-0
| Param | Value | Source |
|-|-|-|
| temperature | 0.8–1.5 | Community (DavidAU, creative) |
| top_k | 20 | Inherited (Qwen3) |
| top_p | 0.8 | Inherited (Qwen3) |
| repeat_penalty | 1.05–1.1 | Community |
| smoothing_factor | 1.5 | Community |

### qwen3-coder-next-q4
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Official |
| top_p | 0.95 | Official |
| top_k | 40 | Official |

### qwen3-5-35b-a3b-q4 / qwen3-5-27b-q4 / qwen3-5-122b-a10b-q4
Qwen3.5 thinking mode (general tasks):
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Official |
| top_p | 0.95 | Official |
| top_k | 20 | Official |
| min_p | 0 | Official |
| presence_penalty | 1.5 | Official |
| repeat_penalty | 1.0 | Official |

For precise coding: temperature 0.6, presence_penalty 0.
For non-thinking general: temperature 0.7, top_p 0.8, presence_penalty 1.5.

### qwen2-5-coder-32b-instruct-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Official (generation_config) |
| top_p | 0.8 | Official |
| top_k | 20 | Official |
| repeat_penalty | 1.05 | Official |

---

## Instruct Models — Phi Family

### phi4
No specific sampling params documented for base Phi-4. Use defaults.

### phi4-reasoning
(See Reasoning section above)

---

## Instruct Models — OLMo Family

### olmo-3-7b-instruct-q8 / olmo-3-7b-instruct-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official |
| top_p | 0.95 | Official |

---

## Instruct Models — SmolLM Family

### smollm2-1.7b
| Param | Value | Source |
|-|-|-|
| temperature | 0.2 | Official |
| top_p | 0.9 | Official |

### smollm3-3b-bf16 / smollm3-3b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official |
| top_p | 0.95 | Official |

### smollm2-135m-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.2 | Official |
| top_p | 0.9 | Official |

> Very small model; low temperature needed for coherence.

---

## Instruct Models — Gemma Family

### gemma-3-27b-it-q4 / gemma-3-12b-it-q8
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Official |
| top_k | 64 | Official (generation_config) |
| top_p | 0.95 | Official |

### gemma3-12b-tolkien-q6
Base: Gemma-3-12B. No model-specific overrides.
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Inherited (Gemma 3) |
| top_k | 64 | Inherited |
| top_p | 0.95 | Inherited |

### gemma-3-the-grand-horror-27b-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Community (DavidAU) |
| top_k | 40 | Community |
| top_p | 0.95 | Community |
| min_p | 0.05 | Community |
| repeat_penalty | 1.05–1.1 | Community |

> For vivid horror: raise temperature to 1.2–1.5.

### codegemma-7b-it-q6
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Inherited (Gemma family) |
| top_p | 0.95 | Inherited |
| top_k | 64 | Inherited |

---

## Instruct Models — GLM Family

### glm-4-7-flash-q4
GLM-4.7-Flash defaults:
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Official (0.7 for coding) |
| top_p | 0.95 | Official |

### glm-4-7-flash-heretic-uncensored-q4
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Official base (0.8 for tighter control) |
| top_p | 0.95 | Official |
| repeat_penalty | 1.1–1.15 | Community (DavidAU) |
| smoothing_factor | 1.5 | Community (if supported) |

---

## Instruct Models — Mistral Family

### mistral-24b
| Param | Value | Source |
|-|-|-|
| temperature | 0.15 | Official (generation_config) |

> Notably low temperature to reduce infinite/repetitive generation.

### devstral-small-2-24b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.15 | Official |

### codestral-22b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0 | Official (greedy/deterministic) |

### dolphin-mistral-24b-venice-edition-q4
Base: Mistral-24B. No Dolphin-specific overrides published.
| Param | Value | Source |
|-|-|-|
| temperature | 0.15 | Inherited (Mistral Small) |

### dolphin-mistral-glm-4-7-flash-24b-venice-edition-thinking-uncensored-q4
DavidAU merge of Dolphin-Mistral + GLM-4.7-Flash:
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Community (DavidAU) |
| top_p | 0.95 | Community |
| repeat_penalty | 1.1–1.15 | Community |
| smoothing_factor | 1.5 | Community |

### mistral-community-pixtral-12b-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.35 | Official (CLI example) |

### hermes-2-pro-mistral-7b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.2 (tool calling) / 0.7 (chat) | Official |
| top_p | 0.95 | Official |
| top_k | 50 | Official |

---

## Instruct Models — Llama Family

### llama-4-scout-q3
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official |
| top_p | 0.9 | Official |

### dolphin-2-9-4-llama3-1-8b-q8
Base: Llama 3.1 8B. No Dolphin-specific overrides.
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Inherited (Llama 3.1) |
| top_p | 0.9 | Inherited |

### nous-hermes-3-8b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official |
| repeat_penalty | 1.1 | Official |

### llama3-2-30b-a3b-ii-dark-champion-instruct-heretic-abliterated-uncensored-i1-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Community (DavidAU) |
| repeat_penalty | 1.02+ | Community |
| smoothing_factor | 1.5 | Community |

> Stable from temp 0–5. Uses DRY sampling and dynamic temperature well.

---

## Instruct Models — Nemotron Family

### nemotron-nano-9b
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 (reasoning ON) | Official |
| top_p | 0.95 (reasoning ON) | Official |

> Reasoning OFF: greedy decoding (do_sample: false).

### nemotron-super-49b
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 (reasoning ON) | Official |
| top_p | 0.95 (reasoning ON) | Official |

> Reasoning OFF: greedy decoding.

### nemotron-3-nano-30b-a3b-q4
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 (chat) / 0.6 (tool calling) | Official |
| top_p | 1.0 (chat) / 0.95 (tool calling) | Official |

---

## Instruct Models — Other Architectures

### reka-flash
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official (generation_config) |
| top_p | 0.95 | Official |
| top_k | 1024 | Official |

### minimax-m2-reap-162b-a10b-q5
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Official |
| top_p | 0.95 | Official |
| top_k | 40 | Official |

### holo2-30b-a3b-q6 / holo2-30b-a3b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official (generation_config) |
| top_p | 0.95 | Official |
| top_k | 20 | Official |

### lfm2-24b-a2b-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.1 | Official |
| top_k | 50 | Official |
| repeat_penalty | 1.05 | Official |
| max_tokens | 512 | Official |

### gpt-oss-20b-q4
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Official |
| top_p | 1.0 | Official |

> Supports `reasoning_effort` (low/medium/high) for output control.

### openai-gpt-oss-20b-claude-4-5-opus-heretic-uncensored-q5
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 (general) / 1.0–1.2 (creative) | Community (DavidAU) |
| top_p | 0.95 | Community |
| top_k | 40 | Community |
| min_p | 0.05 | Community |
| repeat_penalty | 1.1 | Community (critical for this model) |

### aya-expanse-32b-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.3 | Official |

### granite-3-3-8b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official |
| top_k | 50 | Official |
| top_p | 0.9 | Official |
| min_p | 0.01 | Official |
| repeat_penalty | 1.0 | Official |

### falcon-3-10b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.2 | Official (Azure defaults) |
| top_p | 0.95 | Official |
| top_k | 50 | Official |
| repeat_penalty | 1.03 | Official |

### jan-v2-vl-high / jan-v2-vl-med
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Official |
| top_p | 0.95 | Official |
| top_k | 20 | Official |
| presence_penalty | 1.5 | Official |
| repeat_penalty | 1.0 | Official |

---

## Vision / Multimodal Models

### moondream-3-f16
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 (default) / 0.5 (conservative) | Official |
| top_p | 0.95 (default) / 0.3 (conservative) | Official |
| max_tokens | 512–768 | Official |

### internvl3-14b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official |
| top_k | 40 | Official |
| top_p | 0.8 | Official |

### ultravox-v0-5-llama-3-1-8b-q6
Audio-to-text model. No model-specific params. Inherit Llama 3.1:
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Inherited (Llama 3.1) |
| top_p | 0.9 | Inherited |

---

## Coding Models

### sqlcoder-q4
| Param | Value | Source |
|-|-|-|
| do_sample | false | Official (beam search) |
| num_beams | 4 | Official |
| max_tokens | 300 | Official |

> Deterministic decoding required for SQL correctness.

### xlam-2-3b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.001 | Official (near-greedy) |
| top_p | 1.0 | Official |

### yi-coder-9b-chat-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official (vLLM example) |
| top_p | 0.8 | Official |

### whiterabbitneo-whiterabbitneo-v3-7b-q8
Base: Qwen2.5-Coder-7B. No model-specific overrides.
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Inherited (Qwen2.5-Coder) |
| top_p | 0.8 | Inherited |
| top_k | 20 | Inherited |
| repeat_penalty | 1.05 | Inherited |

### fdtn-ai-foundation-sec-8b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.1–0.3 | Official |
| top_p | 0.9 | Official |

### dream-v0-instruct-7b-q4 / dream-coder-v0-instruct-7b-q8-0
Diffusion LLM — unique sampling process:
| Param | Value | Source |
|-|-|-|
| temperature | 0.2 | Official (lower for code/math) |
| top_p | 0.95 | Official |
| diffusion_steps | 512 | Official |
| alg | entropy | Official |

> Standard top_k/repeat_penalty not applicable; diffusion process differs from autoregressive.

---

## Extraction / Structured Output

### nuextract-2-0-4b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0 | Official (critical — must be zero) |
| do_sample | false | Official |
| max_tokens | 2048 | Official |

> Greedy decoding required. Model card explicitly warns against temperature > 0.

---

## Translation Models

### alma-13b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official |
| top_p | 0.9 | Official |
| num_beams | 5 | Official |

### erax-translator-v1-0-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.2 | Official |
| top_p | 0.95 | Official |
| top_k | 64 | Official |
| repeat_penalty | 1.05 | Official |

### madlad400-3b-mt-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0 | Official (greedy, T5 seq2seq) |

---

## Medical Models

### med42-8b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.4 | Official |
| top_k | 150 | Official |
| top_p | 0.75 | Official |

> Conservative temperature for clinical safety.

### biomistral-7b-q6
Base: Mistral 7B. No model-specific params.
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Inherited (Mistral) |
| top_p | 0.95 | Inherited |

### meditron-7b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Community |
| top_p | 0.95 | Community |
| top_k | 40 | Community |
| repeat_penalty | 1.18 | Community |

### medicine-llm-13b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official (example) |
| top_p | 0.95 | Official |

---

## Math Models

### llemma-7b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.1–0.3 | Suggested (math tasks) |
| top_p | 0.95 | Suggested |

### numinamath-7b-cot-q6
| Param | Value | Source |
|-|-|-|
| do_sample | false | Official (greedy only) |
| max_tokens | 1024 | Official |

> Deterministic output for math proofs.

### metamath-mistral-7b-q6
Base: Mistral 7B. For math accuracy use lower temperature.
| Param | Value | Source |
|-|-|-|
| temperature | 0.1–0.3 (math) / 0.7 (general) | Inherited + suggested |
| top_p | 0.95 | Inherited |

---

## Legal Models

### law-llm-13b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Official (example) |
| top_p | 0.95 | Official |
| top_k | 40 | Official |
| repeat_penalty | 1.1 | Official |

### saul-7b-q6
| Param | Value | Source |
|-|-|-|
| do_sample | false | Official (greedy preferred) |

> If sampling: temperature 0.7, top_p 0.95 (Mistral defaults).

---

## Science Models

### astrosage-8b-q8
Base: Llama 3.1 8B. No model-specific params.
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Inherited (Llama 3.1) |
| top_p | 0.9 | Inherited |

### chemllm-2b-q3
| Param | Value | Source |
|-|-|-|
| temperature | 0.9 | Official |
| top_k | 1 | Official (near-greedy despite high temp) |
| repeat_penalty | 1.5 | Official |

### txgemma-9b-q6
Base: Gemma 2 9B.
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Inherited (Gemma) |
| top_k | 64 | Inherited |
| top_p | 0.95 | Inherited |

---

## Finance Models

### phinance-q8
Base: Phi-4-mini. No model-specific params.
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Inherited (Phi-4-mini) |
| top_p | 0.95 | Inherited |

> For factual finance tasks: lower to 0.1–0.3.

### finance-llm-13b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official (example) |
| top_p | 0.95 | Official |

---

## RP / Creative Models

### satyr-4b
Base: Qwen3-4B-Thinking-2507. RP model.
| Param | Value | Source |
|-|-|-|
| temperature | 1.0–1.2 | Community (Sao10K family) |
| min_p | 0.05–0.1 | Community |
| repeat_penalty | 1.0 | Community (disabled) |

### wayfarer-12b
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official |
| repeat_penalty | 1.05 | Official |
| min_p | 0.025 | Official |

### cydonia-4-3-24b / cydonia-24b-q6 / thedrummer-cydonia-24b-v4-3-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Community |
| top_p | 0.9 | Community |
| repeat_penalty | 1.08 | Community |

### skyfall-31b-v4r-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.7–1.2 | Community |
| repeat_penalty | 1.05–1.1 | Community |

> Responds well to DRY sampling.

### thedrummer-rocinante-x-12b-v1-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.7–1.2 | Official |

> Use DRY sampler.

### fimbulvetr-11b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 1.0–1.2 | Community (Sao10K defaults) |
| min_p | 0.1 | Community |
| repeat_penalty | 1.1 | Community |

> Recommends SillyTavern "Universal Light" preset.

### mn-v1-1-darkest-universe-29b-q4
| Param | Value | Source |
|-|-|-|
| repeat_penalty | 1.02+ | Official (minimum) |
| smoothing_factor | 1.5–2.5 | Official |

> Works temp 0–5. Keep moderate temp for instruction following.

### lumimaid-v0-2-8b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.8–1.0 | Community |
| min_p | 0.05–0.1 | Community |
| repeat_penalty | 1.05–1.1 | Community |

### mythomax-l2-13b-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.7–1.0 | Community |
| top_p | 0.9 | Community |
| top_k | 40 | Community |
| repeat_penalty | 1.1–1.15 | Community |

### pantheon-rp-1-6-12b-nemo-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.3–1.0 | Official |
| top_p | 0.95 | Official |
| top_k | 40 | Official |
| min_p | 0.05 | Official |
| repeat_penalty | 1.05 | Official |

### l3-8b-stheno-v3-2-q8-imat
| Param | Value | Source |
|-|-|-|
| temperature | 1.12–1.22 | Official |
| min_p | 0.075 | Official |
| top_k | 50 | Official |
| repeat_penalty | 1.1 | Official |

### echidna-13b-v0-2-q8
Model card says "no settings yet — sensitive to generation settings, experiment."
| Param | Value | Source |
|-|-|-|
| temperature | 0.8–1.0 | Community (Llama 2 RP defaults) |
| top_p | 0.9 | Community |
| top_k | 40 | Community |
| repeat_penalty | 1.1 | Community |

### goetia-24b-v1-3-q4
| Param | Value | Source |
|-|-|-|
| top_nsigma | 1.26 | Official |
| temperature | 0.8–1.0 | Community (Cydonia-family) |
| repeat_penalty | 1.05–1.08 | Community |

### quill-v1-q6
Base: Gemma-2-9B-IT writing model. No model-specific overrides.
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Inherited (Gemma) |
| top_p | 0.95 | Inherited |
| top_k | 64 | Inherited |

### dnd-9b-q6
Base: Gemma-2-9B. No model-specific params.
| Param | Value | Source |
|-|-|-|
| temperature | 0.7–1.0 | Community (Gemma-2 defaults) |
| top_k | 40 | Community |
| top_p | 0.95 | Community |
| repeat_penalty | 1.1 | Community |

### l3-dark-planet-8b-max-d-au-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Community (DavidAU) |
| repeat_penalty | 1.05+ | Community |
| smoothing_factor | 1.5–2.5 | Community |

> Stable from temp 0–5.

---

## Character / Persona Models

### clever-sydney-4-12b-q8-o
Base: Gemma-3-12B.
| Param | Value | Source |
|-|-|-|
| temperature | 1.0 | Inherited (Gemma 3) |
| top_k | 64 | Inherited |
| top_p | 0.95 | Inherited |

### free-sydney-v2-13b-q8 / sydney-overthinker-13b-q8
Base: LLaMA-13B.
| Param | Value | Source |
|-|-|-|
| temperature | 0.7–0.8 | Community |
| top_p | 0.95 | Community |
| top_k | 40 | Community |
| repeat_penalty | 1.1 | Community |

### dobby-8b-unhinged-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.65 | Official |
| top_p | 0.9 | Official |

### samantha-mistral-7b-q8
Base: Mistral 7B. No model-specific params.
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Inherited (Mistral) |
| top_p | 0.95 | Inherited |

### dr-samantha-7b-q8
Base: Llama-2-7B merge.
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Inherited (Llama 2) |
| top_p | 0.9 | Inherited |
| repeat_penalty | 1.1 | Inherited |

### ai-girlfriend-v2-q8
Model removed from HuggingFace. No data available. Use generic Llama defaults:
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Fallback |
| top_p | 0.9 | Fallback |

### eximius-persona-5b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official (Roleplay mode) |
| top_p | 0.95 | Official |
| top_k | 25 | Official |
| repeat_penalty | 1.12 | Official |

> Author recommends repeat_penalty range 1.12–1.15.

---

## Therapy / Mental Health Models

### therapyllama-8b-v1-q8
Base: Llama 3 8B. No model-specific params.
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Inherited (Llama 3) |
| top_p | 0.9 | Inherited |
| repeat_penalty | 1.1 | Suggested |

### mentallama-chat-7b-q8
Base: Llama-2-Chat-7B. Academic/analytical model.
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Inherited (Llama 2 Chat) |
| top_p | 0.9 | Inherited |

### mellogpt-q8
Base: Mistral-7B-Instruct-v0.1.
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Inherited (Mistral) |
| repeat_penalty | 1.1 | Community |

---

## Education / Misc Models

### socratic-tutor-v2-q4
Base: Qwen2.5-7B-Instruct.
| Param | Value | Source |
|-|-|-|
| temperature | 0.7 | Official (code example) |

### dut-recipe-generator-q8
Base: BLOOM-560M.
| Param | Value | Source |
|-|-|-|
| temperature | 0.2 | Official |

### mantella-skyrim-llama-3-8b-q4
Base: Llama 3 8B. Model is marked as **outdated** by author.
| Param | Value | Source |
|-|-|-|
| temperature | 0.7–0.98 | Community |
| top_p | 0.9–0.92 | Community |
| repeat_penalty | 1.04–1.1 | Community |

### gpt4chan-24b-q4
Base: GPT-J 6B fine-tune.
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Community |
| top_p | 0.8 | Community |

### dadjokes-7b-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.8 | Official |
| top_k | 40 | Official |
| top_p | 0.95 | Official |
| repeat_penalty | 1.1 | Official |

### pirate-talk-8b-q6
Base: Llama-3-8B.
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 (base) / 0.8–1.0 (creative) | Inherited + suggested |
| top_p | 0.9 | Inherited |

---

## Japanese Models

### elyza-jp-8b-q4
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official |
| top_p | 0.9 | Official |

### tinyswallow-1-5b-q8
| Param | Value | Source |
|-|-|-|
| temperature | 0.6 | Official |
| top_p | 0.9 | Official |

---

## TTS Models

### orpheus-tts-3b-q6
Outputs SNAC audio codec tokens, not text. Standard LLM sampling applies.
| Param | Value | Source |
|-|-|-|
| top_p | 0.9 | Community |
| repeat_penalty | 1.1+ | Community (required for stable output) |

> Higher temperature + repeat_penalty = faster speech. Requires SNAC decoder.

### outetts-350m-q6
| Param | Value | Source |
|-|-|-|
| temperature | 0.4 | Official (accuracy-focused) |

> Uses special 64-token window repetition penalty. Use official outetts library.

---

## Test Model

### unit-test-model-q4
Test/placeholder model — no sampling parameters applicable.

---

*Generated 2026-02-27 from official model cards, generation_config.json files, vendor docs, and community presets.*
