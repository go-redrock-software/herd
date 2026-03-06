import pytest

from lib.hf import (
    detect_model_type,
    extract_model_size,
    extract_context_length,
    sanitize_model_name,
    detect_special_flags,
    infer_category_dir,
)


class TestDetectModelType:
    def test_ocr_model(self):
        assert detect_model_type("olmOCR-2-7B", "olmocr-repo") == "ocr"

    def test_embedding_model(self):
        assert detect_model_type("Qwen3-Embedding-8B", "qwen/embed") == "embedding"

    def test_reranker_model(self):
        assert detect_model_type("Qwen3-Reranker-8B", "some/reranker") == "reranker"

    def test_reasoning_model(self):
        assert detect_model_type("Phi-4-reasoning-plus", "phi/reasoning") == "reasoning"

    def test_thinking_model(self):
        assert detect_model_type("Qwen3-4B-Thinking", "qwen/think") == "reasoning"

    def test_instruct_default(self):
        assert detect_model_type("Qwen3-4B-Instruct", "qwen/instruct") == "instruct"

    def test_unknown_defaults_instruct(self):
        assert detect_model_type("SomeNewModel-7B", "someone/model") == "instruct"


class TestExtractModelSize:
    def test_simple_size(self):
        assert extract_model_size("llama-7b-instruct") == 7.0

    def test_decimal_size(self):
        assert extract_model_size("SmolLM2-1.7B-Instruct") == 1.7

    def test_largest_size(self):
        # "30b-a3b" should pick the larger 30
        assert extract_model_size("Qwen3-30B-A3B") == 30.0

    def test_no_size(self):
        assert extract_model_size("some-model-name") is None


class TestSanitizeModelName:
    def test_basic(self):
        assert sanitize_model_name("Qwen3-4B-Instruct-Q8_0.gguf") == "qwen3-4b-instruct-q8-0"

    def test_strips_gguf(self):
        assert sanitize_model_name("model.gguf") == "model"

    def test_collapses_hyphens(self):
        assert sanitize_model_name("a--b---c.gguf") == "a-b-c"

    def test_strips_k_xl(self):
        assert sanitize_model_name("Model-UD-Q8_K_XL.gguf") == "model-ud-q8"

    def test_strips_k_l(self):
        assert sanitize_model_name("Model-Q6_K_L.gguf") == "model-q6"

    def test_strips_k_m(self):
        assert sanitize_model_name("Model-Q4_K_M.gguf") == "model-q4"

    def test_strips_bare_k(self):
        assert sanitize_model_name("Model-Q6_K.gguf") == "model-q6"

    def test_preserves_plain_quant(self):
        assert sanitize_model_name("Model-Q8_0.gguf") == "model-q8-0"


class TestDetectSpecialFlags:
    def test_embedding_flag(self):
        flags = detect_special_flags("embed-model", "embedding", "some/repo")
        assert "--embedding" in flags

    def test_reranker_flag(self):
        flags = detect_special_flags("rerank-model", "reranker", "some/repo")
        assert "--reranking" in flags

    def test_phi_reasoning_jinja(self):
        flags = detect_special_flags("phi4-reasoning", "reasoning", "phi/reasoning")
        assert "--jinja" in flags

    def test_olmo_chatml(self):
        flags = detect_special_flags("olmo-7b", "instruct", "allenai/olmo")
        assert "--chat-template chatml" in flags

    def test_plain_instruct_no_flags(self):
        flags = detect_special_flags("qwen3-4b", "instruct", "qwen/instruct")
        assert flags == []


class TestExtractContextLength:
    def test_known_field(self):
        assert extract_context_length({"max_position_embeddings": 131072}) == 131072

    def test_nested_known_field(self):
        assert extract_context_length({"text_config": {"max_position_embeddings": 65536}}) == 65536

    def test_context_key_fallback(self):
        assert extract_context_length({"max_context_length": 262144}) == 262144

    def test_nested_context_key_fallback(self):
        assert extract_context_length({"llm_config": {"sliding_window_context": 128000}}) == 128000

    def test_context_scan_accepts_small_values(self):
        # Context key fallback trusts the source value
        assert extract_context_length({"some_context_thing": 64}) == 64

    def test_no_match(self):
        assert extract_context_length({"hidden_size": 4096, "num_layers": 32}) is None

    def test_known_field_preferred_over_context_scan(self):
        # known field should win even if a 'context' key has a different value
        config = {"max_position_embeddings": 8192, "original_context_length": 4096}
        assert extract_context_length(config) == 8192


class TestInferCategoryDir:
    def test_simple(self):
        assert infer_category_dir("new-model-q8", "instruct") == "instruct/new-model-q8"

    def test_embedding(self):
        assert infer_category_dir("embed-8b-q8", "embedding") == "embedding/embed-8b-q8"
