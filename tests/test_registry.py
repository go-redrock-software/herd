import pytest
import yaml
import tempfile
from pathlib import Path

from lib.registry import Registry
from tests.helpers import make_registry_from_yaml


MINIMAL_YAML = """
base_path: /tmp/models

server:
  port: 8080
  host: 127.0.0.1

default_model: test-model

defaults:
  gpu_layers: 99
  categories:
    embedding:
      ctx: 32768
      flags: [--embedding]
    reranker:
      ctx: 40960
      flags: [--reranking, --batch-size 8192, --ubatch-size 8192]
    reasoning:
      ctx: 32768
    instruct:
      ctx: 32768
    ocr:
      ctx: 131072

models:
  test-model:
    category: instruct
    path: instruct/test/model.gguf
    repo: someone/Test-GGUF
    file: model.gguf
    ctx: 16384
    tags: [small]

  embed-model:
    category: embedding
    path: embedding/test/embed.gguf
    repo: someone/Embed-GGUF
    file: embed.gguf

  disabled-model:
    category: instruct
    path: instruct/disabled/model.gguf
    repo: someone/Disabled-GGUF
    file: model.gguf
    enabled: false

  reranker-with-extra:
    category: reranker
    path: reranker/test/reranker.gguf
    repo: someone/Reranker-GGUF
    file: reranker.gguf
    flags: [--extra-flag]

  override-model:
    category: reranker
    path: reranker/test/override.gguf
    repo: someone/Override-GGUF
    file: override.gguf
    flags_override: [--only-this]

aliases:
  gpt-4: test-model
  my-embedder: embed-model
"""


def make_registry(yaml_str=MINIMAL_YAML):
    """Helper to create a Registry from a YAML string."""
    return make_registry_from_yaml(yaml_str)


class TestRegistryLoading:
    def test_loads_models(self):
        reg = make_registry()
        assert len(reg.all_models()) == 5

    def test_base_path(self):
        reg = make_registry()
        assert reg.base_path == Path("/tmp/models")

    def test_server_config(self):
        reg = make_registry()
        assert reg.server == {"port": 8080, "host": "127.0.0.1"}

    def test_default_model(self):
        reg = make_registry()
        assert reg.default_model == "test-model"


class TestDefaultsCascade:
    def test_model_ctx_overrides_category(self):
        reg = make_registry()
        model = reg.resolve("test-model")
        assert model["ctx"] == 16384  # model override, not instruct default 32768

    def test_category_ctx_inherited(self):
        reg = make_registry()
        model = reg.resolve("embed-model")
        assert model["ctx"] == 32768  # from embedding defaults

    def test_global_gpu_layers_inherited(self):
        reg = make_registry()
        model = reg.resolve("test-model")
        assert model["gpu_layers"] == 99

    def test_category_flags_inherited(self):
        reg = make_registry()
        model = reg.resolve("embed-model")
        assert "--embedding" in model["flags"]

    def test_flags_merge_category_and_model(self):
        reg = make_registry()
        model = reg.resolve("reranker-with-extra")
        assert "--reranking" in model["flags"]
        assert "--batch-size 8192" in model["flags"]
        assert "--extra-flag" in model["flags"]

    def test_flags_override_replaces_entirely(self):
        reg = make_registry()
        model = reg.resolve("override-model")
        assert model["flags"] == ["--only-this"]
        assert "--reranking" not in model["flags"]


class TestSamplingCascade:
    def test_global_sampling_inherited(self):
        yaml_str = """
base_path: /tmp/models
defaults:
  gpu_layers: 99
  sampling:
    temperature: 0.7
    top_p: 0.9
  categories:
    instruct:
      ctx: 32768
models:
  test-model:
    category: instruct
    path: instruct/test/model.gguf
"""
        reg = make_registry(yaml_str)
        model = reg.resolve("test-model")
        assert model["sampling"]["temperature"] == 0.7
        assert model["sampling"]["top_p"] == 0.9

    def test_category_sampling_overrides_global(self):
        yaml_str = """
base_path: /tmp/models
defaults:
  gpu_layers: 99
  sampling:
    temperature: 0.7
    top_p: 0.9
  categories:
    reasoning:
      ctx: 32768
      sampling:
        temperature: 0.6
        top_p: 0.95
models:
  think-model:
    category: reasoning
    path: reasoning/test/model.gguf
"""
        reg = make_registry(yaml_str)
        model = reg.resolve("think-model")
        assert model["sampling"]["temperature"] == 0.6
        assert model["sampling"]["top_p"] == 0.95

    def test_model_sampling_overrides_category(self):
        yaml_str = """
base_path: /tmp/models
defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768
      sampling:
        temperature: 0.7
        top_p: 0.9
models:
  custom-model:
    category: instruct
    path: instruct/test/model.gguf
    sampling:
      temperature: 0.15
"""
        reg = make_registry(yaml_str)
        model = reg.resolve("custom-model")
        assert model["sampling"]["temperature"] == 0.15
        assert model["sampling"]["top_p"] == 0.9  # inherited from category

    def test_per_key_independent_override(self):
        yaml_str = """
base_path: /tmp/models
defaults:
  gpu_layers: 99
  sampling:
    temperature: 0.7
    top_p: 0.9
    top_k: 40
  categories:
    instruct:
      ctx: 32768
      sampling:
        top_p: 0.8
models:
  test-model:
    category: instruct
    path: instruct/test/model.gguf
    sampling:
      temperature: 0.3
"""
        reg = make_registry(yaml_str)
        model = reg.resolve("test-model")
        assert model["sampling"]["temperature"] == 0.3  # from model
        assert model["sampling"]["top_p"] == 0.8  # from category
        assert model["sampling"]["top_k"] == 40  # from global

    def test_none_removes_inherited_param(self):
        yaml_str = """
base_path: /tmp/models
defaults:
  gpu_layers: 99
  sampling:
    temperature: 0.7
    top_p: 0.9
  categories:
    instruct:
      ctx: 32768
models:
  test-model:
    category: instruct
    path: instruct/test/model.gguf
    sampling:
      top_p: null
"""
        reg = make_registry(yaml_str)
        model = reg.resolve("test-model")
        assert model["sampling"]["temperature"] == 0.7
        assert "top_p" not in model["sampling"]

    def test_embedding_has_empty_sampling(self):
        reg = make_registry()
        model = reg.resolve("embed-model")
        assert model["sampling"] == {}

    def test_reranker_has_empty_sampling(self):
        reg = make_registry()
        model = reg.resolve("reranker-with-extra")
        assert model["sampling"] == {}

    def test_no_sampling_yields_empty_dict(self):
        yaml_str = """
base_path: /tmp/models
defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768
models:
  test-model:
    category: instruct
    path: instruct/test/model.gguf
"""
        reg = make_registry(yaml_str)
        model = reg.resolve("test-model")
        assert model["sampling"] == {}


class TestFiltering:
    def test_enabled_models_excludes_disabled(self):
        reg = make_registry()
        enabled = reg.enabled_models()
        ids = [m["id"] for m in enabled]
        assert "disabled-model" not in ids
        assert "test-model" in ids

    def test_filter_by_category(self):
        reg = make_registry()
        models = reg.enabled_models(categories=["embedding"])
        assert len(models) == 1
        assert models[0]["id"] == "embed-model"

    def test_filter_by_tag(self):
        reg = make_registry()
        models = reg.enabled_models(tags=["small"])
        assert len(models) == 1
        assert models[0]["id"] == "test-model"

    def test_exclude_category(self):
        reg = make_registry()
        models = reg.enabled_models(exclude_categories=["instruct"])
        ids = [m["id"] for m in models]
        assert "test-model" not in ids
        assert "embed-model" in ids

    def test_include_disabled_with_all_flag(self):
        reg = make_registry()
        models = reg.all_models()
        ids = [m["id"] for m in models]
        assert "disabled-model" in ids


class TestAliases:
    def test_aliases_loaded(self):
        reg = make_registry()
        assert reg.aliases == {"gpt-4": "test-model", "my-embedder": "embed-model"}

    def test_resolve_alias(self):
        reg = make_registry()
        assert reg.resolve_alias("gpt-4") == "test-model"

    def test_resolve_alias_not_found(self):
        reg = make_registry()
        assert reg.resolve_alias("nonexistent") is None

    def test_no_aliases_section(self):
        yaml_str = """
base_path: /tmp/models
defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768
models:
  test-model:
    category: instruct
    path: instruct/test/model.gguf
"""
        reg = make_registry(yaml_str)
        assert reg.aliases == {}
