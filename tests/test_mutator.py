import pytest
import yaml
import tempfile
from pathlib import Path

from lib.registry import Registry
from lib.mutator import add_model, set_enabled, RegistryMutator
from tests.helpers import split_yaml_to_dir


BASE_YAML = """
base_path: /tmp/models

server:
  port: 8080
  host: 127.0.0.1

default_model: existing-model

defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768

models:
  existing-model:
    category: instruct
    path: instruct/existing/model.gguf
    repo: someone/Existing-GGUF
    file: model.gguf
"""


def make_registry_dir(yaml_str=BASE_YAML):
    models_dir = split_yaml_to_dir(yaml_str)
    return models_dir


class TestAddModel:
    def test_add_new_model(self):
        models_dir = make_registry_dir()
        mutator = RegistryMutator(models_dir)
        mutator.add_model(
            model_id="new-model",
            category="instruct",
            model_path="instruct/new/model.gguf",
            repo="someone/New-GGUF",
            file="model.gguf",
        )
        # Reload and verify
        reg = Registry(models_dir)
        assert "new-model" in [m["id"] for m in reg.all_models()]

    def test_add_model_with_overrides(self):
        models_dir = make_registry_dir()
        mutator = RegistryMutator(models_dir)
        mutator.add_model(
            model_id="custom-model",
            category="instruct",
            model_path="instruct/custom/model.gguf",
            repo="someone/Custom-GGUF",
            file="model.gguf",
            ctx=16384,
            flags=["--jinja"],
            tags=["small", "fast"],
        )
        reg = Registry(models_dir)
        model = reg.resolve("custom-model")
        assert model["ctx"] == 16384
        assert "--jinja" in model["flags"]
        assert "small" in model["tags"]

    def test_add_duplicate_raises(self):
        models_dir = make_registry_dir()
        mutator = RegistryMutator(models_dir)
        with pytest.raises(ValueError, match="already exists"):
            mutator.add_model(
                model_id="existing-model",
                category="instruct",
                model_path="instruct/existing/model.gguf",
                repo="someone/Existing-GGUF",
                file="model.gguf",
            )

    def test_preserves_existing_models(self):
        models_dir = make_registry_dir()
        mutator = RegistryMutator(models_dir)
        mutator.add_model(
            model_id="new-model",
            category="instruct",
            model_path="instruct/new/model.gguf",
            repo="someone/New-GGUF",
            file="model.gguf",
        )
        reg = Registry(models_dir)
        ids = [m["id"] for m in reg.all_models()]
        assert "existing-model" in ids

    def test_add_to_new_category_creates_file(self):
        models_dir = make_registry_dir()
        mutator = RegistryMutator(models_dir)
        mutator.add_model(
            model_id="embed-model",
            category="embedding",
            model_path="embedding/test/embed.gguf",
            repo="someone/Embed-GGUF",
            file="embed.gguf",
        )
        assert (models_dir / "embedding.yaml").exists()
        reg = Registry(models_dir)
        model = reg.resolve("embed-model")
        assert model["category"] == "embedding"


class TestSetEnabled:
    def test_disable_model(self):
        models_dir = make_registry_dir()
        mutator = RegistryMutator(models_dir)
        mutator.set_enabled("existing-model", False)
        reg = Registry(models_dir)
        model = reg.resolve("existing-model")
        assert model["enabled"] is False

    def test_enable_model(self):
        # First disable, then re-enable
        models_dir = make_registry_dir()
        mutator = RegistryMutator(models_dir)
        mutator.set_enabled("existing-model", False)
        mutator.set_enabled("existing-model", True)
        reg = Registry(models_dir)
        model = reg.resolve("existing-model")
        assert model["enabled"] is True

    def test_set_enabled_unknown_model_raises(self):
        models_dir = make_registry_dir()
        mutator = RegistryMutator(models_dir)
        with pytest.raises(KeyError):
            mutator.set_enabled("nonexistent", False)
