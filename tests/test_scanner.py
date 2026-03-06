import pytest
import tempfile
from pathlib import Path

from lib.registry import Registry
from lib.scanner import scan_orphaned
from tests.helpers import split_yaml_to_dir


def make_temp_registry(models_yaml: str, create_files: list = None):
    tmpdir = tempfile.mkdtemp()
    yaml_str = models_yaml.replace("BASE_PATH_PLACEHOLDER", tmpdir)

    models_dir = split_yaml_to_dir(yaml_str, base_dir=tmpdir)

    for rel_path in (create_files or []):
        full = Path(tmpdir) / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("fake gguf")

    return Registry(models_dir), tmpdir


REGISTRY_YAML = """
base_path: BASE_PATH_PLACEHOLDER

defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768
    embedding:
      ctx: 32768
      flags: [--embedding]

models:
  known-model:
    category: instruct
    path: instruct/known/model.gguf
    repo: someone/Known-GGUF
    file: model.gguf
"""


class TestScanOrphaned:
    def test_no_orphans_returns_empty(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=["instruct/known/model.gguf"],
        )
        assert scan_orphaned(reg) == []

    def test_finds_orphaned_gguf(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=[
                "instruct/known/model.gguf",
                "instruct/new-model/NewModel-Q8_0.gguf",
            ],
        )
        proposals = scan_orphaned(reg)
        assert len(proposals) == 1
        assert proposals[0]["file"] == "NewModel-Q8_0.gguf"

    def test_infers_category_from_directory(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=[
                "instruct/known/model.gguf",
                "embedding/orphan/SomeEmbed-Q8_0.gguf",
            ],
        )
        proposals = scan_orphaned(reg)
        assert len(proposals) == 1
        assert proposals[0]["category"] == "embedding"

    def test_infers_ctx_from_category_defaults(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=[
                "instruct/known/model.gguf",
                "embedding/orphan/SomeEmbed-Q8_0.gguf",
            ],
        )
        proposals = scan_orphaned(reg)
        assert proposals[0]["ctx"] == 32768

    def test_skips_mmproj_files(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=[
                "instruct/known/model.gguf",
                "instruct/vision/model.gguf",
                "instruct/vision/mmproj-f16.gguf",
            ],
        )
        proposals = scan_orphaned(reg)
        ids = [p["id"] for p in proposals]
        assert not any("mmproj" in i for i in ids)

    def test_generates_sanitized_model_id(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=[
                "instruct/known/model.gguf",
                "instruct/new/Some-Model_V2-Q8_0.gguf",
            ],
        )
        proposals = scan_orphaned(reg)
        model_id = proposals[0]["id"]
        # Should be lowercase, no special chars
        assert model_id == model_id.lower()
        assert " " not in model_id

    def test_falls_back_to_filename_detection(self):
        """When directory doesn't match a known category, use filename detection."""
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=[
                "instruct/known/model.gguf",
                "misc/bge-embed-v2-Q8_0.gguf",
            ],
        )
        proposals = scan_orphaned(reg)
        assert len(proposals) == 1
        assert proposals[0]["category"] == "embedding"
