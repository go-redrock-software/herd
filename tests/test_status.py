import pytest
import tempfile
import os
from pathlib import Path

from lib.registry import Registry
from unittest.mock import patch

from lib.status import get_model_status, validate_registry, check_context_lengths, ModelState
from lib.hf import fetch_context_length
from tests.helpers import split_yaml_to_dir


def make_temp_registry(models_yaml: str, create_files: list = None):
    """Create a registry with a temp base_path and optionally create model files."""
    tmpdir = tempfile.mkdtemp()
    yaml_str = models_yaml.replace("BASE_PATH_PLACEHOLDER", tmpdir)

    models_dir = split_yaml_to_dir(yaml_str, base_dir=tmpdir)

    # Create model files on disk if requested
    for rel_path in (create_files or []):
        full = Path(tmpdir) / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text("fake gguf")

    return Registry(models_dir), tmpdir


REGISTRY_YAML = """
base_path: BASE_PATH_PLACEHOLDER

server:
  port: 8080
  host: 127.0.0.1

default_model: present-model

defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768

models:
  present-model:
    category: instruct
    path: instruct/present/model.gguf
    repo: someone/Present-GGUF
    file: model.gguf

  missing-model:
    category: instruct
    path: instruct/missing/model.gguf
    repo: someone/Missing-GGUF
    file: model.gguf

  disabled-model:
    category: instruct
    path: instruct/disabled/model.gguf
    repo: someone/Disabled-GGUF
    file: model.gguf
    enabled: false
"""


class TestModelStatus:
    def test_downloaded_model(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=["instruct/present/model.gguf"]
        )
        statuses = get_model_status(reg)
        present = [s for s in statuses if s["id"] == "present-model"][0]
        assert present["state"] == ModelState.DOWNLOADED

    def test_missing_model(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=["instruct/present/model.gguf"]
        )
        statuses = get_model_status(reg)
        missing = [s for s in statuses if s["id"] == "missing-model"][0]
        assert missing["state"] == ModelState.MISSING

    def test_disabled_model(self):
        reg, _ = make_temp_registry(REGISTRY_YAML)
        statuses = get_model_status(reg)
        disabled = [s for s in statuses if s["id"] == "disabled-model"][0]
        assert disabled["state"] == ModelState.DISABLED


class TestValidation:
    def test_missing_file_is_warning(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=["instruct/present/model.gguf"]
        )
        report = validate_registry(reg)
        warnings = [w for w in report["warnings"] if "missing-model" in w]
        assert len(warnings) > 0

    def test_clean_model_no_errors(self):
        reg, _ = make_temp_registry(
            REGISTRY_YAML,
            create_files=[
                "instruct/present/model.gguf",
                "instruct/missing/model.gguf",
                "instruct/disabled/model.gguf",
            ]
        )
        report = validate_registry(reg)
        assert len(report["errors"]) == 0

    def test_orphaned_files_detected(self):
        reg, tmpdir = make_temp_registry(
            REGISTRY_YAML,
            create_files=[
                "instruct/present/model.gguf",
                "instruct/orphaned/unknown.gguf",
            ]
        )
        report = validate_registry(reg)
        orphaned = report.get("orphaned", [])
        assert any("orphaned" in o for o in orphaned)


ALIAS_YAML = """
base_path: BASE_PATH_PLACEHOLDER

defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768

models:
  present-model:
    category: instruct
    path: instruct/present/model.gguf
    repo: someone/Present-GGUF
    file: model.gguf

  disabled-model:
    category: instruct
    path: instruct/disabled/model.gguf
    repo: someone/Disabled-GGUF
    file: model.gguf
    enabled: false

aliases:
  good-alias: present-model
  bad-alias: nonexistent-model
  disabled-alias: disabled-model
"""


class TestAliasValidation:
    def test_missing_alias_target_is_error(self):
        reg, _ = make_temp_registry(
            ALIAS_YAML,
            create_files=["instruct/present/model.gguf"],
        )
        report = validate_registry(reg)
        assert any("bad-alias" in e and "nonexistent-model" in e for e in report["errors"])

    def test_disabled_alias_target_is_warning(self):
        reg, _ = make_temp_registry(
            ALIAS_YAML,
            create_files=["instruct/present/model.gguf"],
        )
        report = validate_registry(reg)
        assert any("disabled-alias" in w for w in report["warnings"])

    def test_valid_alias_no_errors(self):
        reg, _ = make_temp_registry(
            ALIAS_YAML,
            create_files=["instruct/present/model.gguf"],
        )
        report = validate_registry(reg)
        assert not any("good-alias" in e for e in report["errors"])


CTX_CHECK_YAML = """
base_path: BASE_PATH_PLACEHOLDER

defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768

models:
  correct-ctx:
    category: instruct
    path: instruct/correct/model.gguf
    repo: someone/Correct-GGUF
    file: model.gguf
    ctx: 131072

  wrong-ctx:
    category: instruct
    path: instruct/wrong/model.gguf
    repo: someone/Wrong-GGUF
    file: model.gguf
    ctx: 32768

  no-repo:
    category: instruct
    path: instruct/norepo/model.gguf
    file: model.gguf

  disabled-model:
    category: instruct
    path: instruct/disabled/model.gguf
    repo: someone/Disabled-GGUF
    file: model.gguf
    enabled: false
"""


def _mock_fetch_ctx(repo):
    ctxs = {
        "someone/Correct-GGUF": 131072,
        "someone/Wrong-GGUF": 262144,
    }
    return ctxs.get(repo)


class TestCheckContextLengths:
    @patch("lib.status.fetch_context_length", side_effect=_mock_fetch_ctx)
    def test_mismatch_detected(self, mock_fetch):
        reg, _ = make_temp_registry(CTX_CHECK_YAML)
        results = check_context_lengths(reg)
        mismatches = [r for r in results if r["status"] == "mismatch"]
        assert len(mismatches) == 1
        assert mismatches[0]["id"] == "wrong-ctx"
        assert mismatches[0]["configured"] == 32768
        assert mismatches[0]["actual"] == 262144

    @patch("lib.status.fetch_context_length", side_effect=_mock_fetch_ctx)
    def test_correct_ctx_not_reported(self, mock_fetch):
        reg, _ = make_temp_registry(CTX_CHECK_YAML)
        results = check_context_lengths(reg)
        ids = [r["id"] for r in results]
        assert "correct-ctx" not in ids

    @patch("lib.status.fetch_context_length", side_effect=_mock_fetch_ctx)
    def test_no_repo_skipped(self, mock_fetch):
        reg, _ = make_temp_registry(CTX_CHECK_YAML)
        results = check_context_lengths(reg)
        ids = [r["id"] for r in results]
        assert "no-repo" not in ids

    @patch("lib.status.fetch_context_length", side_effect=_mock_fetch_ctx)
    def test_disabled_skipped(self, mock_fetch):
        reg, _ = make_temp_registry(CTX_CHECK_YAML)
        results = check_context_lengths(reg)
        ids = [r["id"] for r in results]
        assert "disabled-model" not in ids

    @patch("lib.status.fetch_context_length", return_value=None)
    def test_fetch_failure_reported(self, mock_fetch):
        reg, _ = make_temp_registry(CTX_CHECK_YAML)
        results = check_context_lengths(reg)
        failures = [r for r in results if r["status"] == "fetch_failed"]
        assert len(failures) >= 1
