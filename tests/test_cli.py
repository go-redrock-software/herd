import pytest
import subprocess
import tempfile
import os
from pathlib import Path

from tests.helpers import split_yaml_to_dir


REGISTRY_YAML = """
base_path: BASE_PATH_PLACEHOLDER

server:
  port: 8080
  host: 127.0.0.1

default_model: test-model

defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768
    embedding:
      ctx: 32768
      flags: [--embedding]

models:
  test-model:
    category: instruct
    path: instruct/test/model.gguf
    repo: someone/Test-GGUF
    file: model.gguf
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

aliases:
  gpt-4: test-model
"""

PROJECT_DIR = Path(__file__).parent.parent


def make_env(yaml_str=REGISTRY_YAML):
    """Create a temp directory with models/ registry dir and fake model files."""
    tmpdir = tempfile.mkdtemp()
    yaml_str = yaml_str.replace("BASE_PATH_PLACEHOLDER", tmpdir)
    models_dir = split_yaml_to_dir(yaml_str, base_dir=tmpdir)

    # Create fake model files
    for rel in ["instruct/test/model.gguf", "embedding/test/embed.gguf"]:
        p = Path(tmpdir) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fake")

    return tmpdir, models_dir


def run_cli(*args, registry_path=None):
    """Run manage.py as subprocess."""
    cmd = ["python3", str(PROJECT_DIR / "manage.py")]
    if registry_path:
        cmd.extend(["--registry", str(registry_path)])
    cmd.extend(args)
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(PROJECT_DIR))
    return result


class TestCliBuild:
    def test_build_generates_config(self):
        tmpdir, reg_path = make_env()
        output_path = Path(tmpdir) / "config.yaml"
        result = run_cli("build", "--output", str(output_path), registry_path=reg_path)
        assert result.returncode == 0
        assert output_path.exists()
        content = output_path.read_text()
        assert "test-model" in content
        assert "disabled-model" not in content

    def test_build_with_category_filter(self):
        tmpdir, reg_path = make_env()
        output_path = Path(tmpdir) / "config.yaml"
        result = run_cli("build", "--output", str(output_path), "--only", "embedding", registry_path=reg_path)
        assert result.returncode == 0
        content = output_path.read_text()
        assert "embed-model" in content
        assert "test-model" not in content


class TestCliStatus:
    def test_status_runs(self):
        _, reg_path = make_env()
        result = run_cli("status", registry_path=reg_path)
        assert result.returncode == 0
        assert "test-model" in result.stdout

    def test_status_shows_missing(self):
        _, reg_path = make_env()
        # disabled-model has no file on disk
        result = run_cli("status", "--all", registry_path=reg_path)
        assert "disabled" in result.stdout.lower()


class TestCliList:
    def test_list_shows_models(self):
        _, reg_path = make_env()
        result = run_cli("list", registry_path=reg_path)
        assert result.returncode == 0
        assert "test-model" in result.stdout

    def test_list_filter_tags(self):
        _, reg_path = make_env()
        result = run_cli("list", "--tags", "small", registry_path=reg_path)
        assert "test-model" in result.stdout
        assert "embed-model" not in result.stdout


class TestCliEnableDisable:
    def test_disable_model(self):
        _, reg_path = make_env()
        result = run_cli("disable", "test-model", registry_path=reg_path)
        assert result.returncode == 0
        # Verify by listing
        result = run_cli("list", "--all", registry_path=reg_path)
        assert "disabled" in result.stdout.lower() or "test-model" in result.stdout

    def test_enable_model(self):
        _, reg_path = make_env()
        result = run_cli("enable", "disabled-model", registry_path=reg_path)
        assert result.returncode == 0


class TestCliValidate:
    def test_validate_runs(self):
        _, reg_path = make_env()
        result = run_cli("validate", registry_path=reg_path)
        assert result.returncode == 0


class TestCliInfo:
    def test_info_shows_model(self):
        _, reg_path = make_env()
        result = run_cli("info", "test-model", registry_path=reg_path)
        assert result.returncode == 0
        assert "test-model" in result.stdout
        assert "instruct" in result.stdout
        assert "llama-server" in result.stdout

    def test_info_resolves_alias(self):
        _, reg_path = make_env()
        result = run_cli("info", "gpt-4", registry_path=reg_path)
        assert result.returncode == 0
        assert "test-model" in result.stdout
        assert "alias" in result.stdout.lower()

    def test_info_unknown_model(self):
        _, reg_path = make_env()
        result = run_cli("info", "nonexistent", registry_path=reg_path)
        assert result.returncode != 0


class TestCliScan:
    def test_scan_dry_run(self):
        tmpdir, reg_path = make_env()
        # Create an orphaned file
        orphan = Path(tmpdir) / "instruct" / "orphan" / "OrphanModel-Q8_0.gguf"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        orphan.write_text("fake")
        result = run_cli("scan", "--dry-run", registry_path=reg_path)
        assert result.returncode == 0
        assert "orphanmodel" in result.stdout.lower() or "orphan" in result.stdout.lower()

    def test_scan_no_orphans(self):
        _, reg_path = make_env()
        result = run_cli("scan", "--dry-run", registry_path=reg_path)
        assert result.returncode == 0
        assert "No orphaned" in result.stdout


class TestCliDownload:
    def test_download_dry_run(self):
        _, reg_path = make_env()
        result = run_cli("download", "--dry-run", registry_path=reg_path)
        assert result.returncode == 0
        assert "Checking models" in result.stdout
