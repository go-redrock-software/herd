import pytest
import tempfile
from pathlib import Path

from lib.registry import Registry
from lib.downloader import generate_download_commands, _build_curl_command, _throttle_to_curl_rate
from tests.helpers import make_registry_from_yaml


REGISTRY_YAML = """
base_path: /Volumes/X10/models

server:
  port: 8080
  host: 127.0.0.1

default_model: simple-model

defaults:
  gpu_layers: 99
  categories:
    instruct:
      ctx: 32768

models:
  simple-model:
    category: instruct
    path: instruct/simple/model.gguf
    repo: someone/Simple-GGUF
    file: model.gguf

  wildcard-model:
    category: instruct
    path: instruct/wildcard/model-00001-of-00003.gguf
    repo: someone/Split-GGUF
    file: "*.gguf"

  no-repo-model:
    category: instruct
    path: instruct/local/model.gguf

  disabled-model:
    category: instruct
    path: instruct/disabled/model.gguf
    repo: someone/Disabled-GGUF
    file: model.gguf
    enabled: false
"""


def make_registry(yaml_str=REGISTRY_YAML):
    return make_registry_from_yaml(yaml_str)


class TestGenerateCommands:
    def test_simple_download_command(self):
        reg = make_registry()
        cmds = generate_download_commands(reg)
        simple = [c for c in cmds if c["model_id"] == "simple-model"]
        assert len(simple) == 1
        assert "someone/Simple-GGUF" in simple[0]["command"]
        assert "model.gguf" in simple[0]["command"]

    def test_wildcard_uses_include(self):
        reg = make_registry()
        cmds = generate_download_commands(reg)
        wild = [c for c in cmds if c["model_id"] == "wildcard-model"]
        assert len(wild) == 1
        assert "--include" in wild[0]["command"]
        assert "*.gguf" in wild[0]["command"]

    def test_skips_models_without_repo(self):
        reg = make_registry()
        cmds = generate_download_commands(reg)
        no_repo = [c for c in cmds if c["model_id"] == "no-repo-model"]
        assert len(no_repo) == 0

    def test_skips_disabled_models(self):
        reg = make_registry()
        cmds = generate_download_commands(reg)
        disabled = [c for c in cmds if c["model_id"] == "disabled-model"]
        assert len(disabled) == 0

    def test_local_dir_uses_base_path(self):
        reg = make_registry()
        cmds = generate_download_commands(reg)
        simple = [c for c in cmds if c["model_id"] == "simple-model"][0]
        assert "/Volumes/X10/models/instruct/simple" in simple["command"]

    def test_filter_specific_model(self):
        reg = make_registry()
        cmds = generate_download_commands(reg, model_ids=["simple-model"])
        assert len(cmds) == 1
        assert cmds[0]["model_id"] == "simple-model"


class TestThrottle:
    def test_throttle_to_curl_rate_900mbit(self):
        assert _throttle_to_curl_rate(900) == "112500000"

    def test_throttle_to_curl_rate_100mbit(self):
        assert _throttle_to_curl_rate(100) == "12500000"

    def test_build_curl_command_basic(self, monkeypatch):
        monkeypatch.setattr("lib.downloader._get_hf_token", lambda: None)
        cmd = _build_curl_command("author/Repo-GGUF", "model.gguf", "/tmp/models", 900)
        assert "curl -fL" in cmd
        assert "--limit-rate 112500000" in cmd
        assert "-C -" in cmd
        assert "/tmp/models/model.gguf" in cmd
        assert "https://huggingface.co/author/Repo-GGUF/resolve/main/model.gguf" in cmd

    def test_build_curl_command_with_auth(self, monkeypatch):
        monkeypatch.setattr("lib.downloader._get_hf_token", lambda: "hf_test_token")
        cmd = _build_curl_command("author/Repo-GGUF", "model.gguf", "/tmp/models", 900)
        assert "Authorization: Bearer hf_test_token" in cmd

    def test_build_curl_command_no_auth(self, monkeypatch):
        monkeypatch.setattr("lib.downloader._get_hf_token", lambda: None)
        cmd = _build_curl_command("author/Repo-GGUF", "model.gguf", "/tmp/models", 900)
        assert "Authorization" not in cmd
