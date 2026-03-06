import hashlib
import tempfile
from pathlib import Path

import pytest

from lib.lockfile import (
    check_model_status,
    hash_file,
    load_lockfile,
    save_lockfile,
    update_lock_entry,
    verify_and_lock,
)


class TestLoadSave:
    def test_load_missing_file(self):
        assert load_lockfile(Path("/nonexistent/models.lock")) == {}

    def test_save_and_load_roundtrip(self):
        with tempfile.NamedTemporaryFile(suffix=".lock", delete=False) as f:
            lock_path = Path(f.name)

        data = {
            "test-model": {
                "files": [{"file": "model.gguf", "sha256": "abc123", "size": 1000}],
                "updated": "2026-02-26T10:30:00Z",
            }
        }
        save_lockfile(lock_path, data)
        loaded = load_lockfile(lock_path)
        assert loaded["test-model"]["files"][0]["sha256"] == "abc123"

    def test_save_includes_header(self):
        with tempfile.NamedTemporaryFile(suffix=".lock", delete=False) as f:
            lock_path = Path(f.name)

        save_lockfile(lock_path, {"m": {"files": [], "updated": "x"}})
        content = lock_path.read_text()
        assert content.startswith("# Auto-generated")

    def test_save_empty_data(self):
        with tempfile.NamedTemporaryFile(suffix=".lock", delete=False) as f:
            lock_path = Path(f.name)

        save_lockfile(lock_path, {})
        loaded = load_lockfile(lock_path)
        assert loaded == {}


class TestHashFile:
    def test_hash_known_content(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"hello world")
            f.flush()
            path = Path(f.name)

        expected = hashlib.sha256(b"hello world").hexdigest()
        assert hash_file(path) == expected

    def test_hash_empty_file(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            path = Path(f.name)

        expected = hashlib.sha256(b"").hexdigest()
        assert hash_file(path) == expected


class TestUpdateLockEntry:
    def test_adds_new_entry(self):
        data = {}
        files = [{"file": "model.gguf", "sha256": "abc", "size": 100}]
        update_lock_entry(data, "test-model", files)
        assert "test-model" in data
        assert data["test-model"]["files"] == files
        assert "updated" in data["test-model"]

    def test_overwrites_existing(self):
        data = {
            "test-model": {
                "files": [{"file": "old.gguf", "sha256": "old", "size": 50}],
                "updated": "old",
            }
        }
        new_files = [{"file": "new.gguf", "sha256": "new", "size": 200}]
        update_lock_entry(data, "test-model", new_files)
        assert data["test-model"]["files"][0]["sha256"] == "new"


class TestCheckModelStatus:
    def _make_remote(self, files):
        return [{"file": f, "sha256": s, "size": z} for f, s, z in files]

    def test_up_to_date(self, tmp_path):
        lock = {
            "m": {
                "files": [{"file": "a.gguf", "sha256": "abc", "size": 100}],
                "updated": "x",
            }
        }
        (tmp_path / "a.gguf").write_bytes(b"x")
        remote = self._make_remote([("a.gguf", "abc", 100)])
        assert check_model_status(lock, "m", remote, tmp_path) == "up_to_date"

    def test_up_to_date_but_file_missing(self, tmp_path):
        """Lock matches remote but file was deleted — should re-download."""
        lock = {
            "m": {
                "files": [{"file": "a.gguf", "sha256": "abc", "size": 100}],
                "updated": "x",
            }
        }
        remote = self._make_remote([("a.gguf", "abc", 100)])
        assert check_model_status(lock, "m", remote, tmp_path) == "not_downloaded"

    def test_update_available_hash_differs(self):
        lock = {
            "m": {
                "files": [{"file": "a.gguf", "sha256": "old", "size": 100}],
                "updated": "x",
            }
        }
        remote = self._make_remote([("a.gguf", "new", 100)])
        assert check_model_status(lock, "m", remote, Path("/tmp")) == "update_available"

    def test_not_in_lock_files_exist(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.gguf").write_bytes(b"data")
            remote = self._make_remote([("a.gguf", "abc", 4)])
            assert check_model_status({}, "m", remote, Path(d)) == "not_in_lock"

    def test_not_downloaded(self):
        with tempfile.TemporaryDirectory() as d:
            remote = self._make_remote([("a.gguf", "abc", 4)])
            assert check_model_status({}, "m", remote, Path(d)) == "not_downloaded"

    def test_split_model_partial_mismatch(self):
        lock = {
            "m": {
                "files": [
                    {"file": "a-00001.gguf", "sha256": "aaa", "size": 100},
                    {"file": "a-00002.gguf", "sha256": "bbb", "size": 100},
                ],
                "updated": "x",
            }
        }
        remote = self._make_remote([
            ("a-00001.gguf", "aaa", 100),
            ("a-00002.gguf", "CHANGED", 100),
        ])
        assert check_model_status(lock, "m", remote, Path("/tmp")) == "update_available"


class TestVerifyAndLock:
    def test_matching_files_get_locked(self):
        with tempfile.TemporaryDirectory() as d:
            content = b"test content"
            (Path(d) / "a.gguf").write_bytes(content)
            sha = hashlib.sha256(content).hexdigest()

            remote = [{"file": "a.gguf", "sha256": sha, "size": len(content)}]
            lock_data = {}
            status, lock_data = verify_and_lock(lock_data, "m", remote, Path(d))

            assert status == "up_to_date"
            assert "m" in lock_data
            assert lock_data["m"]["files"][0]["sha256"] == sha

    def test_mismatched_files_not_locked(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.gguf").write_bytes(b"local content")

            remote = [{"file": "a.gguf", "sha256": "different_hash", "size": 100}]
            lock_data = {}
            status, lock_data = verify_and_lock(lock_data, "m", remote, Path(d))

            assert status == "update_available"
            assert "m" not in lock_data

    def test_missing_file_returns_not_downloaded(self):
        with tempfile.TemporaryDirectory() as d:
            remote = [{"file": "a.gguf", "sha256": "abc", "size": 100}]
            lock_data = {}
            status, lock_data = verify_and_lock(lock_data, "m", remote, Path(d))

            assert status == "not_downloaded"
