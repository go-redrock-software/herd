"""
Status and validation — checks registry against disk state.
"""

import glob as globmod
import sys
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from lib.registry import Registry
from lib.hf import fetch_context_length, list_gguf_files


class ModelState(Enum):
    DOWNLOADED = "downloaded"
    MISSING = "missing"
    DISABLED = "disabled"


def _get_file_size(path: Path) -> int:
    """Get total size of a file or glob pattern in bytes."""
    path_str = str(path)
    if "*" in path_str or "?" in path_str:
        return sum(Path(m).stat().st_size for m in globmod.glob(path_str) if Path(m).is_file())
    elif path.exists():
        return path.stat().st_size
    return 0


def _get_dir_size(path: Path) -> int:
    """Get total size of all files in a directory."""
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def get_model_status(registry: Registry) -> List[Dict[str, Any]]:
    """Check each model's state against disk, including file sizes."""
    results = []
    for model in registry.all_models():
        if not model["enabled"]:
            state = ModelState.DISABLED
            size = 0
        else:
            full_path = registry.base_path / model["path"]
            # Support wildcard paths (split GGUFs)
            if "*" in str(full_path) or "?" in str(full_path):
                matches = globmod.glob(str(full_path))
                state = ModelState.DOWNLOADED if matches else ModelState.MISSING
            else:
                state = ModelState.DOWNLOADED if full_path.exists() else ModelState.MISSING

            # Get size of the model's directory (includes mmproj, split parts, etc.)
            if state == ModelState.DOWNLOADED:
                model_dir = registry.base_path / Path(model["path"]).parent
                size = _get_dir_size(model_dir)
            else:
                size = 0

        results.append({
            "id": model["id"],
            "category": model["category"],
            "ctx": model["ctx"],
            "tags": model["tags"],
            "enabled": model["enabled"],
            "state": state,
            "path": model["path"],
            "size": size,
        })
    return results


def _known_paths(registry: Registry) -> set:
    """Collect all file paths the registry knows about (models + mmproj + split parts)."""
    known = set()
    for model in registry.all_models():
        path_str = model["path"]
        if "*" in path_str or "?" in path_str:
            matches = globmod.glob(str(registry.base_path / path_str))
            for m in matches:
                known.add(str(Path(m).relative_to(registry.base_path)))
        else:
            known.add(path_str)
            # If path references a split part (e.g. -00001-of-00008), include all parts
            import re
            split_match = re.search(r'-(\d{5})-of-(\d{5})', path_str)
            if split_match:
                total = int(split_match.group(2))
                for i in range(1, total + 1):
                    part_path = re.sub(r'-\d{5}-of-(\d{5})', f'-{i:05d}-of-\\1', path_str)
                    known.add(part_path)

        # Also track mmproj files
        mmproj = model.get("mmproj")
        if mmproj:
            known.add(mmproj)

        # Also track all gguf files in the model's directory as known
        # (handles split models where download pattern differs from path)
        model_dir = registry.base_path / Path(path_str).parent
        download_file = model.get("file", "")
        if download_file and ("*" in download_file or "?" in download_file):
            # Wildcard download — all gguf files in the dir are from this model
            if model_dir.exists():
                for f in model_dir.glob("*.gguf"):
                    known.add(str(f.relative_to(registry.base_path)))

    return known


def _find_all_gguf_files(base_path: Path) -> set:
    """Find all .gguf files under base_path."""
    found = set()
    for p in base_path.rglob("*.gguf"):
        found.add(str(p.relative_to(base_path)))
    return found


def get_orphaned_files(registry: Registry) -> List[str]:
    """Return list of .gguf files on disk not referenced by the registry."""
    known = _known_paths(registry)
    all_gguf = _find_all_gguf_files(registry.base_path)
    return sorted(f for f in all_gguf if f not in known)


def validate_registry(registry: Registry) -> Dict[str, List[str]]:
    """
    Validate registry for problems.

    Returns dict with keys: errors, warnings, orphaned
    """
    errors = []
    warnings = []

    for model in registry.all_models():
        path_str = model["path"]

        # Check if file exists on disk (only for enabled models)
        if model["enabled"]:
            full_path = registry.base_path / path_str
            if "*" in str(full_path) or "?" in str(full_path):
                if not globmod.glob(str(full_path)):
                    warnings.append(f"{model['id']}: file not found on disk ({path_str})")
            elif not full_path.exists():
                warnings.append(f"{model['id']}: file not found on disk ({path_str})")

        # Check for suspicious model IDs
        if len(model["id"]) > 50:
            errors.append(f"{model['id']}: model ID looks auto-generated (too long)")

    # Validate aliases
    all_ids = {m["id"] for m in registry.all_models()}
    for alias, target in registry.aliases.items():
        if target not in all_ids:
            errors.append(f"alias '{alias}': target '{target}' not found in registry")
        else:
            target_model = registry.resolve(target)
            if not target_model["enabled"]:
                warnings.append(f"alias '{alias}': target '{target}' is disabled")

    orphaned = get_orphaned_files(registry)

    return {
        "errors": errors,
        "warnings": warnings,
        "orphaned": orphaned,
    }


def _check_one_model(model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Check a single model's context length against HuggingFace. Returns result or None if OK."""
    repo = model.get("repo")
    if not repo:
        return None

    actual_ctx = fetch_context_length(repo)
    if actual_ctx is None:
        return {
            "id": model["id"],
            "configured": model["ctx"],
            "actual": None,
            "repo": repo,
            "status": "fetch_failed",
        }

    if actual_ctx != model["ctx"]:
        return {
            "id": model["id"],
            "configured": model["ctx"],
            "actual": actual_ctx,
            "repo": repo,
            "status": "mismatch",
        }

    return None


def check_context_lengths(registry: Registry, max_workers: int = 16) -> List[Dict[str, Any]]:
    """
    Check registry ctx values against actual context lengths from HuggingFace.
    Fetches concurrently for speed.

    Returns list of dicts for models with mismatches or fetch failures:
      {"id": str, "configured": int, "actual": int|None, "status": "mismatch"|"fetch_failed"|"no_repo"}
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    models = [m for m in registry.all_models() if m["enabled"] and m.get("repo")]
    total = len(models)
    done = 0
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_check_one_model, m): m for m in models}
        for future in as_completed(futures):
            done += 1
            sys.stderr.write(f"\r  Checked {done}/{total}")
            sys.stderr.flush()
            result = future.result()
            if result:
                results.append(result)

    sys.stderr.write("\r" + " " * 40 + "\r")
    sys.stderr.flush()
    return results


def _check_one_mmproj(model: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Check a single model's mmproj filename against its HF repo. Returns result or None if OK."""
    mmproj_path = model.get("mmproj")
    repo = model.get("repo")
    if not mmproj_path or not repo:
        return None

    mmproj_filename = Path(mmproj_path).name
    repo_files = list_gguf_files(repo)

    if not repo_files:
        return {
            "id": model["id"],
            "mmproj": mmproj_filename,
            "repo": repo,
            "available": [],
            "status": "fetch_failed",
        }

    repo_mmproj = [f for f in repo_files if "mmproj" in f.lower()]

    if mmproj_filename in repo_files:
        return None  # exact match found

    return {
        "id": model["id"],
        "mmproj": mmproj_filename,
        "repo": repo,
        "available": repo_mmproj,
        "status": "not_found",
    }


def check_mmproj_files(registry: Registry, max_workers: int = 16) -> List[Dict[str, Any]]:
    """
    Check that mmproj filenames in the registry exist in their HF repos.
    Fetches concurrently for speed.

    Returns list of dicts for models with problems:
      {"id": str, "mmproj": str, "repo": str, "available": list, "status": "not_found"|"fetch_failed"}
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    models = [m for m in registry.all_models() if m["enabled"] and m.get("mmproj") and m.get("repo")]
    total = len(models)
    done = 0
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_check_one_mmproj, m): m for m in models}
        for future in as_completed(futures):
            done += 1
            sys.stderr.write(f"\r  Checked {done}/{total}")
            sys.stderr.flush()
            result = future.result()
            if result:
                results.append(result)

    sys.stderr.write("\r" + " " * 40 + "\r")
    sys.stderr.flush()
    return results
