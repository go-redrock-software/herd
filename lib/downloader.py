"""
Downloader — smart download with lock file for skip/update detection.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from lib.hf import fetch_file_metadata
from lib.lockfile import (
    check_model_status,
    hash_file,
    load_lockfile,
    save_lockfile,
    update_lock_entry,
    verify_and_lock,
)
from lib.registry import Registry


def _is_wildcard(filename: str) -> bool:
    return "*" in filename or "?" in filename


def _get_hf_token() -> Optional[str]:
    """Get HuggingFace auth token from environment or cache."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.exists():
        return token_path.read_text().strip()
    return None


def _throttle_to_curl_rate(mbit: int) -> str:
    """Convert Mbit/s to bytes/s for curl --limit-rate."""
    return str(mbit * 1000000 // 8)


def _build_curl_command(repo: str, file: str, local_dir: str, throttle_mbit: int) -> str:
    """Build a curl download command with bandwidth throttling."""
    url = f"https://huggingface.co/{repo}/resolve/main/{file}"
    out_path = f"{local_dir}/{file}"
    rate = _throttle_to_curl_rate(throttle_mbit)
    token = _get_hf_token()
    auth = f' -H "Authorization: Bearer {token}"' if token else ""
    return (
        f'curl -fL --limit-rate {rate}'
        f'{auth}'
        f' -C - --create-dirs --progress-bar'
        f' -o "{out_path}"'
        f' "{url}"'
    )


def _build_hf_command(repo: str, file: str, local_dir: str, fast: bool = False) -> str:
    """Build an hf download command string.

    When fast=False (default), disables hf-transfer to ensure interrupted
    downloads can resume. When fast=True, uses hf-transfer for maximum speed
    but downloads cannot be resumed if interrupted.
    """
    prefix = "" if fast else "HF_HUB_ENABLE_HF_TRANSFER=0 "
    if _is_wildcard(file):
        return f"{prefix}hf download {repo} --include '{file}' --local-dir \"{local_dir}\""
    return f"{prefix}hf download {repo} {file} --local-dir \"{local_dir}\""


def _resolve_models(
    registry: Registry,
    model_ids: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Resolve which models to process."""
    if model_ids:
        models = [registry.resolve(mid) for mid in model_ids]
        return [m for m in models if m["enabled"]]
    return registry.enabled_models(categories=categories, tags=tags)


def generate_download_commands(
    registry: Registry,
    model_ids: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    fast: bool = False,
) -> List[Dict[str, Any]]:
    """
    Generate hf download commands for models in the registry.

    Only includes models that have repo and file fields.
    Kept for backward compatibility.
    """
    models = _resolve_models(registry, model_ids, categories, tags)

    commands = []
    for model in models:
        repo = model.get("repo")
        file = model.get("file")
        if not repo or not file:
            continue

        model_dir = str(Path(model["path"]).parent)
        local_dir = f"{registry.base_path}/{model_dir}"
        cmd = _build_hf_command(repo, file, local_dir, fast=fast)

        commands.append({
            "model_id": model["id"],
            "command": cmd,
        })

        # Also download mmproj if specified and not already covered by wildcard
        mmproj = model.get("mmproj")
        if mmproj and not _is_wildcard(file):
            mmproj_filename = Path(mmproj).name
            mmproj_dir = f"{registry.base_path}/{Path(mmproj).parent}"
            mmproj_cmd = _build_hf_command(repo, mmproj_filename, mmproj_dir, fast=fast)
            commands.append({
                "model_id": f"{model['id']} (mmproj)",
                "command": mmproj_cmd,
            })

    return commands


def smart_download(
    registry: Registry,
    lock_path: Path,
    model_ids: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    tags: Optional[List[str]] = None,
    dry_run: bool = False,
    fast: bool = False,
    throttle: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Smart download with lock file checks.

    For each model:
    1. Fetch remote metadata (SHA256 + size from HF API)
    2. Check models.lock — if hashes match remote, skip
    3. File exists but not in lock — hash local, compare. Match → lock + skip
    4. File missing or mismatch — download, hash, lock
    5. dry_run — report status without downloading

    Returns list of result dicts with status per model.
    """
    models = _resolve_models(registry, model_ids, categories, tags)
    lock_data = load_lockfile(lock_path)
    results = []
    total = len([m for m in models if m.get("repo") and m.get("file")])
    idx = 0

    for model in models:
        repo = model.get("repo")
        file = model.get("file")
        if not repo or not file:
            continue

        idx += 1
        model_id = model["id"]
        model_dir = str(Path(model["path"]).parent)
        local_dir = Path(f"{registry.base_path}/{model_dir}")

        # Step 1: Fetch remote metadata
        print(f"  [{idx}/{total}] {model_id}: fetching metadata...", end="", flush=True)
        remote_files = fetch_file_metadata(repo, file)

        if not remote_files:
            print(" no metadata (skipping)")
            results.append({"model_id": model_id, "status": "no_metadata"})
            continue

        # Step 2: Check lock
        status = check_model_status(lock_data, model_id, remote_files, local_dir)

        if status == "up_to_date":
            print(" up to date")
            results.append({"model_id": model_id, "status": "up_to_date"})
            continue

        if status == "not_in_lock":
            # Step 3: Hash local files, compare against remote
            print(" verifying local files...", end="", flush=True)
            verify_status, lock_data = verify_and_lock(
                lock_data, model_id, remote_files, local_dir
            )
            if verify_status == "up_to_date":
                print(" matches remote (locked)")
                save_lockfile(lock_path, lock_data)
                results.append({"model_id": model_id, "status": "locked"})
                continue
            # Otherwise falls through to download
            status = verify_status

        # Step 4: Need to download (not_downloaded or update_available)
        if dry_run:
            label = "update available" if status == "update_available" else "not downloaded"
            print(f" {label}")
            results.append({"model_id": model_id, "status": status})
            continue

        label = "updating" if status == "update_available" else "downloading"
        if throttle:
            print(f" {label} (throttled to {throttle} Mbit/s)...")
        else:
            print(f" {label}...")

        # Build download command(s)
        if throttle:
            # Use curl with --limit-rate for each individual file
            cmds = [
                _build_curl_command(repo, rf["file"], str(local_dir), throttle)
                for rf in remote_files
            ]
        else:
            cmds = [_build_hf_command(repo, file, str(local_dir), fast=fast)]

        try:
            last_returncode = 0
            for cmd in cmds:
                r = subprocess.run(
                    cmd, shell=True, stdout=sys.stdout, stderr=sys.stderr,
                )
                if r.returncode != 0:
                    last_returncode = r.returncode
                    break
            if last_returncode != 0:
                results.append({"model_id": model_id, "status": "error", "returncode": last_returncode})
                continue

            # Hash downloaded files and update lock
            downloaded_files = []
            for rf in remote_files:
                local_path = local_dir / rf["file"]
                if local_path.exists():
                    sha = hash_file(local_path)
                    downloaded_files.append({
                        "file": rf["file"],
                        "sha256": sha,
                        "size": local_path.stat().st_size,
                    })

            if downloaded_files:
                update_lock_entry(lock_data, model_id, downloaded_files)
                save_lockfile(lock_path, lock_data)

            results.append({"model_id": model_id, "status": "ok"})

        except Exception as e:
            results.append({"model_id": model_id, "status": "error", "error": str(e)})

        # Handle mmproj downloads (not tracked in lock)
        mmproj = model.get("mmproj")
        if mmproj and not _is_wildcard(file):
            mmproj_filename = Path(mmproj).name
            mmproj_dir = f"{registry.base_path}/{Path(mmproj).parent}"
            if throttle:
                mmproj_cmd = _build_curl_command(repo, mmproj_filename, mmproj_dir, throttle)
            else:
                mmproj_cmd = _build_hf_command(repo, mmproj_filename, mmproj_dir, fast=fast)
            try:
                subprocess.run(
                    mmproj_cmd, shell=True, stdout=sys.stdout, stderr=sys.stderr,
                )
            except Exception:
                pass

    return results


def run_downloads(
    commands: List[Dict[str, Any]],
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """
    Execute download commands (legacy interface).

    Returns list of results with success/failure status.
    """
    total = len(commands)
    results = []
    for i, entry in enumerate(commands, 1):
        if dry_run:
            results.append({"model_id": entry["model_id"], "command": entry["command"], "status": "dry_run"})
            continue

        # Progress header
        bar_width = 30
        filled = int(bar_width * i / total)
        bar = "=" * filled + "-" * (bar_width - filled)
        print(f"\n[{bar}] {i}/{total}  {entry['model_id']}", flush=True)

        try:
            result = subprocess.run(
                entry["command"],
                shell=True,
                stdout=sys.stdout,
                stderr=sys.stderr,
            )
            status = "ok" if result.returncode == 0 else "error"
            results.append({
                "model_id": entry["model_id"],
                "command": entry["command"],
                "status": status,
                "returncode": result.returncode,
            })
        except Exception as e:
            results.append({
                "model_id": entry["model_id"],
                "command": entry["command"],
                "status": "error",
                "error": str(e),
            })

    return results
