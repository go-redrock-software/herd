"""
HuggingFace integration and model detection utilities.
"""

import fnmatch
import os
import re
from typing import Dict, List, Optional

import requests


def _hf_headers() -> Dict[str, str]:
    """Build auth headers if HF_TOKEN is set."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


# Model type detection patterns — checked in priority order
MODEL_PATTERNS = {
    'ocr': [r'ocr', r'olmocr', r'nanonets', r'donut', r'trocr', r'got-ocr', r'chandra'],
    'embedding': [r'embed', r'bge-(?!rerank)', r'e5-', r'gte-', r'instructor', r'sentence', r'nomic-embed'],
    'reranker': [r'rerank', r'bge-reranker', r'cohere-rerank'],
    'reasoning': [r'reasoning', r'thinking', r'cot', r'chain-of-thought', r'\br1\b', r'-r1-', r'qwq'],
}


def detect_model_type(filename: str, repo: str) -> str:
    """Detect model type from filename and repo name."""
    combined = f"{filename} {repo}".lower()
    for model_type, patterns in MODEL_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, combined, re.IGNORECASE):
                return model_type
    return "instruct"


def extract_model_size(name: str) -> Optional[float]:
    """Extract model size in billions from name (e.g., '7b' -> 7.0)."""
    matches = re.findall(r'(\d+\.?\d*)[b\s](?!it)', name, re.IGNORECASE)
    if matches:
        return max(float(m) for m in matches)
    return None


def sanitize_model_name(name: str) -> str:
    """Create a clean model ID from a filename."""
    name = re.sub(r'\.gguf$', '', name, flags=re.IGNORECASE)
    name = re.sub(r'-GGUF$', '', name, flags=re.IGNORECASE)
    name = name.lower()
    name = re.sub(r'[^a-z0-9\-]', '-', name)
    # Shorten K-quant suffixes: Q8_K_XL -> q8, Q6_K_L -> q6, Q5_K_M -> q5, Q6_K -> q6
    name = re.sub(r'(q\d+)-(k-xl|k-xl|k-l|k-m|k)\b', r'\1', name)
    name = re.sub(r'-+', '-', name)
    return name.strip('-')


def detect_special_flags(model_id: str, model_type: str, repo: str) -> List[str]:
    """Detect special llama-server flags needed for this model."""
    flags = []
    lower_id = model_id.lower()
    lower_repo = repo.lower()

    if model_type == 'embedding':
        flags.append('--embedding')
    if model_type == 'reranker':
        flags.append('--reranking')
    if 'phi' in lower_id and 'reasoning' in lower_id:
        flags.append('--jinja')
    if 'olmo' in lower_id or 'olmo' in lower_repo:
        flags.append('--chat-template chatml')

    return flags


def infer_category_dir(model_id: str, category: str) -> str:
    """Infer the directory path for a model: category/model_id."""
    return f"{category}/{model_id}"


def validate_hf_repo(repo: str) -> bool:
    """Check if a HuggingFace repository exists."""
    try:
        r = requests.get(f"https://huggingface.co/api/models/{repo}", headers=_hf_headers(), timeout=10)
        return r.status_code == 200
    except Exception:
        return False


def _fetch_raw_config(repo: str, filename: str) -> Optional[Dict]:
    """Fetch a single file from a HuggingFace repository."""
    try:
        r = requests.get(f"https://huggingface.co/{repo}/raw/main/{filename}", headers=_hf_headers(), timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def _fetch_model_info(repo: str) -> Optional[Dict]:
    """Fetch model info from the HuggingFace API."""
    try:
        r = requests.get(f"https://huggingface.co/api/models/{repo}", headers=_hf_headers(), timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def fetch_base_model(repo: str) -> Optional[str]:
    """Get the base model repo from a HuggingFace model's card data."""
    info = _fetch_model_info(repo)
    if not info:
        return None
    base = info.get("cardData", {}).get("base_model")
    if isinstance(base, list) and base:
        return base[0]
    if isinstance(base, str) and base:
        return base
    return None


def fetch_context_length(repo: str) -> Optional[int]:
    """Fetch the actual context length for a model from HuggingFace.

    Tries in order:
    1. GGUF metadata from the HF API (source of truth — read from the GGUF file)
    2. config.json from the repo itself
    3. config.json from the base model (for GGUF repos without config.json)
    """
    # Fetch model info — gives us GGUF metadata and base_model in one call
    info = _fetch_model_info(repo)
    if info:
        # Best source: GGUF metadata (parsed from the actual file)
        gguf = info.get("gguf")
        if isinstance(gguf, dict):
            ctx = gguf.get("context_length")
            if isinstance(ctx, int) and ctx >= 512:
                return ctx

    # Try config.json from the repo
    config = _fetch_raw_config(repo, "config.json")
    if config:
        ctx = extract_context_length(config)
        if ctx:
            return ctx

    # Try the base model's config.json
    if info:
        base = info.get("cardData", {}).get("base_model")
        if isinstance(base, list) and base:
            base = base[0]
        if isinstance(base, str) and base:
            config = _fetch_raw_config(base, "config.json")
            if config:
                ctx = extract_context_length(config)
                if ctx:
                    return ctx

    return None


def fetch_hf_config(repo: str, filename: str = "config.json") -> Optional[Dict]:
    """Fetch config.json from a HuggingFace repository.

    Falls back to the base model's config if the repo (e.g. a GGUF repo) doesn't have one.
    """
    config = _fetch_raw_config(repo, filename)
    if config:
        return config

    base = fetch_base_model(repo)
    if base:
        return _fetch_raw_config(base, filename)

    return None


def extract_context_length(config: Dict) -> Optional[int]:
    """Extract context length from a model config.json, including nested configs.

    Strategy:
    1. Check known field names (highest confidence)
    2. Scan all fields containing 'context' as fallback
    """
    known_fields = ['max_position_embeddings', 'max_sequence_length', 'n_positions',
                    'n_ctx', 'model_max_length', 'seq_length', 'context_length']

    def _check_fields(d: Dict, fields: List[str]) -> Optional[int]:
        for field in fields:
            val = d.get(field)
            if isinstance(val, int) and 512 <= val <= 1_000_000:
                return val
        return None

    def _scan_context_keys(d: Dict) -> Optional[int]:
        """Scan for any key containing 'context' with a plausible int value."""
        for this_key, val in d.items():
            if 'context' in this_key.lower() and isinstance(val, int):
                return val
        return None

    # Search top-level known fields first
    result = _check_fields(config, known_fields)
    if result:
        return result

    # Search nested dicts for known fields
    for key, sub in config.items():
        if isinstance(sub, dict):
            result = _check_fields(sub, known_fields)
            if result:
                return result

    # Fallback: scan top-level for any key containing 'context'
    result = _scan_context_keys(config)
    if result:
        return result

    # Fallback: scan nested dicts for any key containing 'context'
    for key, sub in config.items():
        if isinstance(sub, dict):
            result = _scan_context_keys(sub)
            if result:
                return result

    return None


def _fetch_repo_tree(repo: str, timeout: int = 15) -> List[Dict]:
    """Fetch full recursive file tree from a HuggingFace repo."""
    try:
        r = requests.get(
            f"https://huggingface.co/api/models/{repo}/tree/main",
            params={"recursive": "true"},
            headers=_hf_headers(),
            timeout=timeout,
        )
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return []


def list_gguf_files(repo: str) -> List[str]:
    """List all GGUF files in a HuggingFace repository."""
    entries = _fetch_repo_tree(repo, timeout=10)
    return sorted(
        f['path'] for f in entries
        if isinstance(f, dict) and f.get('path', '').endswith('.gguf')
    )


def fetch_file_metadata(repo: str, filename: str) -> List[Dict]:
    """
    Fetch LFS SHA256 and size for file(s) in a HuggingFace repo.

    For exact filenames, returns metadata for that single file.
    For wildcard patterns (split GGUFs), returns metadata for all matching files.
    Matches against both full path and basename to handle subdirectories.

    Returns list of dicts: [{"file": "name.gguf", "sha256": "abc...", "size": 12345}, ...]
    Returns empty list on error or if no files match.
    """
    entries = _fetch_repo_tree(repo)
    if not entries:
        return []

    is_wildcard = "*" in filename or "?" in filename
    results = []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path", "")
        if not path.endswith(".gguf"):
            continue

        basename = path.rsplit("/", 1)[-1]
        if is_wildcard:
            if not (fnmatch.fnmatch(path, filename) or fnmatch.fnmatch(basename, filename)):
                continue
        else:
            if path != filename and basename != filename:
                continue

        lfs = entry.get("lfs")
        if lfs and "oid" in lfs:
            sha256 = lfs["oid"]
            size = lfs.get("size", entry.get("size", 0))
        else:
            # Non-LFS file — no SHA256 available
            continue

        results.append({
            "file": path,
            "sha256": sha256,
            "size": size,
        })

    return sorted(results, key=lambda x: x["file"])


def find_mmproj_files(repo: str) -> List[str]:
    """Find mmproj GGUF files in a HuggingFace repository."""
    all_files = list_gguf_files(repo)
    return [f for f in all_files if 'mmproj' in f.lower()]


def pick_best_mmproj(mmproj_files: List[str]) -> Optional[str]:
    """Pick the best mmproj file, preferring F16 > Q8_0 > BF16 > F32."""
    if not mmproj_files:
        return None
    if len(mmproj_files) == 1:
        return mmproj_files[0]
    # Preference order — use boundary-aware matching to avoid BF16 matching F16
    for pattern in ['-F16', '-f16', '.f16', '_F16', 'Q8_0', 'q8_0', 'BF16', 'bf16']:
        for f in mmproj_files:
            if pattern in f:
                return f
    return mmproj_files[0]
