"""
Scanner — finds orphaned GGUFs and proposes registry entries.
"""

from pathlib import Path
from typing import Any, Dict, List

from lib.registry import Registry
from lib.status import get_orphaned_files
from lib.hf import detect_model_type, sanitize_model_name


def scan_orphaned(registry: Registry) -> List[Dict[str, Any]]:
    """
    Find orphaned GGUFs and generate proposed registry entries.

    Returns a list of dicts with keys: id, category, path, file
    """
    orphaned = get_orphaned_files(registry)
    cat_defaults = registry._category_defaults
    known_categories = set(cat_defaults.keys())

    proposals = []
    for rel_path in orphaned:
        filename = Path(rel_path).name

        # Skip mmproj files — they're auxiliary, not standalone models
        if "mmproj" in filename.lower():
            continue

        # Infer category from directory structure first
        parts = Path(rel_path).parts
        category = None
        if len(parts) >= 2 and parts[0] in known_categories:
            category = parts[0]

        # Fall back to filename-based detection
        if not category:
            category = detect_model_type(filename, "")

        model_id = sanitize_model_name(filename)

        # Get default ctx from category
        ctx = cat_defaults.get(category, {}).get("ctx", 32768)

        proposals.append({
            "id": model_id,
            "category": category,
            "path": rel_path,
            "file": filename,
            "ctx": ctx,
        })

    return proposals
