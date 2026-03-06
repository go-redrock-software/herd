"""
Registry mutator — modifies per-category YAML files in models/ directory.
"""

import yaml
from pathlib import Path
from typing import Dict, List, Optional


class RegistryMutator:
    """Reads, modifies, and writes back per-category model files."""

    def __init__(self, path: Path):
        self._path = Path(path)
        # Load all category files
        self._categories: Dict[str, Dict] = {}
        for cat_file in sorted(self._path.glob("*.yaml")):
            if cat_file.name.startswith("_"):
                continue
            category = cat_file.stem
            with open(cat_file) as f:
                self._categories[category] = yaml.safe_load(f) or {}

    def _save_category(self, category: str):
        """Write a single category file back to disk."""
        cat_file = self._path / f"{category}.yaml"
        with open(cat_file, 'w') as f:
            yaml.dump(
                self._categories[category], f,
                default_flow_style=False, sort_keys=False,
                width=120, allow_unicode=True,
            )

    def _find_model(self, model_id: str) -> Optional[str]:
        """Find which category file contains a model. Returns category name or None."""
        for category, models in self._categories.items():
            if model_id in models:
                return category
        return None

    def add_model(
        self,
        model_id: str,
        category: str,
        model_path: str,
        repo: str,
        file: str,
        ctx: Optional[int] = None,
        flags: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        mmproj: Optional[str] = None,
    ):
        """Add a new model to the registry."""
        # Check for duplicates across all categories
        existing_cat = self._find_model(model_id)
        if existing_cat is not None:
            raise ValueError(f"Model '{model_id}' already exists in {existing_cat}.yaml")

        entry = {
            "path": model_path,
            "repo": repo,
            "file": file,
        }

        if mmproj:
            entry["mmproj"] = mmproj
        if ctx is not None:
            entry["ctx"] = ctx
        if flags:
            entry["flags"] = flags
        if tags:
            entry["tags"] = tags

        # Create category dict if this is a new category
        if category not in self._categories:
            self._categories[category] = {}

        self._categories[category][model_id] = entry
        self._save_category(category)

    def set_ctx(self, model_id: str, ctx: int):
        """Update a model's context length."""
        category = self._find_model(model_id)
        if category is None:
            raise KeyError(f"Model '{model_id}' not found in registry")
        self._categories[category][model_id]["ctx"] = ctx
        self._save_category(category)

    def set_enabled(self, model_id: str, enabled: bool):
        """Enable or disable a model."""
        category = self._find_model(model_id)
        if category is None:
            raise KeyError(f"Model '{model_id}' not found in registry")

        if enabled:
            # Remove the enabled key entirely (default is True)
            self._categories[category][model_id].pop("enabled", None)
        else:
            self._categories[category][model_id]["enabled"] = False

        self._save_category(category)


# Module-level convenience functions
def add_model(path: Path, **kwargs):
    RegistryMutator(path).add_model(**kwargs)


def set_enabled(path: Path, model_id: str, enabled: bool):
    RegistryMutator(path).set_enabled(model_id, enabled)
