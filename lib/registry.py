"""
Model registry — loads models/ directory and resolves cascading defaults.
"""

import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional


class Registry:
    def __init__(self, path: Path):
        """Load registry from a models/ directory.

        Expected structure:
            models/
                _defaults.yaml   — global config (base_path, server, defaults, aliases)
                instruct.yaml    — category models (flat dict)
                embedding.yaml
                ...

        Files prefixed with _ are config, not category files.
        """
        path = Path(path)
        self._path = path

        # Load global config
        defaults_file = path / "_defaults.yaml"
        with open(defaults_file) as f:
            data = yaml.safe_load(f)

        self._data = data
        self.base_path = Path(data["base_path"])
        self.server = data.get("server", {})
        self.default_model = data.get("default_model")
        self._defaults = data.get("defaults", {})
        self._category_defaults = self._defaults.get("categories", {})
        self._aliases = data.get("aliases", {})

        # Load all category files (*.yaml excluding _*.yaml)
        self._models = {}
        for cat_file in sorted(path.glob("*.yaml")):
            if cat_file.name.startswith("_"):
                continue
            category = cat_file.stem
            with open(cat_file) as f:
                models = yaml.safe_load(f) or {}
            for model_id, model_data in models.items():
                if model_id in self._models:
                    raise ValueError(
                        f"Duplicate model '{model_id}' in {cat_file.name} "
                        f"(already in {self._models[model_id].get('_source')})"
                    )
                model_data["category"] = category
                model_data["_source"] = cat_file.name
                self._models[model_id] = model_data

    def _resolve_model(self, model_id: str) -> Dict[str, Any]:
        """Resolve a single model's config by merging defaults."""
        raw = self._models[model_id]
        category = raw.get("category", "instruct")
        cat_defaults = self._category_defaults.get(category, {})

        # Resolve ctx: model → category → 32768
        ctx = raw.get("ctx", cat_defaults.get("ctx", 32768))

        # Resolve gpu_layers: model → global
        gpu_layers = raw.get("gpu_layers", self._defaults.get("gpu_layers", 99))

        # Resolve flags: merge or override
        if "flags_override" in raw:
            flags = list(raw["flags_override"])
        else:
            global_flags = list(self._defaults.get("flags", []))
            cat_flags = list(cat_defaults.get("flags", []))
            model_flags = list(raw.get("flags", []))
            flags = global_flags + cat_flags + model_flags

        # Resolve sampling: global → category → model (per-key cascade)
        global_sampling = self._defaults.get("sampling", {})
        cat_sampling = cat_defaults.get("sampling", {})
        model_sampling = raw.get("sampling", {})
        sampling = {}
        sampling.update(global_sampling)
        sampling.update(cat_sampling)
        sampling.update(model_sampling)
        sampling = {k: v for k, v in sampling.items() if v is not None}

        return {
            "id": model_id,
            "category": category,
            "path": raw["path"],
            "repo": raw.get("repo"),
            "file": raw.get("file"),
            "ctx": ctx,
            "gpu_layers": gpu_layers,
            "flags": flags,
            "sampling": sampling,
            "mmproj": raw.get("mmproj"),
            "tags": raw.get("tags", []),
            "note": raw.get("note"),
            "system_prompt": raw.get("system_prompt"),
            "enabled": raw.get("enabled", True),
        }

    def resolve(self, model_id: str) -> Dict[str, Any]:
        """Resolve a single model by ID."""
        if model_id not in self._models:
            raise KeyError(f"Model '{model_id}' not found in registry")
        return self._resolve_model(model_id)

    def all_models(self) -> List[Dict[str, Any]]:
        """Return all models (including disabled)."""
        return [self._resolve_model(mid) for mid in self._models]

    def enabled_models(
        self,
        categories: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        exclude_categories: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Return enabled models, optionally filtered."""
        results = []
        for mid in self._models:
            model = self._resolve_model(mid)
            if not model["enabled"]:
                continue
            if categories and model["category"] not in categories:
                continue
            if exclude_categories and model["category"] in exclude_categories:
                continue
            if tags and not any(t in model["tags"] for t in tags):
                continue
            results.append(model)
        return results

    @property
    def aliases(self) -> Dict[str, str]:
        """Return the alias mapping."""
        return dict(self._aliases)

    def resolve_alias(self, name: str) -> Optional[str]:
        """Resolve an alias to a model ID. Returns None if not an alias."""
        return self._aliases.get(name)

    @property
    def registry_path(self) -> Path:
        return self._path

    @property
    def raw_data(self) -> Dict:
        return self._data
