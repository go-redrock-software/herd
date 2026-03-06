"""Shared test helpers for creating directory-based registry fixtures."""

import copy
import tempfile
import yaml
from pathlib import Path

from lib.registry import Registry


def split_yaml_to_dir(yaml_str: str, base_dir: str = None) -> Path:
    """Convert a monolithic models.yaml string into a models/ directory structure.

    Creates:
        {base_dir}/models/_defaults.yaml   — global config
        {base_dir}/models/{category}.yaml  — per-category model files

    Returns the models/ directory path.
    """
    data = yaml.safe_load(yaml_str)

    if base_dir is None:
        base_dir = tempfile.mkdtemp()

    models_dir = Path(base_dir) / "models"
    models_dir.mkdir(exist_ok=True)

    # Extract models before writing defaults
    models = data.pop("models", {})

    # Write _defaults.yaml (everything except models)
    with open(models_dir / "_defaults.yaml", 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    # Group models by category, strip the category key
    by_category = {}
    for model_id, model_data in models.items():
        model_data = copy.deepcopy(model_data)
        cat = model_data.pop("category", "instruct")
        by_category.setdefault(cat, {})[model_id] = model_data

    # Write category files
    for cat, cat_models in by_category.items():
        with open(models_dir / f"{cat}.yaml", 'w') as f:
            yaml.dump(cat_models, f, default_flow_style=False, sort_keys=False)

    return models_dir


def make_registry_from_yaml(yaml_str: str, base_dir: str = None) -> Registry:
    """Create a Registry from a monolithic YAML string."""
    models_dir = split_yaml_to_dir(yaml_str, base_dir)
    return Registry(models_dir)
