"""
Utility functions.
"""
import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


def get_experiment_id() -> str:
    """Generate a timestamp-based experiment ID"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data: Dict[str, Any], filepath: str):
    """Save data to a JSON file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: str) -> Dict[str, Any]:
    """Load a JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def ensure_dir(dirpath: str):
    """Create the directory if it doesn't exist"""
    os.makedirs(dirpath, exist_ok=True)


def get_project_root() -> str:
    """Return the repo root path (this file lives one level under it, in rm_training/)"""
    return os.environ.get("RM_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def format_domain_name(domain: str) -> str:
    """Convert a domain name into a filename-safe form"""
    return domain.replace(" ", "_").lower()


def get_checkpoint_path(experiment_id: str, epoch: Optional[int] = None) -> str:
    """Build a checkpoint path"""
    root = get_project_root()
    if epoch is not None:
        return os.path.join(root, "results", "checkpoints", f"{experiment_id}_epoch_{epoch}")
    return os.path.join(root, "results", "checkpoints", experiment_id)


def get_metrics_path(experiment_id: str, num_epochs: Optional[int] = None) -> str:
    """Build a metrics output path.

    Args:
        experiment_id: Experiment ID
        num_epochs: Number of epochs (optional, included in the filename)
    """
    root = get_project_root()
    if num_epochs is not None:
        return os.path.join(root, "results", "metrics", f"{experiment_id}_epoch{num_epochs}.json")
    return os.path.join(root, "results", "metrics", f"{experiment_id}.json")


def get_plot_path(experiment_id: str, domain: str, plot_type: str) -> str:
    """Build a plot output path"""
    root = get_project_root()
    domain_formatted = format_domain_name(domain)
    return os.path.join(root, "results", "plots", f"{experiment_id}_{domain_formatted}_{plot_type}.png")


def get_bon_run_id(
    experiment_id: str,
    max_n: int,
    max_samples: int
) -> str:
    """Build a unique run ID for a BoN experiment.

    Args:
        experiment_id: Experiment ID
        max_n: Max N value (number of answers to generate)
        max_samples: Max sample count per domain

    Returns:
        A unique run ID (e.g. "20260106_123239_n256_s200")
    """
    return f"{experiment_id}_n{max_n}_s{max_samples}"


def get_bon_generation_path(run_id: str, domain: str) -> str:
    """Build a path for intermediate BoN generation results"""
    root = get_project_root()
    bon_dir = os.path.join(root, "results", "bon", "intermediate")
    os.makedirs(bon_dir, exist_ok=True)
    domain_formatted = format_domain_name(domain)
    return os.path.join(bon_dir, f"{run_id}_{domain_formatted}_generation.json")


def get_bon_scoring_path(run_id: str, domain: str) -> str:
    """Build a path for intermediate BoN scoring results"""
    root = get_project_root()
    bon_dir = os.path.join(root, "results", "bon", "intermediate")
    os.makedirs(bon_dir, exist_ok=True)
    domain_formatted = format_domain_name(domain)
    return os.path.join(bon_dir, f"{run_id}_{domain_formatted}_scoring.json")


def get_bon_judge_path(run_id: str, domain: str, n: int) -> str:
    """Build a path for intermediate BoN judge-evaluation results"""
    root = get_project_root()
    bon_dir = os.path.join(root, "results", "bon", "intermediate")
    os.makedirs(bon_dir, exist_ok=True)
    domain_formatted = format_domain_name(domain)
    return os.path.join(bon_dir, f"{run_id}_{domain_formatted}_judge_n{n}.json")


def get_bon_results_path(run_id: str) -> str:
    """Build a path for the final Best-of-N results"""
    root = get_project_root()
    bon_dir = os.path.join(root, "results", "bon")
    os.makedirs(bon_dir, exist_ok=True)
    return os.path.join(bon_dir, f"{run_id}_bon_results.json")
