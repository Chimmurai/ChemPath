"""Reads config.yaml.

All parameters live in one file and the code has no default values of its own:
if a key is missing the program stops and lists what is missing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

PATH_KEYS = ("db_file", "graph_cache", "fingerprint_cache", "neural_embedding_cache")
SCORING_WEIGHT_KEYS = (
    "alpha_embedding_similarity", "beta_structural_similarity", "gamma_reaction_similarity",
    "delta_path_length_penalty", "zeta_chemical_constraints", "theta_severity_score",
)

# section -> keys the code reads (kept in sync with config.yaml by tests/test_public.py)
REQUIRED_KEYS: Dict[str, tuple] = {
    "paths": PATH_KEYS,
    "embedding": ("blend_weight",),
    "search": (
        "max_path_length", "max_paths_returned", "min_paths_shown", "route_score_ratio_threshold",
        "max_search_seconds", "max_yen_iterations", "max_hypothesis_search_seconds",
        "hub_penalty", "element_loss_penalty",
    ),
    "scoring": SCORING_WEIGHT_KEYS + (
        "eta_direct_path_bonus", "eta_direct_path_bonus_min_constraints", "eta_direct_path_bonus_min_severity",
    ),
    "chemrank_advanced": (
        "a3_pair_mass_ratio_threshold", "a3_pair_carbon_ratio_threshold", "a3_min_shared_scaffold_atoms",
        "a3_mcs_timeout_seconds", "c7_protecting_group_bonus", "severity_gate",
        "oversized_intermediate_factor", "oversized_intermediate_offset", "b6_canonical_intermediate_bonus",
    ),
    "severity": (
        "hard_block_severity", "scaffold_mismatch_severity", "combustion_intermediate_severity",
        "oversized_intermediate_severity",
    ),
    "predict": (
        "top_k_neighbors", "min_similarity", "max_hypotheses_per_gap", "max_hypothesis_hops",
        "min_structural_overlap",
    ),
    "predict_confidence": (
        "min_confidence_hard", "min_confidence_soft", "min_overlap_for_soft_band", "atom_balance_penalty",
        "functional_group_penalty", "nitrogen_source_penalty", "dehalogenation_source_penalty",
        "atom_balance_carbon_tolerance", "functional_group_delta_budget",
    ),
}


class ConfigError(RuntimeError):
    """config.yaml is missing, unreadable or incomplete."""


def load_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Loads config.yaml, checks that every key the code needs is present and
    turns the file paths into absolute paths (relative to the project folder)."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Не знайдено файл конфігурації: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ConfigError(f"config.yaml не читається як YAML: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ConfigError("config.yaml порожній або має неправильний формат.")

    missing: List[str] = []
    for section, keys in REQUIRED_KEYS.items():
        values = cfg.get(section)
        if not isinstance(values, dict):
            missing.append(f"{section} (весь розділ)")
            continue
        missing.extend(f"{section}.{key}" for key in keys if key not in values)
    if missing:
        raise ConfigError("У config.yaml бракує ключів: " + ", ".join(missing))

    for key in PATH_KEYS:
        cfg["paths"][key] = str((PROJECT_ROOT / cfg["paths"][key]).resolve())
    return cfg


def config_warnings(cfg: Dict[str, Any], tolerance: float = 0.02) -> List[str]:
    """Non-fatal remarks: the six ChemRank weights should sum to about 1."""
    total = sum(float(cfg["scoring"][key]) for key in SCORING_WEIGHT_KEYS)
    if abs(total - 1.0) > tolerance:
        return [f"scoring: сума шести ваг = {total:.3f}, очікується близько 1.0 "
                f"(оцінка маршруту вийде за межі [0, 1])."]
    return []
