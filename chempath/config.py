"""
Завантаження та надання доступу до config.yaml з будь-якого місця проєкту.

Використання:
    from chempath.config import get_config
    cfg = get_config()
    print(cfg["search"]["max_path_length"])
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import yaml

_CONFIG_CACHE: Dict[str, Any] | None = None


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / "config.yaml").exists():
            return candidate
    return Path.cwd()


PROJECT_ROOT = find_project_root()

_LEGACY_PRODUCT_FILE_CANDIDATES: Dict[str, tuple] = {
    "db_file": ("data/processed/chempath.sqlite3", "data/chempath.sqlite3"),
    "graph_cache": ("data/processed/graph.gpickle", "data/graph.gpickle"),
    "fingerprint_cache": ("data/processed/fingerprints.npz", "data/fingerprints.npz"),
    "neural_embedding_cache": ("data/processed/neural_embeddings.npz", "data/neural_embeddings.npz"),
    "neural_model_file": ("data/processed/autoencoder.pt", "data/autoencoder.pt"),
}


def _resolve_product_file_path(key: str, configured_value: str) -> Path:
    new_path = (PROJECT_ROOT / configured_value).resolve()
    if new_path.exists():
        return new_path
    for legacy_relative in _LEGACY_PRODUCT_FILE_CANDIDATES.get(key, ()):
        legacy_path = (PROJECT_ROOT / legacy_relative).resolve()
        if legacy_path.exists():
            print(
                f"[config] {key}: файл знайдено за старим шляхом ({legacy_path}), "
                f"а не в data/product/ -- працюю з ним напряму. Коли зручно, "
                f"перекладіть у data/product/ вручну (не обов'язково -- це лише "
                f"порада, старий шлях і далі підтримується)."
            )
            return legacy_path
    return new_path


def get_config(force_reload: bool = False) -> Dict[str, Any]:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and not force_reload:
        return _CONFIG_CACHE

    config_path = PROJECT_ROOT / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for key, value in cfg.get("paths", {}).items():
        cfg["paths"][key] = str((PROJECT_ROOT / value).resolve())

    for key in _LEGACY_PRODUCT_FILE_CANDIDATES:
        if key in cfg.get("paths", {}):
            cfg["paths"][key] = str(_resolve_product_file_path(key, cfg["paths"][key]))

    _CONFIG_CACHE = cfg
    return cfg


def resolve_path(relative_or_key: str) -> Path:
    p = Path(relative_or_key)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def ensure_dirs():
    cfg = get_config()
    for key in ("data_dir", "raw_dir", "curated_dir", "product_dir", "processed_dir"):
        if key in cfg["paths"]:
            Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)

_SCORING_WEIGHT_KEYS = (
    "alpha_embedding_similarity", "beta_structural_similarity", "gamma_reaction_similarity",
    "delta_path_length_penalty", "epsilon_reaction_frequency", "zeta_chemical_constraints",
    "theta_severity_score",
)
_SCORING_BONUS_KEYS = ("eta_direct_path_bonus", "eta_direct_path_bonus_min_constraints")

_RANGE_CHECKS: tuple = (
    ("embedding.neural.blend_weight", "embedding.neural.blend_weight", 0.0, 1.0),
    ("severity.hard_block_severity", "severity.hard_block_severity", 0.0, 1.0),
    ("severity.scaffold_mismatch_severity", "severity.scaffold_mismatch_severity", 0.0, 1.0),
    ("severity.combustion_intermediate_severity", "severity.combustion_intermediate_severity", 0.0, 1.0),
    ("chemrank_advanced.a3_pair_mass_ratio_threshold",
     "chemrank_advanced.a3_pair_mass_ratio_threshold", 0.0, 1.0),
    ("chemrank_advanced.a3_pair_carbon_ratio_threshold",
     "chemrank_advanced.a3_pair_carbon_ratio_threshold", 0.0, 1.0),
    ("predict_confidence.min_confidence_hard", "predict_confidence.min_confidence_hard", 0.0, 1.0),
    ("predict_confidence.min_confidence_soft", "predict_confidence.min_confidence_soft", 0.0, 1.0),
    ("layers.hypothesis_layer_cap", "layers.hypothesis_layer_cap", 0.0, 1.0),
)


def _dig(cfg: Dict[str, Any], dotted_path: str):
    node: Any = cfg
    for part in dotted_path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def validate_config(cfg: Dict[str, Any] | None = None, tolerance: float = 0.02) -> List[str]:
    cfg = cfg if cfg is not None else get_config()
    warnings: List[str] = []

    scoring = cfg.get("scoring", {}) or {}
    if scoring:
        total_weight = sum(float(scoring.get(k, 0.0)) for k in _SCORING_WEIGHT_KEYS)
        if abs(total_weight - 1.0) > tolerance:
            present = ", ".join(f"{k}={scoring.get(k)}" for k in _SCORING_WEIGHT_KEYS if k in scoring)
            warnings.append(
                f"scoring: сума 7 компонентів Score (alpha..theta) = {total_weight:.3f}, "
                f"очікується ~1.0 (допуск ±{tolerance}) -- ChemRank лишається робочим, але "
                f"підсумковий total більше НЕ в звичному діапазоні [0,1]. Поточні значення: {present}"
            )
        for key in _SCORING_WEIGHT_KEYS + _SCORING_BONUS_KEYS:
            if key in scoring and not (0.0 <= float(scoring[key]) <= 1.0):
                warnings.append(
                    f"scoring.{key} = {scoring[key]} -- поза очікуваним діапазоном [0, 1] "
                    f"(можливо, зайвий нуль чи кома не там)."
                )

    for cfg_path, label, lo, hi in _RANGE_CHECKS:
        value = _dig(cfg, cfg_path)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            warnings.append(f"{label} = {value!r} -- очікувалось число, не {type(value).__name__}.")
            continue
        if not (lo <= value <= hi):
            warnings.append(f"{label} = {value} -- поза очікуваним діапазоном [{lo}, {hi}].")

    return warnings