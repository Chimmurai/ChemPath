"""chemrank.scoring: ChemRank, the score of a route (thesis, formulas 3.4 and 3.5).

    S  = a*Q_e + b*Q_s + g*Q_t + d*Q_d + z*Q_c + th*Q_v
    S' = S * (1 - severity_gate * (1 - Q_v))                      (the severity gate)

Q_e embedding similarity of neighbouring molecules (hypothesis step: its confidence),
Q_s Tanimoto of neighbouring molecules, Q_t uniformity of reaction types / changes of functional
groups, Q_d length score, Q_c chemical constraints, Q_v severity (1 = no red flags).
Multiplicative bonuses: a one-step route from the database (x1.12) and a route through a
canonical named-reaction intermediate (x1.05). Weights and thresholds are in config.yaml.

rank_paths puts every route without hypotheses above every route with a hypothesis.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rdkit import Chem
from rdkit.Chem import rdFMCS

from chempath.chemdata.functional_groups import functional_group_counts, protecting_group_counts
from chempath.chemdata.reaction import COMBUSTION_REACTION_TYPE
from chempath.chemembedding.embedding_store import EmbeddingIndex
from chempath.chemgraph.structure_constraints import is_bare_oxidant_ester_from_aldehyde
from chempath.chemsearch.pathfinder import ReactionPath
from chempath.chemstorage.repository import ChemRepository

# Intermediates typical of named reactions (oxime, nitroarene, acid chloride, diazonium, hydrazone).
_CANONICAL_INTERMEDIATE_SMARTS = {
    "oxime": "[CX3]=[NX2][OX2H]",
    "nitroarene": "[NX3](=O)=O",
    "acid_chloride": "[CX3](=O)[Cl]",
    "diazonium": "[NX2+]#[NX1]",
    "hydrazone": "[CX3]=[NX2][NX3]",
}


@dataclass
class ScoreBreakdown:
    """The criteria of one route (each in [0, 1]) and the final score `total` (see the module docstring)."""

    embedding_similarity: float
    structural_similarity: float
    reaction_similarity: float
    path_length_score: float
    chemical_constraints_score: float
    total: float
    direct_path_bonus: float = 0.0     # the bonus weight if it was applied, else 0
    severity_score: float = 1.0        # 1 = no red flags


def _mass(repo: ChemRepository, mid: int) -> Optional[float]:
    """Molar mass of a database molecule; None for temporary hypothesis nodes (negative ids) and unknown ids."""
    mol = repo.get_molecule_by_id(mid) if mid >= 0 else None
    return getattr(mol, "mol_weight", None) if mol is not None else None


def _mcs_shared_atoms(smiles_a: Optional[str], smiles_b: Optional[str], timeout_seconds: int) -> Optional[int]:
    """Heavy atoms in the maximum common substructure of two molecules (None: unknown, not 0)."""
    if not smiles_a or not smiles_b:
        return None
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return None
    try:
        result = rdFMCS.FindMCS([mol_a, mol_b], timeout=timeout_seconds, ringMatchesRingOnly=True,
                                completeRingsOnly=False)
    except Exception:
        return None
    if result.canceled:
        return None
    return result.numAtoms


def _has_oversized_intermediate(repo: ChemRepository, path: ReactionPath, adv: dict) -> bool:
    """An intermediate much heavier than both ends (ethanol -> a drug-like molecule -> acetic acid)
    is a detour through a random big molecule, not a synthesis."""
    if len(path.molecule_ids) < 3:
        return False
    end_masses = [m for m in (_mass(repo, path.molecule_ids[0]), _mass(repo, path.molecule_ids[-1])) if m]
    if not end_masses:
        return False
    limit = adv["oversized_intermediate_factor"] * max(end_masses) + adv["oversized_intermediate_offset"]
    for mid in path.molecule_ids[1:-1]:
        m = _mass(repo, mid)
        if m is not None and m > limit:
            return True
    return False


def _has_scaffold_mismatch_on_suspicious_step(repo: ChemRepository, path: ReactionPath, adv: dict) -> bool:
    """Confirms suspicion: a step whose mass ratio AND carbon ratio are both low, and whose reactant and
    product share fewer than a3_min_shared_scaffold_atoms atoms, is a broken scaffold."""
    for step, from_id, to_id in zip(path.steps, path.molecule_ids[:-1], path.molecule_ids[1:]):
        pmr = step.pair_mass_ratio
        pcr = step.pair_carbon_ratio
        if (pmr is None or pcr is None or pmr >= adv["a3_pair_mass_ratio_threshold"]
                or pcr >= adv["a3_pair_carbon_ratio_threshold"]):
            continue
        from_mol = repo.get_molecule_by_id(from_id)
        to_mol = repo.get_molecule_by_id(to_id)
        if from_mol is None or to_mol is None:
            continue
        shared = _mcs_shared_atoms(from_mol.smiles, to_mol.smiles, adv["a3_mcs_timeout_seconds"])
        if shared is not None and shared < adv["a3_min_shared_scaffold_atoms"]:
            return True
    return False


def _group_aware_reaction_similarity(repo: ChemRepository, path: ReactionPath) -> Optional[float]:
    """Share of steps with the most common "dominant change of functional group" (the group whose
    count changes most in the step). None if no step could be evaluated."""
    signatures = []
    for from_id, to_id in zip(path.molecule_ids[:-1], path.molecule_ids[1:]):
        from_mol = repo.get_molecule_by_id(from_id)
        to_mol = repo.get_molecule_by_id(to_id)
        if from_mol is None or to_mol is None:
            continue
        ca = functional_group_counts(from_mol.smiles)
        cb = functional_group_counts(to_mol.smiles)
        deltas = {name: abs(ca[name] - cb.get(name, 0)) for name in ca}
        best = max(deltas, key=deltas.get) if deltas else None
        signatures.append(best if best and deltas[best] > 0 else "_no_group_change")

    if not signatures:
        return None
    most_common_count = max(signatures.count(s) for s in set(signatures))
    return most_common_count / len(signatures)


def _protecting_group_mass_correction(repo: ChemRepository, path: ReactionPath, adv: dict) -> float:
    """A step that attaches or removes a protecting group (Boc, Cbz, Fmoc, acetyl) is common
    chemistry, not a scaffold break: a small bonus (multiplier) to the chemical-constraints score."""
    for from_id, to_id in zip(path.molecule_ids[:-1], path.molecule_ids[1:]):
        from_mol = repo.get_molecule_by_id(from_id)
        to_mol = repo.get_molecule_by_id(to_id)
        if from_mol is None or to_mol is None:
            continue
        pg_from = protecting_group_counts(from_mol.smiles)
        pg_to = protecting_group_counts(to_mol.smiles)
        if any(pg_from.get(k, 0) != pg_to.get(k, 0) for k in pg_from):
            return adv["c7_protecting_group_bonus"]
    return 1.0


def _has_canonical_intermediate(repo: ChemRepository, path: ReactionPath) -> bool:
    """Is any intermediate (not the start or the target) a canonical named-reaction intermediate?"""
    intermediates = path.molecule_ids[1:-1]
    if not intermediates:
        return False
    compiled = [Chem.MolFromSmarts(s) for s in _CANONICAL_INTERMEDIATE_SMARTS.values()]
    for mid in intermediates:
        mol_stored = repo.get_molecule_by_id(mid)
        if mol_stored is None:
            continue
        mol = Chem.MolFromSmiles(mol_stored.smiles)
        if mol is None:
            continue
        if any(p is not None and mol.HasSubstructMatch(p) for p in compiled):
            return True
    return False


def score_path(
    path: ReactionPath, embedding_index: EmbeddingIndex, cfg: dict, hard_block_nodes: set, repo: ChemRepository,
) -> ScoreBreakdown:
    """Score of one route. cfg is the whole configuration (sections scoring, chemrank_advanced,
    severity and search.max_path_length are read)."""
    weights = cfg["scoring"]
    adv = cfg["chemrank_advanced"]
    severity_cfg = cfg["severity"]
    max_path_length = cfg["search"]["max_path_length"]
    n_steps = len(path.steps)

    # Q_e: for a database step the blended similarity of its two molecules, for a hypothesis its confidence
    confs = []
    for step, a, b in zip(path.steps, path.molecule_ids[:-1], path.molecule_ids[1:]):
        if step.is_hypothesis and step.hypothesis_confidence is not None:
            confs.append(step.hypothesis_confidence)
        else:
            confs.append(embedding_index.similarity(a, b))
    embedding_similarity = sum(confs) / len(confs)

    # Q_s: pure Tanimoto (no neural part) of neighbouring molecules
    sims = [embedding_index.fingerprint_similarity(a, b)
            for a, b in zip(path.molecule_ids[:-1], path.molecule_ids[1:])]
    structural_similarity = sum(sims) / len(sims)

    # Q_t: how uniform the reaction types are, blended 50/50 with the change of functional groups
    types = [s.reaction_type for s in path.steps]
    most_common_count = max(types.count(t) for t in set(types))
    reaction_similarity = most_common_count / n_steps
    group_similarity = _group_aware_reaction_similarity(repo, path)
    if group_similarity is not None:
        reaction_similarity = 0.5 * reaction_similarity + 0.5 * group_similarity

    # Q_d: shorter routes are better
    path_length_score = max(0.0, 1.0 - (n_steps - 1) / max(1, max_path_length))

    # Q_c: mass balance of the reactions, plus mass ratio and carbon ratio of each reactant -> product pair
    mbs_values = [s.mass_balance_score for s in path.steps if s.mass_balance_score is not None]
    mbs_avg = sum(mbs_values) / len(mbs_values) if mbs_values else 0.5
    pmr_values = [s.pair_mass_ratio for s in path.steps if s.pair_mass_ratio is not None]
    pmr_avg = sum(pmr_values) / len(pmr_values) if pmr_values else None
    pcr_values = [s.pair_carbon_ratio for s in path.steps if s.pair_carbon_ratio is not None]
    pcr_avg = sum(pcr_values) / len(pcr_values) if pcr_values else None

    if pmr_avg is not None and pcr_avg is not None:
        constraints_base = 0.3 * mbs_avg + 0.4 * pmr_avg + 0.3 * pcr_avg
    elif pmr_avg is not None:
        constraints_base = 0.4 * mbs_avg + 0.6 * pmr_avg
    elif pcr_avg is not None:
        constraints_base = 0.4 * mbs_avg + 0.6 * pcr_avg
    else:
        constraints_base = mbs_avg

    hypothesis_penalty = sum(1 for s in path.steps if s.is_hypothesis) / n_steps
    peripheral_penalty = sum(1 for s in path.steps if s.is_peripheral) / n_steps
    chemical_constraints_score = max(
        0.0, constraints_base * (1 - 0.3 * hypothesis_penalty) * (1 - 0.6 * peripheral_penalty)
    )
    chemical_constraints_score = min(
        1.0, chemical_constraints_score * _protecting_group_mass_correction(repo, path, adv)
    )

    # Q_v: severity. Each red flag zeroes Q_c and lowers Q_v to the worst of the values that fired.
    severity_score = 1.0
    intermediates = set(path.molecule_ids[1:-1])
    if hard_block_nodes and (intermediates & hard_block_nodes):          # a stop node inside the route
        chemical_constraints_score = 0.0
        severity_score = min(severity_score, severity_cfg["hard_block_severity"])
    if _has_scaffold_mismatch_on_suspicious_step(repo, path, adv):       # broken scaffold
        chemical_constraints_score = 0.0
        severity_score = min(severity_score, severity_cfg["scaffold_mismatch_severity"])
    if _has_oversized_intermediate(repo, path, adv):                     # detour through a huge molecule
        chemical_constraints_score = 0.0
        severity_score = min(severity_score, severity_cfg["oversized_intermediate_severity"])
    if n_steps > 1 and any(s.reaction_type == COMBUSTION_REACTION_TYPE for s in path.steps):
        chemical_constraints_score = 0.0                                 # combustion as a middle step
        severity_score = min(severity_score, severity_cfg["combustion_intermediate_severity"])

    total = (
        weights["alpha_embedding_similarity"] * embedding_similarity
        + weights["beta_structural_similarity"] * structural_similarity
        + weights["gamma_reaction_similarity"] * reaction_similarity
        + weights["delta_path_length_penalty"] * path_length_score
        + weights["zeta_chemical_constraints"] * chemical_constraints_score
        + weights["theta_severity_score"] * severity_score
    )
    total *= 1.0 - adv["severity_gate"] * (1.0 - severity_score)           # formula (3.5)

    # Bonus for a plausible one-step route from the database (not for the "[O] + aldehyde -> ester" artefact).
    direct_path_bonus = 0.0
    if n_steps == 1 and not path.steps[0].is_hypothesis:
        reaction = repo.get_reaction(path.steps[0].reaction_id)
        bonus_vetoed = is_bare_oxidant_ester_from_aldehyde(reaction, repo)
        if (
            chemical_constraints_score >= weights["eta_direct_path_bonus_min_constraints"]
            and severity_score >= weights["eta_direct_path_bonus_min_severity"]
            and not bonus_vetoed
        ):
            direct_path_bonus = weights["eta_direct_path_bonus"]
            total = min(1.0, total * (1 + direct_path_bonus))

    # Bonus for a route through a canonical named-reaction intermediate.
    if n_steps > 1 and _has_canonical_intermediate(repo, path):
        total = min(1.0, total * adv["b6_canonical_intermediate_bonus"])

    return ScoreBreakdown(
        embedding_similarity=embedding_similarity, structural_similarity=structural_similarity,
        reaction_similarity=reaction_similarity, path_length_score=path_length_score,
        chemical_constraints_score=chemical_constraints_score, total=total,
        direct_path_bonus=direct_path_bonus, severity_score=severity_score,
    )


def rank_paths(
    paths: list, embedding_index: EmbeddingIndex, cfg: dict, hard_block_nodes: set, repo: ChemRepository,
) -> list:
    """[(path, ScoreBreakdown)]: routes without hypotheses first, then routes with hypotheses;
    inside each group by decreasing total score."""
    scored = [(p, score_path(p, embedding_index, cfg, hard_block_nodes, repo)) for p in paths]
    scored.sort(key=lambda pair: (pair[0].has_hypothesis_steps, -pair[1].total))
    return scored
