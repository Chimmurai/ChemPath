"""
chemrank.scoring
-------------------
Implementation of the route-scoring formula:

    Score = alpha * EmbeddingSimilarity
          + beta  * StructuralSimilarity
          + gamma * ReactionSimilarity
          + delta * PathLength           (a penalty; contributes negatively)
          + epsilon * ReactionFrequency
          + zeta  * ChemicalConstraints
          + theta * SeverityScore        (see docstring below)

All components are normalized to [0, 1] before being multiplied by
their coefficient, so the total Score is also approximately in [0, 1]
(provided the coefficients sum to 1, as in the config.yaml defaults).

All thresholds and coefficients below are read from config.yaml
(sections chemrank_advanced/severity/scoring) via
chempath.config.get_config() rather than hardcoded, so they can be
tuned without editing this file."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from chempath.config import get_config
from chempath.chemdata.layers import LAYER_FACT, LAYER_HYPOTHESIS, worst_layer
from chempath.chemdata.reaction import COMBUSTION_REACTION_TYPE
from chempath.chemembedding.embedding_store import EmbeddingIndex
from chempath.chemsearch.pathfinder import ReactionPath
from chempath.chemgraph.structure_constraints import is_bare_oxidant_ester_from_aldehyde


def _advanced_cfg() -> dict:
    return get_config().get("chemrank_advanced", {})


def _severity_cfg() -> dict:
    return get_config().get("severity", {})


def _layers_cfg() -> dict:
    return get_config().get("layers", {})


# Several of the signals below need the actual SMILES of intermediate
# molecules, not just the numeric attributes already stored on a graph
# edge, so score_path()/rank_paths() take an optional `repo`
# (ChemRepository) parameter. When repo=None (the default, used by most
# callers and tests), none of the extra checks below run -- callers that
# don't pass repo are unaffected. When repo is passed (cli.py:cmd_search),
# the additional checks below are enabled; each is deliberately limited
# in its effect (a small bonus/penalty, not a redefinition of the
# formula), so a mistake in one heuristic can't badly distort the overall
# ranking. They only run on the already-selected candidate paths
# (typically <=10-20 after find_k_best_paths), not on every edge of the
# graph, so even a relatively slow computation like MCS (rdFMCS) is fine
# here.
def _mcs_shared_scaffold_atoms(
    smiles_a: Optional[str], smiles_b: Optional[str], timeout_seconds: int = 1,
) -> Optional[int]:
    """Number of shared heavy atoms (Maximum Common Substructure) between
    two molecules, or None if the SMILES didn't parse or MCS didn't
    complete (insufficient information -- do not treat as 0)."""
    if not smiles_a or not smiles_b:
        return None
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return None
    try:
        result = rdFMCS.FindMCS(
            [mol_a, mol_b], timeout=timeout_seconds, ringMatchesRingOnly=True, completeRingsOnly=False,
        )
    except Exception:
        return None
    if result.canceled:
        return None
    return result.numAtoms


def _has_scaffold_mismatch_on_suspicious_step(repo, path: ReactionPath) -> bool:
    """An edge survives only if its largest organic reactant and largest
    product share at least N heavy atoms (N =
    chemrank_advanced.a3_min_shared_scaffold_atoms, config.yaml, default
    4). This is applied not as an independent filter on any step
    (risking false positives on legitimate rearrangements/named
    reactions that RDKit's MCS can underestimate), but only as
    confirmation of severity for steps already flagged suspicious by a
    cheaper, independent signal (pair_carbon_ratio AND pair_mass_ratio
    both below threshold, see chemgraph.graph_builder). So this check
    never makes a step look worse than it already did to those signals
    -- it only escalates (soft -> confirmed) a step that already looked
    broken by two independent metrics."""
    cfg = _advanced_cfg()
    pmr_threshold = cfg.get("a3_pair_mass_ratio_threshold", 0.3)
    pcr_threshold = cfg.get("a3_pair_carbon_ratio_threshold", 0.3)
    min_shared_atoms = cfg.get("a3_min_shared_scaffold_atoms", 4)
    mcs_timeout = cfg.get("a3_mcs_timeout_seconds", 1)

    for step, from_id, to_id in zip(path.steps, path.molecule_ids[:-1], path.molecule_ids[1:]):
        pmr = step.pair_mass_ratio
        pcr = step.pair_carbon_ratio
        if pmr is None or pcr is None or pmr >= pmr_threshold or pcr >= pcr_threshold:
            continue  # neither metric flags this step -- leave it alone
        from_mol = repo.get_molecule_by_id(from_id)
        to_mol = repo.get_molecule_by_id(to_id)
        if from_mol is None or to_mol is None:
            continue
        shared = _mcs_shared_scaffold_atoms(from_mol.smiles, to_mol.smiles, timeout_seconds=mcs_timeout)
        if shared is not None and shared < min_shared_atoms:
            return True
    return False


def _group_aware_reaction_similarity(repo, path: ReactionPath) -> Optional[float]:
    """For each step, determine which functional group (chemdata.
    functional_groups) changed the most -- a proxy for what kind of
    transformation actually happened at that step, without a full
    reaction fingerprint, but no longer just a bare reaction-type label.
    Returns the fraction of steps that share the most common such
    "dominant change" across the whole route -- the same principle as
    the label-based reaction_similarity, but based on the actual
    chemical change rather than classify_reaction()'s heuristic label.
    Returns None if no step could be evaluated (insufficient information
    -- the caller then leaves the base reaction_similarity unchanged)."""
    from chempath.chemdata.functional_groups import functional_group_counts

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


def _protecting_group_mass_correction(repo, path: ReactionPath) -> float:
    """A Boc/Cbz/Fmoc/Ac protecting group is a well-known, deliberate mass
    addition, not a scaffold catastrophe -- yet pair_mass_ratio/
    pair_carbon_ratio penalize adding or removing a protecting group as a
    large "jump", even though it's one of the most common single-step
    reactions in preparative chemistry. Returns a multiplier
    (chemrank_advanced.c7_protecting_group_bonus, default 1.15): if at
    least one step of the route looks like a protection/deprotection
    (protecting_group_counts detected on one side of the step but not
    the other -- i.e. a group appeared or disappeared), a small bonus is
    applied to chemical_constraints_score. Deliberately small and capped,
    so even a false positive can't meaningfully distort the ranking."""
    from chempath.chemdata.functional_groups import protecting_group_counts

    bonus = _advanced_cfg().get("c7_protecting_group_bonus", 1.15)
    for from_id, to_id in zip(path.molecule_ids[:-1], path.molecule_ids[1:]):
        from_mol = repo.get_molecule_by_id(from_id)
        to_mol = repo.get_molecule_by_id(to_id)
        if from_mol is None or to_mol is None:
            continue
        pg_from = protecting_group_counts(from_mol.smiles)
        pg_to = protecting_group_counts(to_mol.smiles)
        if any(pg_from.get(k, 0) != pg_to.get(k, 0) for k in pg_from):
            return bonus
    return 1.0


_CANONICAL_INTERMEDIATE_SMARTS = {
    # A small, deliberately non-exhaustive collection of "classic"
    # intermediates from named reactions -- the presence of even one of
    # these as an intermediate (not start/target) step of a route is a
    # good sign of legitimate, textbook chemistry (Beckmann rearrangement,
    # nitration -> reduction, diazotization, the Fischer synthesis, etc.),
    # rather than random graph noise.
    "oxime": "[CX3]=[NX2][OX2H]",
    "nitroarene": "[NX3](=O)=O",
    "acid_chloride": "[CX3](=O)[Cl]",
    "diazonium": "[NX2+]#[NX1]",
    "hydrazone": "[CX3]=[NX2][NX3]",
}


def _has_canonical_intermediate(repo, path: ReactionPath) -> bool:
    """Whether any of the route's intermediate (not start/target)
    molecules matches one of _CANONICAL_INTERMEDIATE_SMARTS."""
    from rdkit import Chem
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


@dataclass
class ScoreBreakdown:
    embedding_similarity: float
    structural_similarity: float
    reaction_similarity: float
    path_length_score: float
    reaction_frequency_score: float
    chemical_constraints_score: float
    total: float
    # How much bonus a short, direct (single-step, real, non-hypothetical)
    # route received for directness -- see DirectPathBonus below in
    # score_path(). 0.0 if the bonus didn't apply (route longer than 1
    # step, or the single step is a hypothesis). Defaulted so it doesn't
    # break existing positional ScoreBreakdown(...) calls (e.g. the empty-
    # route case below, or any external code/tests).
    direct_path_bonus: float = 0.0
    # SeverityScore: 1.0 means no "red flags" (bare ion/solvent bridge,
    # scaffold mismatch, combustion used as a step), otherwise the worst
    # (minimum) of the relevant severity values from config.yaml for
    # whichever flag(s) triggered. Defaults to 1.0 (not 0.0) so an empty/
    # old positional call means "everything is fine", not "worst possible
    # route".
    severity_score: float = 1.0
    # FACT/TEMPLATE/HYPOTHESIS -- the worst (worst_layer) layer among the
    # route's steps. Defaults to LAYER_FACT (not HYPOTHESIS) for the same
    # reason as severity_score above -- an empty/old positional call
    # shouldn't look like the least reliable possible route.
    layer: str = LAYER_FACT


def score_path(
    path: ReactionPath,
    embedding_index: Optional[EmbeddingIndex],
    weights: dict,
    max_path_length: int = 8,
    hard_block_nodes: Optional[set] = None,
    repo=None,
) -> ScoreBreakdown:
    """repo (optional, ChemRepository): when passed, enables additional
    chemistry-aware signals (scaffold-mismatch confirmation, group-aware
    ReactionSimilarity, protecting-group correction, canonical-
    intermediate bonus) -- all limited in effect and inert when repo=None
    (every call without repo behaves exactly as it did before these
    signals existed)."""
    if not path.steps:
        return ScoreBreakdown(0, 0, 0, 0, 0, 0, 0)

    n_steps = len(path.steps)

    # --- EmbeddingSimilarity: a blended (fingerprint + neural) similarity
    #     measure between consecutive molecules along the route. Computed
    #     per step rather than fixed at 1.0 for confirmed (non-hypothesis)
    #     steps, so this component actually discriminates between routes
    #     instead of being constant everywhere. Hypothesis steps use their
    #     own confidence value instead.
    if embedding_index is not None and len(path.molecule_ids) >= 2:
        confs = []
        for step, a, b in zip(path.steps, path.molecule_ids[:-1], path.molecule_ids[1:]):
            if step.is_hypothesis and step.hypothesis_confidence is not None:
                confs.append(step.hypothesis_confidence)
            else:
                confs.append(embedding_index.similarity(a, b))
        embedding_similarity = sum(confs) / len(confs) if confs else 1.0
    elif any(s.is_hypothesis for s in path.steps):
        confs = [
            s.hypothesis_confidence if s.is_hypothesis and s.hypothesis_confidence is not None else 1.0
            for s in path.steps
        ]
        embedding_similarity = sum(confs) / len(confs)
    else:
        embedding_similarity = 1.0

    # --- StructuralSimilarity: pure (non-neural) Tanimoto fingerprint
    #     similarity between consecutive molecules -- a classic
    #     cheminformatics measure of how smoothly the molecular scaffold
    #     changes, independent of EmbeddingSimilarity above (which blends
    #     in the neural component).
    structural_similarity = 1.0
    if embedding_index is not None and len(path.molecule_ids) >= 2:
        sims = []
        for a, b in zip(path.molecule_ids[:-1], path.molecule_ids[1:]):
            sims.append(embedding_index.fingerprint_similarity(a, b))
        structural_similarity = sum(sims) / len(sims) if sims else 1.0

    # --- ReactionSimilarity: наскільки кроки узгоджені за типом реакції
    #     (маршрут, що постійно "стрибає" між непов'язаними типами реакцій,
    #     менш правдоподібний, ніж послідовність спорідненого типу)
    types = [s.reaction_type for s in path.steps]
    most_common_count = max(types.count(t) for t in set(types))
    reaction_similarity = most_common_count / n_steps

    # Blended 50/50 with the functional-group-based signal (see
    # _group_aware_reaction_similarity), rather than fully replacing the
    # reaction-type-based metric -- deliberately conservative, since one
    # new heuristic shouldn't be able to single-handedly flip the
    # ranking, only nudge it in the right direction.
    if repo is not None:
        group_similarity = _group_aware_reaction_similarity(repo, path)
        if group_similarity is not None:
            reaction_similarity = 0.5 * reaction_similarity + 0.5 * group_similarity

    # --- PathLength: коротші маршрути кращі (спадна шкала)
    path_length_score = max(0.0, 1.0 - (n_steps - 1) / max(1, max_path_length))

    # --- ReactionFrequency: наскільки "перевірені" (часто зустрічані) реакції
    #     використані в маршруті; логарифмічно згладжено, щоб один дуже
    #     частий крок не домінував.
    import math
    freqs = [math.log1p(s.frequency) for s in path.steps]
    max_freq = math.log1p(50)  # нормувальна константа -- "дуже частою" вважаємо реакцію з частотою ~50
    reaction_frequency_score = min(1.0, (sum(freqs) / n_steps) / max_freq)

    # --- ChemicalConstraints: whole-reaction mass balance, combined with
    #     the pairwise plausibility of the specific reactant->product edge
    #     (pair_mass_ratio, see chemgraph.graph_builder.pair_mass_ratio),
    #     plus a penalty for low-confidence hypotheses.
    #     mass_balance_score alone is not enough: it is computed for the
    #     whole multi-component reaction at once, so a step like "acetic
    #     acid -> water" could score well on ChemicalConstraints just
    #     because the full reaction (including all byproducts) is
    #     balanced -- even though this particular edge has nothing to do
    #     with that balance. pair_mass_ratio looks specifically at the
    #     pair of nodes on this edge and catches such cases reliably.
    mbs_values = [s.mass_balance_score for s in path.steps if s.mass_balance_score is not None]
    mbs_avg = sum(mbs_values) / len(mbs_values) if mbs_values else 0.5

    pmr_values = [s.pair_mass_ratio for s in path.steps if s.pair_mass_ratio is not None]
    pmr_avg = sum(pmr_values) / len(pmr_values) if pmr_values else None

    # pair_carbon_ratio is a separate signal specifically for carbon-
    # skeleton length (graph_builder.pair_carbon_ratio) -- it catches
    # chemically implausible jumps in skeleton length (e.g. C2 -> C6 in
    # one step) that pair_mass_ratio can miss when the total mass happens
    # to be comparable.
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

    # Apply a bounded bonus for a known protection/deprotection step,
    # rather than penalizing it as severely as a random mass jump (see
    # _protecting_group_mass_correction docstring).
    if repo is not None:
        pg_factor = _protecting_group_mass_correction(repo, path)
        chemical_constraints_score = min(1.0, chemical_constraints_score * pg_factor)

    # --- SeverityScore: instead of each red-flag check directly
    #     multiplying the whole total by a harsh constant (which let a
    #     single red flag -- hub bridge, scaffold mismatch, combustion --
    #     nearly zero out a route regardless of how good the rest of the
    #     formula's components looked), severity is a normal, weighted
    #     component (theta_severity_score) like the rest of alpha..zeta:
    #     1.0 means no red flags, otherwise the worst (minimum) of the
    #     severity values in config.yaml for whichever flag(s) triggered.
    #     chemical_constraints_score is still zeroed out for the specific
    #     edge involved (an honest reflection that "this edge is not
    #     viable"), but the total is no longer multiplied by a near-zero
    #     factor -- the route drops in ranking proportionally to theta's
    #     weight, rather than nearly disappearing.
    severity_cfg = _severity_cfg()
    severity_score = 1.0

    # If any intermediate (not source/target) node of the route is a bare
    # ion or a denylisted solvent (chemgraph.structure_constraints):
    intermediates = set(path.molecule_ids[1:-1])
    if hard_block_nodes and (intermediates & hard_block_nodes):
        chemical_constraints_score = 0.0
        severity_score = min(severity_score, severity_cfg.get("hard_block_severity", 0.05))

    # Confirmation only, on steps already flagged suspicious by other
    # signals (see _has_scaffold_mismatch_on_suspicious_step docstring):
    if repo is not None and _has_scaffold_mismatch_on_suspicious_step(repo, path):
        chemical_constraints_score = 0.0
        severity_score = min(severity_score, severity_cfg.get("scaffold_mismatch_severity", 0.10))

    # Combustion/cracking/pyrolysis (chemdata.reaction.classify_reaction)
    # used as one of several steps of a route (e.g. "CC + O2 -> CO2" as a
    # step toward synthesizing acetaldehyde) is penalized. Not applied to
    # a single-step route (n_steps == 1): if the user is literally
    # searching for "propane -> CO2", that is the correct answer, not an
    # error -- the problem only arises when combustion/pyrolysis is used
    # as an intermediate link in a longer "synthesis".
    if n_steps > 1 and any(s.reaction_type == COMBUSTION_REACTION_TYPE for s in path.steps):
        chemical_constraints_score = 0.0
        severity_score = min(severity_score, severity_cfg.get("combustion_intermediate_severity", 0.10))

    total = (
        weights.get("alpha_embedding_similarity", 0.20) * embedding_similarity
        + weights.get("beta_structural_similarity", 0.15) * structural_similarity
        + weights.get("gamma_reaction_similarity", 0.07) * reaction_similarity
        + weights.get("delta_path_length_penalty", 0.16) * path_length_score
        + weights.get("epsilon_reaction_frequency", 0.13) * reaction_frequency_score
        + weights.get("zeta_chemical_constraints", 0.19) * chemical_constraints_score
        + weights.get("theta_severity_score", 0.10) * severity_score
    )

    # --- DirectPathBonus: a route consisting of a single real (non-
    #     hypothetical) reaction -- i.e. exactly the reaction the user
    #     searched for, present in the database as-is -- deserves an edge
    #     over an artificially "assembled" multi-step route of similar or
    #     even higher raw component sum, since a genuine one-step
    #     synthesis is the most valuable possible result in practice. The
    #     bonus is a soft multiplier (not an additive term, so it doesn't
    #     upset the alpha..zeta weight sum or the scale of total), and
    #     applies only when: (1) the route is a single step
    #     (n_steps == 1), and (2) that step is a real reaction, not a
    #     hypothesis (otherwise a "direct" hypothetical route would get
    #     an unearned advantage over a longer but fully factual one).
    #     min(1.0, ...) keeps total in [0, 1].
    #
    #     A "direct" route with poor ChemicalConstraints is more likely a
    #     mistaken or peripheral edge from raw data (e.g. an odd agent
    #     like "[O]" instead of a real reagent) than an actual one-step
    #     synthesis, so the bonus requires chemical_constraints_score to
    #     already be at or above a threshold
    #     (eta_direct_path_bonus_min_constraints, default 0.5) before it
    #     applies. Two further gates narrow this without touching the
    #     alpha..theta weights themselves:
    #       1) severity_score must be at or above
    #          eta_direct_path_bonus_min_severity (default 0.5) --
    #          SeverityScore (computed above) already catches hard-block/
    #          scaffold-mismatch/combustion-intermediate issues, and the
    #          direct-step bonus shouldn't apply to a step ChemRank
    #          itself considers suspicious by severity;
    #       2) is_bare_oxidant_ester_from_aldehyde (chemgraph.
    #          structure_constraints) is a targeted veto for the specific
    #          "aldehyde + bare '[O]' -> ester" pattern (not a general ban
    #          on direct esterifications -- see that function's
    #          docstring). When repo=None (e.g. older tests without
    #          repo), this check is simply skipped, the same repo-gated
    #          principle used by the other repo-dependent signals above.
    direct_path_bonus = 0.0
    min_constraints_for_bonus = weights.get("eta_direct_path_bonus_min_constraints", 0.5)
    min_severity_for_bonus = weights.get("eta_direct_path_bonus_min_severity", 0.5)
    bonus_vetoed = False
    if repo is not None and n_steps == 1 and not path.steps[0].is_hypothesis:
        reaction = repo.get_reaction(path.steps[0].reaction_id)
        bonus_vetoed = is_bare_oxidant_ester_from_aldehyde(reaction, repo)
    if (
        n_steps == 1
        and not path.steps[0].is_hypothesis
        and chemical_constraints_score >= min_constraints_for_bonus
        and severity_score >= min_severity_for_bonus
        and not bonus_vetoed
    ):
        bonus_weight = weights.get("eta_direct_path_bonus", 0.12)
        direct_path_bonus = bonus_weight
        total = min(1.0, total * (1 + bonus_weight))

    # --- A hypothesis should not beat a fact of the same length.
    #     hypothesis_penalty above already lowers chemical_constraints_score
    #     for routes containing hypotheses -- this term doesn't duplicate
    #     that penalty, it just guarantees a small, strictly monotonic
    #     additional gap (up to 5%) for any route with at least one
    #     hypothesis, regardless of how well it scores on the other
    #     components -- deliberately small, so as not to double the
    #     existing penalty.
    if hypothesis_penalty > 0:
        c8_factor = _advanced_cfg().get("c8_hypothesis_gap_factor", 0.05)
        total *= (1 - c8_factor * hypothesis_penalty)

    # --- A route whose intermediate molecule is a known "canonical"
    #     intermediate of a named reaction (oxime, nitroarene, acid
    #     chloride, diazonium, hydrazone) gets a small bonus -- a sign of
    #     textbook, rather than incidental, chemistry.
    if repo is not None and n_steps > 1 and _has_canonical_intermediate(repo, path):
        b6_bonus = _advanced_cfg().get("b6_canonical_intermediate_bonus", 1.05)
        total = min(1.0, total * b6_bonus)

    # --- No route that relies on at least one HYPOTHESIS step (a
    #     ChemPredict analogy, not verified experimentally or by
    #     curation) should be able to exceed hypothesis_layer_cap,
    #     regardless of how well the rest of the formula's components
    #     (embedding similarity, short length, etc.) score it.
    #     hypothesis_penalty and the gap term above already softly lower
    #     total for the presence of hypotheses -- this threshold
    #     additionally, and unconditionally, guarantees that a
    #     HYPOTHESIS route never appears as reliable as a FACT/TEMPLATE
    #     one: a hard ceiling, rather than another penalty that could
    #     still be outweighed by the sum of the other components.
    path_layer = worst_layer(s.layer for s in path.steps)
    if path_layer == LAYER_HYPOTHESIS:
        cap = _layers_cfg().get("hypothesis_layer_cap", 0.70)
        total = min(total, cap)

    return ScoreBreakdown(
        embedding_similarity=embedding_similarity,
        structural_similarity=structural_similarity,
        reaction_similarity=reaction_similarity,
        path_length_score=path_length_score,
        reaction_frequency_score=reaction_frequency_score,
        chemical_constraints_score=chemical_constraints_score,
        total=total,
        direct_path_bonus=direct_path_bonus,
        severity_score=severity_score,
        layer=path_layer,
    )


def rank_paths(
    paths: list[ReactionPath],
    embedding_index: Optional[EmbeddingIndex],
    weights: dict,
    max_path_length: int = 8,
    hard_block_nodes: Optional[set] = None,
    repo=None,
) -> list[tuple[ReactionPath, ScoreBreakdown]]:
    """Sorts (path, ScoreBreakdown) pairs by descending total Score.

    HYPOTHESIS routes are not set aside into a separate, always-lower
    group -- they compete on total like any other route, so a hypothesis
    with a strong score can rank above a weak FACT/TEMPLATE route (e.g.
    a long, mildly-penalized real route scoring 0.55 against a
    hypothesis capped at 0.70). hypothesis_layer_cap (see score_path())
    is what keeps this in check: it caps a HYPOTHESIS route's score at a
    config.yaml threshold (default 0.70), so a hypothesis can outrank a
    real route that scores below that cap, but never one that scores at
    or above it."""
    scored = [
        (p, score_path(p, embedding_index, weights, max_path_length,
                        hard_block_nodes=hard_block_nodes, repo=repo))
        for p in paths
    ]
    scored.sort(key=lambda pair: -pair[1].total)
    return scored
