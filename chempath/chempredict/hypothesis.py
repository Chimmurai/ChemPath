"""
chempredict.hypothesis
-------------------------
"Самовідновлюваний граф" -- серце новизни ChemPath.

Коли двосторонній пошук (chemsearch.pathfinder.bidirectional_reachable)
не знаходить шляху між двома речовинами в межах реальної бази, цей модуль:

  1. Бере молекулу, з якої "не йде далі" пошук (спочатку -- саму вихідну
     та цільову речовини).
  2. Через простір ембедингів (ChemEmbedding) знаходить речовини, СХОЖІ
     на неї, для яких у базі вже є реальні реакції.
  3. За аналогією будує гіпотетичну реакцію: "якщо схожа речовина реагує
     ось так, то, ймовірно, і наша прореагує подібно".
  4. Оцінює правдоподібність гіпотези (комбінація схожості, частоти
     аналогічних реакцій, балансу мас).
  5. Тимчасово добудовує ці гіпотези в граф як ребра з is_hypothesis=True
     і продовжує пошук шляху вже по розширеному графу.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import networkx as nx
from rdkit import Chem
from rdkit.Chem import rdFMCS

from chempath.config import get_config
from chempath.chemdata.layers import LAYER_HYPOTHESIS, worst_layer
from chempath.chemdata.molecule import Molecule
from chempath.chemdata.reaction import Reaction, mass_balance_score
from chempath.chemembedding.embedding_store import EmbeddingIndex
from chempath.chemgraph.graph_builder import (
    add_hypothesis_edge, get_inchikey_index, register_node_in_index, pair_mass_ratio,
)
from chempath.chemgraph.structure_constraints import carbon_count_from_formula
from chempath.chemdata.functional_groups import (
    functional_group_delta, has_nitrogen_source, functional_group_counts, has_dehalogenation_source,
)
from chempath.chemsearch.pathfinder import bidirectional_reachable, bidirectional_explore
from chempath.chemstorage.repository import ChemRepository, StoredMolecule, StoredReaction


def _confidence_cfg() -> dict:
    """Confidence-acceptance thresholds and penalty multipliers for
    hypotheses, read from config.yaml (predict_confidence:) instead of
    being hardcoded, so they can be tuned without touching the Python
    code."""
    return get_config().get("predict_confidence", {})


@dataclass
class Hypothesis:
    reaction: Reaction
    confidence: float
    analog_reaction_id: int
    analog_molecule_id: int
    direction: str          # "forward" (від старту) або "backward" (до цілі)
    explanation: str = ""


def _stored_to_molecule(m: StoredMolecule) -> Molecule:
    return Molecule(
        smiles=m.smiles, inchikey=m.inchikey, formula=m.formula,
        mol_weight=m.mol_weight, name=m.name, source=m.source,
    )


def _structural_overlap_ratio(smiles_a: str, smiles_b: str) -> Optional[float]:
    """A cheap approximation of atom mapping / reaction-SMARTS matching.
    Computes the Maximum Common Substructure (MCS) between the query and
    the analog molecule, and returns what fraction of the smaller
    molecule's atoms fall within that shared core -- 1.0 means the
    smaller molecule is almost entirely a substructure of the larger one
    (a very plausible analogy), 0.0 means there is essentially no shared
    scaffold (the analogy rests on embedding similarity alone, with no
    real structural support).

    This is not a full atom mapping of the reaction center (that would
    need reaction SMARTS / an RXN mapper and substantially more
    computation over millions of possible pairs), but it is cheap
    (milliseconds per pair) and reliably filters out analogies where the
    embedding space pulled together structurally unrelated molecules."""
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return None
    smaller = min(mol_a.GetNumAtoms(), mol_b.GetNumAtoms())
    if smaller == 0:
        return None
    try:
        # rdFMCS.FindMCS only accepts an integer number of seconds for its
        # timeout -- a fractional value raises ArgumentError, which a bare
        # `except Exception` would otherwise swallow silently and turn
        # into None for every pair. This call runs up to top_k_neighbors
        # times per hypothesis seed node, so the timeout matters for
        # overall performance: 1 second is still enough for the vast
        # majority of ordinary organic pairs (which typically finish in
        # milliseconds), while pathological large molecules are cut off
        # earlier and more cheaply.
        result = rdFMCS.FindMCS(
            [mol_a, mol_b], timeout=1,
            ringMatchesRingOnly=True, completeRingsOnly=False,
        )
    except Exception:
        return None
    if result.canceled:
        return None
    return result.numAtoms / smaller


def _generate_side_hypotheses(
    repo: ChemRepository,
    embedding_index: EmbeddingIndex,
    query_molecule_id: int,
    direction: str,
    top_k_neighbors: int,
    min_similarity: float,
    max_hypotheses: int,
    exclude_neighbor_ids: Optional[set] = None,
    min_structural_overlap: float = 0.25,
) -> List[Hypothesis]:
    """direction='forward': look for what query_molecule might turn into,
    by analogy with what similar molecules react to become.
    direction='backward': look for what query_molecule might have formed
    from.

    exclude_neighbor_ids: molecules that must not be used as a
    "structural analog" for the comparison -- primarily hub molecules
    (water, O2, HCl, etc., see chemgraph.hub_detection). Comparing
    embedding similarity against water isn't meaningful: it is tiny and
    either superficially "similar" to everything or dissimilar to
    everything depending on the fingerprint, and its reactions
    (hydrolysis, neutralization) are so generic that an analogy built on
    it carries no real chemical information -- it only produces noisy
    hypotheses.

    min_structural_overlap: the minimum MCS-overlap fraction (see
    _structural_overlap_ratio) between the query and a candidate
    neighbor, below which the neighbor is discarded entirely before any
    hypotheses are generated from it -- a structural-grounding filter
    independent of embedding similarity."""
    query_stored = repo.get_molecule_by_id(query_molecule_id)
    if query_stored is None:
        return []
    query_mol = _stored_to_molecule(query_stored)

    exclude_neighbor_ids = exclude_neighbor_ids or set()
    # exclude_neighbor_ids is typically hub_nodes (~4000) + hard_block_nodes
    # (~300) on the real database, so requesting nearest() for
    # top_k_neighbors + len(exclude_neighbor_ids) neighbors directly would
    # mean asking for thousands of candidates just to filter most of them
    # back out. The bounded buffer below is normally enough: excluded
    # nodes (hubs/solvents) are a tiny fraction of the millions of
    # molecules in the database, so the nearest few dozen candidates
    # rarely contain many of them.
    buffer_k = min(top_k_neighbors * 5 + 20, top_k_neighbors + len(exclude_neighbor_ids))
    raw_neighbors = embedding_index.nearest(query_molecule_id, k=buffer_k)
    neighbors = [(mid, sim) for mid, sim in raw_neighbors if mid not in exclude_neighbor_ids][:top_k_neighbors]
    hypotheses: List[Hypothesis] = []

    for neighbor_id, similarity in neighbors:
        if similarity < min_similarity:
            continue

        neighbor_stored = repo.get_molecule_by_id(neighbor_id)
        if neighbor_stored is None:
            continue
        structural_overlap = _structural_overlap_ratio(query_mol.smiles, neighbor_stored.smiles)
        # structural_overlap is None means SMILES parsing or MCS failed:
        # don't block or penalize the hypothesis for it -- insufficient
        # information, not evidence against it
        if structural_overlap is not None and structural_overlap < min_structural_overlap:
            continue

        analog_reactions: List[StoredReaction] = (
            repo.reactions_consuming(neighbor_id) if direction == "forward"
            else repo.reactions_producing(neighbor_id)
        )

        for analog in analog_reactions:
            if analog.is_hypothesis:
                continue  # never build a hypothesis on top of another hypothesis

            if direction == "forward":
                # query replaces the analogous reactant; the products are taken
                # as-is from the analog reaction (a simplification -- see README, "Limitations")
                other_reactant_ids = [rid for rid in analog.reactant_ids if rid != neighbor_id]
                other_reactants = [repo.get_molecule_by_id(rid) for rid in other_reactant_ids]
                other_reactants = [r for r in other_reactants if r is not None]
                product_stored = [repo.get_molecule_by_id(pid) for pid in analog.product_ids]
                product_stored = [p for p in product_stored if p is not None]
                if not product_stored:
                    continue

                reactants = [query_mol] + [_stored_to_molecule(r) for r in other_reactants]
                products = [_stored_to_molecule(p) for p in product_stored]
            else:
                other_product_ids = [pid for pid in analog.product_ids if pid != neighbor_id]
                other_products = [repo.get_molecule_by_id(pid) for pid in other_product_ids]
                other_products = [p for p in other_products if p is not None]
                reactant_stored = [repo.get_molecule_by_id(rid) for rid in analog.reactant_ids]
                reactant_stored = [r for r in reactant_stored if r is not None]
                if not reactant_stored:
                    continue

                reactants = [_stored_to_molecule(r) for r in reactant_stored]
                products = [query_mol] + [_stored_to_molecule(p) for p in other_products]

            hyp_reaction = Reaction(
                reactants=reactants,
                products=products,
                reaction_type=analog.reaction_type,
                conditions={"generated_by": "ChemPredict", "analog_reaction_id": analog.id},
                source="chempredict_hypothesis",
                source_id=f"hyp_from_rxn_{analog.id}",
                raw_smiles=None,
            )

            mbs = mass_balance_score(hyp_reaction)
            freq_factor = min(1.0, 0.5 + 0.1 * analog.frequency)
            overlap_factor = structural_overlap if structural_overlap is not None else 0.5

            # Atom-balance check (heavy atoms, specifically carbon), without
            # any "magic atoms": the structural filter (MCS) alone doesn't
            # catch cases where the hypothetical product (copied as-is from
            # the analog reaction) ends up with a different carbon count
            # than it should if the same net transformation were applied to
            # the query instead of to the analog. We compute how much
            # carbon the analog step actually added/removed
            # (delta_analog = C(analog product) - C(analog neighbor)), and
            # check whether that is consistent with the actual carbon
            # difference between the query and the hypothetical product.
            c_query = carbon_count_from_formula(query_mol.formula)
            c_neighbor = carbon_count_from_formula(neighbor_stored.formula)
            main_hyp_product = max(products, key=lambda m: m.mol_weight or 0.0) if direction == "forward" else query_mol
            main_hyp_reactant = query_mol if direction == "forward" else max(reactants, key=lambda m: m.mol_weight or 0.0)
            c_hyp_product = carbon_count_from_formula(main_hyp_product.formula)
            c_hyp_reactant = carbon_count_from_formula(main_hyp_reactant.formula)
            main_analog_other = (
                max(product_stored, key=lambda m: m.mol_weight or 0.0) if direction == "forward"
                else max(reactant_stored, key=lambda m: m.mol_weight or 0.0)
            )
            c_analog_other = carbon_count_from_formula(main_analog_other.formula)

            conf_cfg = _confidence_cfg()
            carbon_tolerance = conf_cfg.get("atom_balance_carbon_tolerance", 2)
            fg_delta_budget = conf_cfg.get("functional_group_delta_budget", 4)

            atom_balance_ok = True
            if None not in (c_query, c_neighbor, c_hyp_product, c_hyp_reactant, c_analog_other):
                delta_analog = c_analog_other - c_neighbor if direction == "forward" else c_neighbor - c_analog_other
                expected = c_query + delta_analog if direction == "forward" else c_query - delta_analog
                actual = c_hyp_product if direction == "forward" else c_hyp_reactant
                # A tolerance of a few carbon atoms (default +-2) avoids
                # rejecting a hypothesis over a small branch (methyl,
                # acetyl, etc.), while a larger, systematic discrepancy is a
                # strong sign of atoms appearing or vanishing with no real
                # transformation behind them.
                if abs(expected - actual) > carbon_tolerance:
                    atom_balance_ok = False

            # Calibrated on real examples: one meaningful functional-group
            # swap (acid -> ester, alcohol -> ether) yields delta=2 under
            # this counting scheme (one pattern disappears, another
            # appears), so "1-2 groups changed" corresponds to
            # delta <= fg_delta_budget (default 4, i.e. up to two such
            # swaps at once). A higher delta suggests the step is actually
            # compressing several real reaction stages into one.
            fg_delta = functional_group_delta(main_hyp_reactant.smiles, main_hyp_product.smiles)
            functional_groups_ok = fg_delta <= fg_delta_budget

            # If a hypothetical step introduces nitrogen (present in the
            # product but not the reactant), one of the co-reagents
            # borrowed from the analog reaction must be a known
            # nitrogen-donor reagent (an amine, hydrazine, hydroxylamine,
            # nitrate, etc.) -- otherwise the nitrogen would be appearing
            # from nowhere.
            n_reactant = functional_group_counts(main_hyp_reactant.smiles)
            n_product = functional_group_counts(main_hyp_product.smiles)
            n_gained = any(
                n_product.get(k, 0) > n_reactant.get(k, 0)
                for k in ("primary_amine", "secondary_amine", "tertiary_amine",
                          "nitro", "nitrile", "hydrazine", "hydroxylamine", "oxime")
            )
            nitrogen_source_ok = True
            if n_gained:
                other_mols = other_reactants if direction == "forward" else other_products
                nitrogen_source_ok = any(has_nitrogen_source(m.smiles) for m in other_mols)

            # If the hypothetical product lost a halogen that was present
            # in the reactant, and none of the analog reaction's
            # co-reagents/co-products is a known reduction/dehalogenation
            # source (Pd, Zn, Mg, Ni, hydride reducers -- see
            # chemdata.functional_groups.has_dehalogenation_source), the
            # halogen most likely just disappeared because the product was
            # copied from the analog, not because a real dehalogenation
            # took place.
            n_halide_reactant = n_reactant.get("halide", 0)
            n_halide_product = n_product.get("halide", 0)
            halogen_lost = n_halide_reactant > n_halide_product
            dehalogenation_source_ok = True
            if halogen_lost:
                other_mols_dehal = other_reactants if direction == "forward" else other_products
                dehalogenation_source_ok = any(
                    has_dehalogenation_source(m.smiles) for m in other_mols_dehal
                )

            confidence = round(
                0.35 * similarity + 0.20 * overlap_factor + 0.25 * mbs + 0.20 * freq_factor, 4
            )
            if not atom_balance_ok:
                # a strong penalty, not outright rejection -- other signals (MCS, similarity) still have a say
                confidence *= conf_cfg.get("atom_balance_penalty", 0.5)
            if not functional_groups_ok:
                confidence *= conf_cfg.get("functional_group_penalty", 0.6)
            if not nitrogen_source_ok:
                confidence *= conf_cfg.get("nitrogen_source_penalty", 0.5)
            if not dehalogenation_source_ok:
                # a lost halogen with no source reagent present is a strong sign of an erroneously copied product
                confidence *= conf_cfg.get("dehalogenation_source_penalty", 0.4)

            # Hypotheses with confidence below min_confidence_hard never
            # enter the working graph at all; in
            # [min_confidence_hard, min_confidence_soft) a hypothesis is
            # kept only if both the structural overlap (shared scaffold)
            # and the atom-balance check are satisfied. The thresholds
            # (config.yaml, predict_confidence:) are deliberately
            # permissive, leaving most of the filtering to ChemRank
            # downstream (via the is_peripheral/pair_mass_ratio/
            # pair_carbon_ratio penalties) rather than rejecting hypotheses
            # at generation time.
            min_confidence_hard = conf_cfg.get("min_confidence_hard", 0.3)
            min_confidence_soft = conf_cfg.get("min_confidence_soft", 0.5)
            min_overlap_soft = conf_cfg.get("min_overlap_for_soft_band", 0.35)
            if confidence < min_confidence_hard:
                continue
            if confidence < min_confidence_soft and (overlap_factor < min_overlap_soft or not atom_balance_ok):
                continue

            direction_word = "продукт" if direction == "forward" else "реагент"
            overlap_txt = f"{structural_overlap:.2f}" if structural_overlap is not None else "н/д"
            explanation = (
                f"аналогія з реакцією №{analog.id} ({direction_word}, similarity={similarity:.2f}, "
                f"MCS={overlap_txt})"
            )

            hypotheses.append(Hypothesis(
                reaction=hyp_reaction,
                confidence=confidence,
                analog_reaction_id=analog.id,
                analog_molecule_id=neighbor_id,
                direction=direction,
                explanation=explanation,
            ))

        if len(hypotheses) >= max_hypotheses * 3:
            break

    hypotheses.sort(key=lambda h: h.confidence, reverse=True)
    return hypotheses[:max_hypotheses]


def _try_coupling_hypothesis(
    repo: ChemRepository,
    embedding_index: EmbeddingIndex,
    source_id: int,
    target_id: int,
    exclude_neighbor_ids: Optional[set] = None,
    top_k_neighbors: int = 8,
    min_similarity: float = 0.35,
    min_structural_overlap: float = 0.25,
) -> Optional[Hypothesis]:
    """Checks for a "homo-coupling" hypothesis: query + query -> target,
    for when the target is roughly twice the mass of the starting
    material and shares its scaffold, and the database has a real
    precedent for that reaction class.

    This is deliberately not a full template-transfer mechanism: freely
    substituting a new product would need atom mapping, which the
    project doesn't have, and without it there is a real risk of
    proposing a structurally invalid "product". Instead this is a
    narrow, cheaply verifiable bridge: it never invents a new product --
    it only checks whether the query's own target already looks like a
    plausible homo-coupling product of the query (by size and shared
    scaffold), and whether the database has at least one real precedent
    of that structural class taking part in a 2-reactants -> 1-product
    reaction of this kind. It fires only when all of the following hold:

      1. carbon_count(target) / carbon_count(start) is in [1.6, 2.4]
         (allowing for a linking bridge or a small atom loss during
         condensation, e.g. H2 loss in a benzoin condensation);
      2. the MCS overlap (the same "poor man's" atom-mapping
         approximation used by _structural_overlap_ratio above) between
         START and TARGET is above min_structural_overlap -- the target
         genuinely looks like two starting molecules joined together,
         not just an unrelated molecule of roughly twice the mass;
      3. the database has a real (non-hypothesis, non-hub,
         non-hard-block) reaction with exactly 2 reactants and 1
         product, where both reactants are structurally close to the
         start (MCS >= min_structural_overlap) -- confirming that this
         structural class actually takes part in two-equivalents
         coupling reactions, not just that it theoretically could.

    Returns the best (highest-confidence) "start + start -> target"
    hypothesis found (with products = [target] taken literally, not an
    invented product), or None if no condition is met. The function is
    deliberately cheap for queries where scaffold doubling doesn't apply
    at all -- the carbon_count check is a plain numeric comparison that
    filters out the vast majority of queries before any MCS/embedding
    search is attempted."""
    source = repo.get_molecule_by_id(source_id)
    target = repo.get_molecule_by_id(target_id)
    if source is None or target is None:
        return None

    c_source = carbon_count_from_formula(source.formula)
    c_target = carbon_count_from_formula(target.formula)
    if not c_source or not c_target:
        return None
    ratio = c_target / c_source
    if not (1.6 <= ratio <= 2.4):
        return None

    scaffold_overlap = _structural_overlap_ratio(source.smiles, target.smiles)
    if scaffold_overlap is None or scaffold_overlap < min_structural_overlap:
        return None

    exclude_neighbor_ids = exclude_neighbor_ids or set()
    neighbor_candidates = embedding_index.nearest(source_id, k=top_k_neighbors * 5 + 20)

    best: Optional[Hypothesis] = None
    checked = 0
    for neighbor_id, similarity in neighbor_candidates:
        if neighbor_id in exclude_neighbor_ids or neighbor_id in (source_id, target_id):
            continue
        if similarity < min_similarity:
            continue
        checked += 1
        if checked > top_k_neighbors:
            break

        neighbor = repo.get_molecule_by_id(neighbor_id)
        if neighbor is None:
            continue

        for rxn in repo.reactions_consuming(neighbor_id):
            if rxn.is_hypothesis or len(rxn.reactant_ids) != 2 or len(rxn.product_ids) != 1:
                continue
            other_id = next((rid for rid in rxn.reactant_ids if rid != neighbor_id), None)
            if other_id is None:
                continue
            other = repo.get_molecule_by_id(other_id)
            if other is None:
                continue
            other_overlap = _structural_overlap_ratio(source.smiles, other.smiles)
            if other_overlap is None or other_overlap < min_structural_overlap:
                continue

            # both reactants of the precedent are structurally related to the
            # start -- a real "cross" signal: this structural class takes part
            # in 2-reactants -> 1-product coupling reactions.
            hyp_reaction = Reaction(
                reactants=[_stored_to_molecule(source), _stored_to_molecule(source)],
                products=[_stored_to_molecule(target)],
                reaction_type=rxn.reaction_type,
                conditions={"generated_by": "ChemPredict_coupling", "analog_reaction_id": rxn.id},
                source="chempredict_hypothesis",
                source_id=f"hyp_coupling_from_rxn_{rxn.id}",
                raw_smiles=None,
            )
            mbs = mass_balance_score(hyp_reaction)
            freq_factor = min(1.0, 0.5 + 0.1 * rxn.frequency)
            confidence = round(
                0.30 * similarity + 0.25 * scaffold_overlap + 0.25 * mbs + 0.20 * freq_factor, 4
            )
            if confidence < _confidence_cfg().get("min_confidence_hard", 0.3):
                continue

            explanation = (
                f"гомосполучення (2 екв. старту) за аналогією з перехресною "
                f"реакцією №{rxn.id} (similarity={similarity:.2f}, "
                f"MCS(старт,ціль)={scaffold_overlap:.2f}, MCS(старт,другий реагент)={other_overlap:.2f})"
            )
            candidate = Hypothesis(
                reaction=hyp_reaction, confidence=confidence,
                analog_reaction_id=rxn.id, analog_molecule_id=neighbor_id,
                direction="forward", explanation=explanation,
            )
            if best is None or candidate.confidence > best.confidence:
                best = candidate

    return best


def should_run_predict(real_path_reachable: bool, force_always: bool = False) -> bool:
    """Decides whether ChemPredict should generate hypotheses at all.

    Hypothesis generation should be skipped when a real (non-
    hypothetical) path already connects source and target: adding
    hypothetical edges in that case only gives them a chance to outrank
    a real FACT/TEMPLATE path in ChemRank/find_k_best_paths, without
    adding any value.

    This is a pure function (trivially unit-testable without a graph or
    a database) -- the decision of whether force_generate=True is
    worthwhile is factored out of cli.py so it can be tested in
    isolation from the rest of the search pipeline.

    real_path_reachable: whether the target is already reachable without
    any hypothesis (bidirectional_reachable, before reconstruct_graph_gap
    is called).
    force_always: True restores the old "always generate, for
    comparison" behavior -- config.yaml: predict.force_always_generate
    (default False)."""
    return bool(force_always) or not bool(real_path_reachable)


def path_is_reliable(path) -> bool:
    """should_run_predict() above needs to know whether a reliable (FACT
    or TEMPLATE, not HYPOTHESIS) path exists -- a raw
    bidirectional_reachable() bool isn't enough, since reachable=True can
    also happen when the only connection goes through a hypothesis edge
    that was persisted to the database by a previous run
    (persist_to_db=True). Factored out as its own function (rather than
    inlined in cli.py/api.py) so it can be unit-tested in isolation, and
    so both callers (cmd_search/search) use exactly the same check
    instead of two independent copies of the same worst_layer(...)
    expression.

    path: a ReactionPath (chemsearch.pathfinder) from
    find_k_best_paths(k=1..), or None/a path with no steps -- both count
    as "not reliable" (no path means nothing to trust)."""
    if path is None or not path.steps:
        return False
    return worst_layer(step.layer for step in path.steps) != LAYER_HYPOTHESIS


@dataclass
class ReconstructionResult:
    used_hypotheses: List[Hypothesis] = field(default_factory=list)
    reachable: bool = False
    hops_used: int = 0


def reconstruct_graph_gap(
    repo: ChemRepository,
    graph: nx.MultiDiGraph,
    embedding_index: EmbeddingIndex,
    source_id: int,
    target_id: int,
    top_k_neighbors: int = 8,
    min_similarity: float = 0.35,
    max_hypotheses_per_gap: int = 5,
    max_hypothesis_hops: int = 2,
    max_depth: int = 8,
    persist_to_db: bool = False,
    hub_nodes: Optional[set] = None,
    min_structural_overlap: float = 0.25,
    hard_block_nodes: Optional[set] = None,
    target_analog_nodes: Optional[set] = None,
    force_generate: bool = False,
    max_search_seconds: Optional[float] = 120.0,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> ReconstructionResult:
    """Main "graph self-healing" function. Iteratively (up to
    max_hypothesis_hops times) extends the graph with hypothetical
    reactions from the source and target molecules, until a path is
    found or the iteration limit is exhausted.

    hub_nodes: hub molecules (water, O2, HCl, etc.) that must not be
    used as a "structural analog" when generating hypotheses (unless the
    hub is itself source_id/target_id, in which case the exclusion
    doesn't apply, since that is what the user explicitly asked for).

    hard_block_nodes: (chemgraph.structure_constraints) bare ions and
    denylisted solvents. These are also excluded from the internal
    reachability check here, not only from find_k_best_paths -- otherwise
    reconstruct_graph_gap could report the target as reachable through a
    path that runs through a blocked node, while find_k_best_paths
    (which does respect hard_block_nodes) would then return no path at
    all: "graph extended, path found" here but no detailed route there.
    Avoiding these nodes here as well keeps the two checks consistent
    with each other.

    target_analog_nodes: (see pathfinder.py's find_k_best_paths
    docstring for the full rationale) -- the same consideration as with
    hard_block_nodes above applies to this filter too: without excluding
    these here, the internal reachability check could report
    reachable=True through a path that uses a target analog as a
    reactant directly into the target or another analog, an edge
    find_k_best_paths forbids. These nodes are conservatively treated as
    fully blocked for the internal reachability check (simpler, and
    never more optimistic than a partial, asymmetric implementation
    here) -- intentionally broader than find_k_best_paths' actual filter
    (which only blocks edges leading into the target cloud, not the
    reactant role in general), so this can occasionally under-report
    reachability at the margin and trigger hypothesis generation
    unnecessarily. That isn't a correctness bug (hypotheses are still
    generated correctly), just a missed "exit early without hypotheses"
    optimization in a rare edge case. Hypothesis generation itself
    (exclude_ids_at_target/exclude_ids_base below) uses the narrower
    version that matches pathfinder.py's actual scope.

    force_generate: generate hypotheses even when the real graph is
    already reachable without them -- useful for comparison/debugging
    ("what would ChemPredict suggest here if the real data weren't
    enough"). Default False (hypotheses are generated only when actually
    needed).

    max_search_seconds: a hang guard (the same class of problem as in
    find_k_best_paths/bidirectional_explore). Each hop generates
    hypotheses for several frontier nodes (a nearest-neighbor search plus
    an MCS computation per candidate) -- in the worst case (e.g. a
    pathologically large molecule whose MCS computation doesn't even
    finish within its own per-pair timeout), the cumulative time is
    worth bounding too. When it triggers, further hops stop and whatever
    was collected so far is returned.

    If persist_to_db=True, confirmed (graph-added) hypotheses are also
    saved to the database as is_hypothesis=1 -- useful when the user
    wants to keep the generated hypotheses for further analysis.

    progress_callback: an optional callback(done, total), invoked before
    attempting the coupling hypothesis (done=0), at the start of each
    regular extension hop (done=1..max_hypothesis_hops), and once more at
    the end with done=total -- so a CLI caller (chempath/cli.py,
    cmd_search) can show progress without changing the search logic
    itself.
    """
    result = ReconstructionResult()
    _t0 = time.time()

    # target_analog_nodes is excluded from analog candidates only for
    # backward hypothesis generation from the target node itself (see
    # mid_exclude below), not globally on every hop from both directions
    # -- excluding it globally would also forbid legitimate analogies far
    # from the target that have nothing to do with the "analog of the
    # target gets cut off right before the target" pattern this filter
    # targets. exclude_ids_base (without target_analog) is used
    # everywhere else; the full exclude_ids (with target_analog) is used
    # only for backward generation from target_id itself (below, in the
    # hop loop), where that pattern actually occurs.
    exclude_ids_base = ((hub_nodes or set()) | (hard_block_nodes or set())) - {source_id, target_id}
    target_analog_only = (target_analog_nodes or set()) - {source_id, target_id}
    exclude_ids_at_target = exclude_ids_base | target_analog_only
    block_for_reachability = (
        (hard_block_nodes or set()) | (target_analog_nodes or set())
    ) - {source_id, target_id}

    # Rather than always seeding hypothesis generation from the raw
    # source_id/target_id, first explore how far real (non-hypothetical)
    # edges already reach from each side (bidirectional_explore), and
    # seed the hypothesis frontiers from the deepest nodes actually
    # reached -- where the real data actually runs out and the real gap
    # begins. If the real graph is already reachable without any
    # hypothesis, no reconstruction is needed at all (unless
    # force_generate=True).
    _reachable0, _meeting0, fwd_visited, bwd_visited = bidirectional_explore(
        graph, source_id, target_id, max_depth=max_depth, hard_block_nodes=block_for_reachability,
    )
    if _reachable0 and not force_generate:
        result.reachable = True
        return result
    if _reachable0:
        result.reachable = True

    # Before falling back to the regular per-node hypothesis extension,
    # try the narrower and safer "homo-coupling" hypothesis (two
    # equivalents of the starting material) -- see
    # _try_coupling_hypothesis docstring. This is not a full
    # reaction-template transfer mechanism, just a narrowly targeted
    # heuristic covering a common scaffold-doubling case.
    if progress_callback is not None:
        progress_callback(0, max_hypothesis_hops + 1)
    coupling_hyp = _try_coupling_hypothesis(
        repo, embedding_index, source_id, target_id,
        exclude_neighbor_ids=exclude_ids_base,
        top_k_neighbors=top_k_neighbors,
        min_similarity=min_similarity,
        min_structural_overlap=min_structural_overlap,
    )
    if coupling_hyp is not None:
        if persist_to_db:
            rid = repo.add_reaction(coupling_hyp.reaction, is_hypothesis=True,
                                     hypothesis_confidence=coupling_hyp.confidence)
            repo.commit()
            stored = repo.get_reaction(rid)
            add_hypothesis_edge(graph, stored)
        else:
            _add_transient_hypothesis_edge(graph, coupling_hyp)
        result.used_hypotheses.append(coupling_hyp)
        result.reachable = True
        if not force_generate:
            return result

    max_fwd_depth = max(fwd_visited.values()) if fwd_visited else 0
    max_bwd_depth = max(bwd_visited.values()) if bwd_visited else 0
    # Each additional seed node means another nearest() call plus up to
    # top_k_neighbors MCS computations, and MCS itself is relatively
    # slow, so the number of seed nodes is capped. This still catches a
    # genuine gap (not just one arbitrary point) without multiplying the
    # query cost when many nodes happen to sit at the same frontier
    # depth.
    _MAX_SEED_NODES = 4
    frontier_forward = {n for n, d in fwd_visited.items() if d == max_fwd_depth} or {source_id}
    frontier_backward = {n for n, d in bwd_visited.items() if d == max_bwd_depth} or {target_id}
    if len(frontier_forward) > _MAX_SEED_NODES:
        frontier_forward = set(list(frontier_forward)[:_MAX_SEED_NODES])
    if len(frontier_backward) > _MAX_SEED_NODES:
        frontier_backward = set(list(frontier_backward)[:_MAX_SEED_NODES])

    for hop in range(1, max_hypothesis_hops + 1):
        if progress_callback is not None:
            progress_callback(hop, max_hypothesis_hops + 1)
        if max_search_seconds is not None and (time.time() - _t0) > max_search_seconds:
            break
        new_hypotheses: List[Hypothesis] = []

        for mid in list(frontier_forward):
            new_hypotheses += _generate_side_hypotheses(
                repo, embedding_index, mid, "forward",
                top_k_neighbors, min_similarity, max_hypotheses_per_gap,
                exclude_neighbor_ids=exclude_ids_base,
                min_structural_overlap=min_structural_overlap,
            )
        for mid in list(frontier_backward):
            # target_analog is excluded from candidates only when looking
            # for an analog specifically for the target node itself
            # (mid == target_id, i.e. the first hop from the target side)
            # -- the literal "analog of the target gets cut off" pattern.
            # At deeper backward nodes (mid != target_id, already a hop
            # removed from the target itself) a target analog is a
            # normal, legitimate analogy candidate, just as on the
            # forward side.
            mid_exclude = exclude_ids_at_target if mid == target_id else exclude_ids_base
            new_hypotheses += _generate_side_hypotheses(
                repo, embedding_index, mid, "backward",
                top_k_neighbors, min_similarity, max_hypotheses_per_gap,
                exclude_neighbor_ids=mid_exclude,
                min_structural_overlap=min_structural_overlap,
            )

        if not new_hypotheses:
            break

        next_forward = set()
        next_backward = set()

        for hyp in new_hypotheses:
            if persist_to_db:
                rid = repo.add_reaction(hyp.reaction, is_hypothesis=True,
                                         hypothesis_confidence=hyp.confidence)
                repo.commit()
                stored = repo.get_reaction(rid)
                add_hypothesis_edge(graph, stored)
            else:
                _add_transient_hypothesis_edge(graph, hyp)

            result.used_hypotheses.append(hyp)

            if hyp.direction == "forward":
                for m in hyp.reaction.products:
                    node_id = _graph_node_id_for_molecule(graph, m)
                    if node_id is not None:
                        next_forward.add(node_id)
            else:
                for m in hyp.reaction.reactants:
                    node_id = _graph_node_id_for_molecule(graph, m)
                    if node_id is not None:
                        next_backward.add(node_id)

        reachable, _ = bidirectional_reachable(
            graph, source_id, target_id, max_depth=max_depth,
            hard_block_nodes=block_for_reachability,
        )
        result.hops_used = hop
        if reachable:
            result.reachable = True
            break

        frontier_forward |= next_forward
        frontier_backward |= next_backward

    if progress_callback is not None:
        progress_callback(max_hypothesis_hops + 1, max_hypothesis_hops + 1)

    return result


def _add_transient_hypothesis_edge(graph: nx.MultiDiGraph, hyp: Hypothesis) -> None:
    """Додає гіпотезу в граф як тимчасове ребро, НЕ записуючи її в базу
    даних -- ребро існує лише в оперативній пам'яті на час поточного
    пошуку (це і є "тимчасова добудова графа" з опису алгоритму)."""
    reactant_nodes = [_ensure_transient_node(graph, m) for m in hyp.reaction.reactants]
    product_nodes = [_ensure_transient_node(graph, m) for m in hyp.reaction.products]
    edge_key = f"hyp_{hyp.analog_reaction_id}_{hyp.direction}_{id(hyp)}"
    for r in reactant_nodes:
        for p in product_nodes:
            if r == p:
                continue
            graph.add_edge(
                r, p, key=edge_key,
                reaction_id=-1, reaction_type=hyp.reaction.reaction_type,
                frequency=1, is_hypothesis=True,
                hypothesis_confidence=hyp.confidence,
                # Transient hypothesis edges are added directly via
                # graph.add_edge (not through
                # graph_builder._add_reaction_edges), so layer isn't set
                # automatically -- it is always LAYER_HYPOTHESIS here
                # (is_hypothesis=True above, unconditionally).
                layer=LAYER_HYPOTHESIS,
                mass_balance_score=mass_balance_score(hyp.reaction),
                pair_mass_ratio=pair_mass_ratio(graph, r, p),
                n_coreactants=len(reactant_nodes) - 1, n_coproducts=len(product_nodes) - 1,
                explanation=hyp.explanation,
            )


def _ensure_transient_node(graph: nx.MultiDiGraph, mol: Molecule) -> int:
    """Знаходить існуючий вузол графа за InChIKey (через кешований індекс),
    або створює тимчасовий вузол з негативним id (щоб не конфліктувати з
    реальними id з бази)."""
    index = get_inchikey_index(graph)
    existing = index.get(mol.inchikey)
    if existing is not None:
        return existing
    # створюємо новий тимчасовий вузол з негативним id
    existing_neg = [n for n in graph.nodes if isinstance(n, int) and n < 0]
    new_id = min(existing_neg) - 1 if existing_neg else -1
    graph.add_node(new_id, smiles=mol.smiles, inchikey=mol.inchikey,
                    formula=mol.formula, mol_weight=mol.mol_weight,
                    name=mol.name, is_transient=True)
    register_node_in_index(graph, new_id, mol.inchikey)
    return new_id


def _graph_node_id_for_molecule(graph: nx.MultiDiGraph, mol: Molecule) -> Optional[int]:
    return get_inchikey_index(graph).get(mol.inchikey)
