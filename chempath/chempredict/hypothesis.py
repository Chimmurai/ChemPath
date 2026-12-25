"""chempredict.hypothesis: hypotheses about reactions that are missing from the database.

When the graph has a gap between the start and the target, ChemPredict
  1. takes the deepest nodes the real graph reaches from each side (at most 4 per side);
  2. for each of them finds the nearest neighbours by similarity (embedding_store);
  3. copies a real reaction of a neighbour onto the node ("the neighbour reacts like this, so
     this molecule probably reacts similarly") and scores it with a confidence;
  4. adds the accepted hypotheses to the graph as TEMPORARY edges (is_hypothesis=True) and
     repeats for up to max_hypothesis_hops hops until the two sides meet.
Hypotheses are never built on other hypotheses. The temporary edges are removed after each
search (clear_transient_hypotheses); nothing is written to the database.

Right after the real edges have been explored (before the neighbour hypotheses of step 2) one more kind
is tried, "doubling" (start + start -> target); see _try_coupling_hypothesis. It is always part of the search.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import networkx as nx
from rdkit import Chem
from rdkit.Chem import rdFMCS

from chempath.chemdata.molecule import Molecule
from chempath.chemdata.reaction import Reaction, mass_balance_score
from chempath.chemdata.functional_groups import (
    functional_group_delta, has_nitrogen_source, functional_group_counts, has_dehalogenation_source,
)
from chempath.chemembedding.embedding_store import EmbeddingIndex
from chempath.chemgraph.graph import get_inchikey_index, register_node_in_index, pair_mass_ratio
from chempath.chemgraph.structure_constraints import carbon_count_from_formula
from chempath.chemsearch.pathfinder import bidirectional_reachable, bidirectional_explore
from chempath.chemstorage.repository import ChemRepository, StoredMolecule, StoredReaction

_MAX_SEED_NODES = 4       # deepest nodes of each front used as seeds
_NITROGEN_GAIN_GROUPS = (
    "primary_amine", "secondary_amine", "tertiary_amine", "nitro", "nitrile", "hydrazine", "hydroxylamine", "oxime",
)


@dataclass
class Hypothesis:
    """A proposed reaction copied from a neighbour molecule, with its confidence in [0, 1].

    analog_reaction_id / analog_molecule_id point to the real reaction and the real molecule it was copied from.
    """

    reaction: Reaction
    confidence: float
    analog_reaction_id: int
    analog_molecule_id: int
    direction: str          # "forward" (from the start side) or "backward" (towards the target side)
    explanation: str = ""


def _stored_to_molecule(m: StoredMolecule) -> Molecule:
    """Database row -> Molecule record."""
    return Molecule(smiles=m.smiles, inchikey=m.inchikey, formula=m.formula, mol_weight=m.mol_weight, name=m.name)


def _structural_overlap_ratio(smiles_a: str, smiles_b: str) -> Optional[float]:
    """Share of atoms of the smaller molecule that belong to the maximum common substructure (MCS):
    1.0 = the smaller molecule is a substructure of the larger one, 0.0 = nothing in common.
    None if a SMILES cannot be parsed or the MCS search timed out (then no decision is made on it)."""
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return None
    smaller = min(mol_a.GetNumAtoms(), mol_b.GetNumAtoms())
    if smaller == 0:
        return None
    try:
        # rdFMCS accepts only whole seconds as timeout
        result = rdFMCS.FindMCS([mol_a, mol_b], timeout=1, ringMatchesRingOnly=True, completeRingsOnly=False)
    except Exception:
        return None
    if result.canceled:
        return None
    return result.numAtoms / smaller


def _generate_side_hypotheses(
    repo: ChemRepository, embedding_index: EmbeddingIndex, query_molecule_id: int, direction: str,
    predict_cfg: dict, conf_cfg: dict, exclude_neighbor_ids: set,
) -> List[Hypothesis]:
    """direction='forward': what can query_molecule turn into (by analogy with what similar molecules turn into).
    direction='backward': what can query_molecule be made from.
    exclude_neighbor_ids: molecules that must not serve as an analogue (hubs, stop nodes)."""
    top_k_neighbors = predict_cfg["top_k_neighbors"]
    min_similarity = predict_cfg["min_similarity"]
    max_hypotheses = predict_cfg["max_hypotheses_per_gap"]
    min_structural_overlap = predict_cfg["min_structural_overlap"]

    query_stored = repo.get_molecule_by_id(query_molecule_id)
    if query_stored is None:
        return []
    query_mol = _stored_to_molecule(query_stored)

    # Ask for a limited buffer of neighbours, not for len(exclude) + k: the excluded molecules
    # are a tiny share of the database and are rarely among the nearest.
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
        if structural_overlap is not None and structural_overlap < min_structural_overlap:
            continue

        analog_reactions: List[StoredReaction] = (
            repo.reactions_consuming(neighbor_id) if direction == "forward"
            else repo.reactions_producing(neighbor_id)
        )

        for analog in analog_reactions:
            if analog.is_hypothesis:
                continue  # no hypotheses on hypotheses

            if direction == "forward":
                # the query replaces the neighbour as a reactant; the products stay those of the analogue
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

            hyp_reaction = Reaction(reactants=reactants, products=products, reaction_type=analog.reaction_type)

            mbs = mass_balance_score(hyp_reaction)
            overlap_factor = structural_overlap if structural_overlap is not None else 0.5

            # Carbon balance: the analogue added/removed delta carbons; the same must hold for the query.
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

            carbon_tolerance = conf_cfg["atom_balance_carbon_tolerance"]
            fg_delta_budget = conf_cfg["functional_group_delta_budget"]

            atom_balance_ok = True
            if None not in (c_query, c_neighbor, c_hyp_product, c_hyp_reactant, c_analog_other):
                delta_analog = c_analog_other - c_neighbor if direction == "forward" else c_neighbor - c_analog_other
                expected = c_query + delta_analog if direction == "forward" else c_query - delta_analog
                actual = c_hyp_product if direction == "forward" else c_hyp_reactant
                if abs(expected - actual) > carbon_tolerance:
                    atom_balance_ok = False

            # Too many functional groups changing at once suggests several real steps squeezed into one.
            fg_delta = functional_group_delta(main_hyp_reactant.smiles, main_hyp_product.smiles)
            functional_groups_ok = fg_delta <= fg_delta_budget

            # Nitrogen appearing in the product needs a known nitrogen donor among the co-reactants.
            n_reactant = functional_group_counts(main_hyp_reactant.smiles)
            n_product = functional_group_counts(main_hyp_product.smiles)
            n_gained = any(n_product.get(k, 0) > n_reactant.get(k, 0) for k in _NITROGEN_GAIN_GROUPS)
            nitrogen_source_ok = True
            if n_gained:
                other_mols = other_reactants if direction == "forward" else other_products
                nitrogen_source_ok = any(has_nitrogen_source(m.smiles) for m in other_mols)

            # A halogen that disappears needs a known reducing agent among the co-reactants.
            halogen_lost = n_reactant.get("halide", 0) > n_product.get("halide", 0)
            dehalogenation_source_ok = True
            if halogen_lost:
                other_mols_dehal = other_reactants if direction == "forward" else other_products
                dehalogenation_source_ok = any(has_dehalogenation_source(m.smiles) for m in other_mols_dehal)

            # formula (3.3): confidence = (0.35 sim + 0.20 overlap + 0.25 mass balance) / 0.8, then penalties
            confidence = round((0.35 * similarity + 0.20 * overlap_factor + 0.25 * mbs) / 0.8, 4)
            if not atom_balance_ok:
                confidence *= conf_cfg["atom_balance_penalty"]
            if not functional_groups_ok:
                confidence *= conf_cfg["functional_group_penalty"]
            if not nitrogen_source_ok:
                confidence *= conf_cfg["nitrogen_source_penalty"]
            if not dehalogenation_source_ok:
                confidence *= conf_cfg["dehalogenation_source_penalty"]

            # Below the hard threshold: dropped. Between hard and soft: kept only with enough overlap
            # and a correct carbon balance.
            if confidence < conf_cfg["min_confidence_hard"]:
                continue
            if confidence < conf_cfg["min_confidence_soft"] and (
                overlap_factor < conf_cfg["min_overlap_for_soft_band"] or not atom_balance_ok
            ):
                continue

            direction_word = "продукт" if direction == "forward" else "реагент"
            overlap_txt = f"{structural_overlap:.2f}" if structural_overlap is not None else "н/д"
            explanation = (
                f"аналогія з реакцією №{analog.id} ({direction_word}, similarity={similarity:.2f}, "
                f"MCS={overlap_txt})"
            )

            hypotheses.append(Hypothesis(
                reaction=hyp_reaction, confidence=confidence, analog_reaction_id=analog.id,
                analog_molecule_id=neighbor_id, direction=direction, explanation=explanation,
            ))

        if len(hypotheses) >= max_hypotheses * 3:
            break

    hypotheses.sort(key=lambda h: h.confidence, reverse=True)
    return hypotheses[:max_hypotheses]


def _try_coupling_hypothesis(
    repo: ChemRepository, embedding_index: EmbeddingIndex, source_id: int, target_id: int,
    predict_cfg: dict, conf_cfg: dict, exclude_neighbor_ids: set,
) -> Optional[Hypothesis]:
    """"Doubling" hypothesis: start + start -> target. Tried only when the target has 1.6-2.4 times the
    carbon atoms of the start and shares a scaffold with it, and the database holds a real
    "two similar reactants -> one product" reaction for a neighbour of the start. Returns the most
    confident such hypothesis, or None."""
    top_k_neighbors = predict_cfg["top_k_neighbors"]
    min_similarity = predict_cfg["min_similarity"]
    min_structural_overlap = predict_cfg["min_structural_overlap"]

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

            hyp_reaction = Reaction(
                reactants=[_stored_to_molecule(source), _stored_to_molecule(source)],
                products=[_stored_to_molecule(target)],
                reaction_type=rxn.reaction_type,
            )
            mbs = mass_balance_score(hyp_reaction)
            confidence = round((0.30 * similarity + 0.25 * scaffold_overlap + 0.25 * mbs) / 0.8, 4)
            if confidence < conf_cfg["min_confidence_hard"]:
                continue

            explanation = (
                f"гомосполучення (2 екв. старту) за аналогією з перехресною "
                f"реакцією №{rxn.id} (similarity={similarity:.2f}, "
                f"MCS(старт,ціль)={scaffold_overlap:.2f}, MCS(старт,другий реагент)={other_overlap:.2f})"
            )
            candidate = Hypothesis(
                reaction=hyp_reaction, confidence=confidence, analog_reaction_id=rxn.id,
                analog_molecule_id=neighbor_id, direction="forward", explanation=explanation,
            )
            if best is None or candidate.confidence > best.confidence:
                best = candidate
    return best


def path_is_reliable(path) -> bool:
    """A route is reliable if it exists and contains no hypothesis step."""
    if path is None or not path.steps:
        return False
    return not path.has_hypothesis_steps


@dataclass
class ReconstructionResult:
    """Outcome of reconstruct_graph_gap: accepted hypotheses, whether the two sides now meet, hops spent."""

    used_hypotheses: List[Hypothesis] = field(default_factory=list)
    reachable: bool = False
    hops_used: int = 0


def reconstruct_graph_gap(
    repo: ChemRepository, graph: nx.MultiDiGraph, embedding_index: EmbeddingIndex,
    source_id: int, target_id: int, predict_cfg: dict, conf_cfg: dict, max_depth: int,
    hub_nodes: set, hard_block_nodes: set, target_analog_nodes: set,
    reach_seconds: float, max_search_seconds: float,
) -> ReconstructionResult:
    """Adds temporary hypothesis edges to the graph, up to max_hypothesis_hops hops.
    Always generates hypotheses, also when a real route already exists (ranking keeps real routes first).

    hub_nodes, hard_block_nodes: never used as analogues. target_analog_nodes: not used as an
    analogue of the target itself, and treated as blocked in the reachability checks.
    reach_seconds: limit of one reachability search; max_search_seconds: limit of the whole stage."""
    result = ReconstructionResult()
    t0 = time.time()

    exclude_ids_base = (hub_nodes | hard_block_nodes) - {source_id, target_id}
    target_analog_only = target_analog_nodes - {source_id, target_id}
    exclude_ids_at_target = exclude_ids_base | target_analog_only
    block_for_reachability = (hard_block_nodes | target_analog_nodes) - {source_id, target_id}

    # Explore how far the REAL edges reach from each side; hypotheses are seeded where real data ends.
    reachable0, _, fwd_visited, bwd_visited = bidirectional_explore(
        graph, source_id, target_id, max_depth=max_depth, hard_block_nodes=block_for_reachability,
        max_search_seconds=reach_seconds,
    )
    if reachable0:
        result.reachable = True

    coupling_hyp = _try_coupling_hypothesis(
        repo, embedding_index, source_id, target_id, predict_cfg, conf_cfg, exclude_neighbor_ids=exclude_ids_base,
    )
    if coupling_hyp is not None:
        _add_transient_hypothesis_edge(graph, coupling_hyp)
        result.used_hypotheses.append(coupling_hyp)
        result.reachable = True

    max_fwd_depth = max(fwd_visited.values()) if fwd_visited else 0
    max_bwd_depth = max(bwd_visited.values()) if bwd_visited else 0
    frontier_forward = {n for n, d in fwd_visited.items() if d == max_fwd_depth} or {source_id}
    frontier_backward = {n for n, d in bwd_visited.items() if d == max_bwd_depth} or {target_id}
    if len(frontier_forward) > _MAX_SEED_NODES:
        frontier_forward = set(list(frontier_forward)[:_MAX_SEED_NODES])
    if len(frontier_backward) > _MAX_SEED_NODES:
        frontier_backward = set(list(frontier_backward)[:_MAX_SEED_NODES])

    for hop in range(1, predict_cfg["max_hypothesis_hops"] + 1):
        if (time.time() - t0) > max_search_seconds:
            break
        new_hypotheses: List[Hypothesis] = []

        for mid in list(frontier_forward):
            new_hypotheses += _generate_side_hypotheses(
                repo, embedding_index, mid, "forward", predict_cfg, conf_cfg, exclude_neighbor_ids=exclude_ids_base,
            )
        for mid in list(frontier_backward):
            # near-copies of the target are excluded as analogues only for the target itself
            mid_exclude = exclude_ids_at_target if mid == target_id else exclude_ids_base
            new_hypotheses += _generate_side_hypotheses(
                repo, embedding_index, mid, "backward", predict_cfg, conf_cfg, exclude_neighbor_ids=mid_exclude,
            )

        if not new_hypotheses:
            break

        next_forward = set()
        next_backward = set()
        for hyp in new_hypotheses:
            _add_transient_hypothesis_edge(graph, hyp)
            result.used_hypotheses.append(hyp)

            if hyp.direction == "forward":
                for m in hyp.reaction.products:
                    node_id = get_inchikey_index(graph).get(m.inchikey)
                    if node_id is not None:
                        next_forward.add(node_id)
            else:
                for m in hyp.reaction.reactants:
                    node_id = get_inchikey_index(graph).get(m.inchikey)
                    if node_id is not None:
                        next_backward.add(node_id)

        reachable, _ = bidirectional_reachable(
            graph, source_id, target_id, max_depth=max_depth, hard_block_nodes=block_for_reachability,
            max_search_seconds=reach_seconds,
        )
        result.hops_used = hop
        if reachable:
            result.reachable = True
            break

        frontier_forward |= next_forward
        frontier_backward |= next_backward

    return result


# --- temporary edges --------------------------------------------------------------------
def _transient_registry(graph: nx.MultiDiGraph) -> dict:
    """Lists of the temporary edges and nodes added to the graph during the current search."""
    return graph.graph.setdefault("_transient_added", {"edges": [], "nodes": []})


def clear_transient_hypotheses(graph: nx.MultiDiGraph) -> int:
    """Removes every temporary edge and node added by ChemPredict; returns the number of edges removed."""
    registry = graph.graph.get("_transient_added")
    if not registry:
        return 0
    removed = 0
    for u, v, key in registry["edges"]:
        if graph.has_edge(u, v, key=key):
            graph.remove_edge(u, v, key=key)
            removed += 1
    if registry["nodes"]:
        index = get_inchikey_index(graph)
        for node in registry["nodes"]:
            if node in graph:
                inchikey = graph.nodes[node].get("inchikey")
                graph.remove_node(node)
                if inchikey is not None and index.get(inchikey) == node:
                    index.pop(inchikey, None)
    graph.graph["_transient_added"] = {"edges": [], "nodes": []}
    return removed


def _add_transient_hypothesis_edge(graph: nx.MultiDiGraph, hyp: Hypothesis) -> None:
    """Adds a hypothesis to the graph as a temporary edge from every reactant to every product."""
    reactant_nodes = [_ensure_transient_node(graph, m) for m in hyp.reaction.reactants]
    product_nodes = [_ensure_transient_node(graph, m) for m in hyp.reaction.products]
    edge_key = f"hyp_{hyp.analog_reaction_id}_{hyp.direction}_{id(hyp)}"
    registry = _transient_registry(graph)
    for r in reactant_nodes:
        for p in product_nodes:
            if r == p:
                continue
            registry["edges"].append((r, p, edge_key))
            graph.add_edge(
                r, p, key=edge_key,
                reaction_id=-1, reaction_type=hyp.reaction.reaction_type,
                frequency=1, is_hypothesis=True,
                hypothesis_confidence=hyp.confidence,
                mass_balance_score=mass_balance_score(hyp.reaction),
                pair_mass_ratio=pair_mass_ratio(graph, r, p),
                n_coreactants=len(reactant_nodes) - 1, n_coproducts=len(product_nodes) - 1,
                explanation=hyp.explanation,
            )


def _ensure_transient_node(graph: nx.MultiDiGraph, mol: Molecule) -> int:
    """The graph node of a molecule (found by InChIKey), or a new temporary node with a negative id."""
    index = get_inchikey_index(graph)
    existing = index.get(mol.inchikey)
    if existing is not None:
        return existing
    tracked = _transient_registry(graph)["nodes"]
    new_id = min(tracked) - 1 if tracked else -1
    while new_id in graph:
        new_id -= 1
    graph.add_node(new_id, smiles=mol.smiles, inchikey=mol.inchikey, formula=mol.formula,
                   mol_weight=mol.mol_weight, name=mol.name, is_transient=True)
    register_node_in_index(graph, new_id, mol.inchikey)
    _transient_registry(graph)["nodes"].append(new_id)
    return new_id
