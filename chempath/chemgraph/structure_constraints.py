"""chemgraph.structure_constraints: which molecules may not be intermediates, and per-query rules.

* SOLVENT_BLACKLIST_SMILES - bare ions, common solvents and reagents. They are never
  allowed as an intermediate step of a route (the "stop nodes"; the set of node ids is
  precomputed in graph.gpickle).
* Per-query rules: both ends inorganic (A9), organic ends (no carbon-free intermediates),
  loss of N/S/P shared by start and target, near-copies of the target.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, Optional, Set

import networkx as nx
from rdkit import Chem

from chempath.chemdata.molecule import inchikey_from_smiles

SOLVENT_BLACKLIST_SMILES = [
    "C1CCOC1", "CS(C)=O", "ClCCl", "CCOCC", "CO", "CC(=O)O", "CC#N", "CC(C)=O", "c1ccccc1",
    "ClC(Cl)Cl", "O=S(=O)(O)O", "O=C(O)C(F)(F)F", "CN(C)C=O", "CCN(CC)CC",
    "CC(C)N(C(C)C)C(C)C", "c1ccncc1", "C1COCCO1", "Cc1ccccc1", "CCCCCC", "CCOC(C)=O",
    "[O-][Cl+3]([O-])([O-])[O-]", "O=C(O)C(=O)O", "OS(=O)(=O)c1ccc(C)cc1",
    "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C", "c1ccc(P(c2ccccc2)c2ccccc2)cc1", "O=C([O-])[O-]", "[OH-]",
    "O=S(=O)(Cl)Cl", "CCOC(=O)Cl", "CCN=C=NCCCN(C)C", "C1CCC(CC1)N=C=NC1CCCCC1", "On1nnc2ccccc21",
    "O=C1CCC(=O)N1O", "CCCCN(CCCC)CCCC", "O=[N+]([O-])O", "O=C=O", "[C-]#[O+]", "C#[O+]", "O=O", "O",
    "CN1CCCC1=O", "O=C1CCCN1C", "On1nnc2cccnc21", "CC(C)N=C=NC(C)C", "CN1CCOCC1",
]

MIN_HEAVY_ATOMS = 2          # a molecule with fewer heavy atoms (a bare ion or atom) is a stop node
CONSERVABLE_ELEMENTS = ("N", "S", "P")


def blacklist_signature() -> int:
    """Length of the blacklist; graph.gpickle records it to show which list its stop nodes were built from."""
    return len(SOLVENT_BLACKLIST_SMILES)


def carbon_count_from_formula(formula: Optional[str]) -> Optional[int]:
    """Number of carbon atoms in a formula string such as 'C4H7NO4'; None if there is no formula."""
    if not formula:
        return None
    m = re.search(r"C(?![a-z])(\d*)", formula)
    if not m:
        return 0
    return int(m.group(1)) if m.group(1) else 1


def conserved_elements_for_query(
    graph: nx.MultiDiGraph, source: int, target: int, element_counts_all: Dict[int, Dict[str, int]],
) -> Set[str]:
    """Elements of N/S/P present in both the start and the target."""
    if source not in graph.nodes or target not in graph.nodes:
        return set()
    src_counts = element_counts_all.get(source, {})
    tgt_counts = element_counts_all.get(target, {})
    return {e for e in CONSERVABLE_ELEMENTS if src_counts.get(e, 0) > 0 and tgt_counts.get(e, 0) > 0}


def compute_element_loss_nodes(
    element_counts_all: Dict[int, Dict[str, int]], conserved_elements: Set[str],
) -> Set[int]:
    """Nodes that contain none of at least one conserved element (passing through them loses it)."""
    if not conserved_elements:
        return set()
    return {
        node_id for node_id, counts in element_counts_all.items()
        if any(counts.get(e, 0) == 0 for e in conserved_elements)
    }


def inorganic_intermediate_block_nodes_for_query(
    graph: nx.MultiDiGraph, source: int, target: int, max_intermediate_carbons: int = 2,
) -> Set[int]:
    """Rule A9. If both ends have no carbon, intermediates with more than two carbons are forbidden."""
    if source not in graph.nodes or target not in graph.nodes:
        return set()
    c_source = carbon_count_from_formula(graph.nodes[source].get("formula"))
    c_target = carbon_count_from_formula(graph.nodes[target].get("formula"))
    if c_source != 0 or c_target != 0:
        return set()
    blocked = set()
    for node_id, data in graph.nodes(data=True):
        c = carbon_count_from_formula(data.get("formula"))
        if c is not None and c > max_intermediate_carbons:
            blocked.add(node_id)
    return blocked


def carbonless_intermediate_block_nodes_for_query(
    graph: nx.MultiDiGraph, source: int, target: int,
) -> Set[int]:
    """If both ends contain carbon, carbon-free intermediates (ions, water, N2 ...) are forbidden."""
    if source not in graph.nodes or target not in graph.nodes:
        return set()
    c_source = carbon_count_from_formula(graph.nodes[source].get("formula"))
    c_target = carbon_count_from_formula(graph.nodes[target].get("formula"))
    if not c_source or not c_target:
        return set()
    cached = graph.graph.get("_carbonless_nodes")
    if cached is None:
        cached = {
            node_id for node_id, data in graph.nodes(data=True)
            if carbon_count_from_formula(data.get("formula")) == 0
        }
        graph.graph["_carbonless_nodes"] = cached
    return cached - {source, target}


def target_analog_nodes_for_query(embedding_index, target_id: int, threshold: float = 0.6) -> Set[int]:
    """Nodes whose Tanimoto similarity to the target is at least 0.6 (near-copies of the target)."""
    return embedding_index.structural_analogs(target_id, threshold=threshold)


@lru_cache(maxsize=1)
def _solvent_blacklist_inchikeys() -> frozenset:
    """InChIKeys of SOLVENT_BLACKLIST_SMILES, computed once (comparison by key ignores SMILES spelling)."""
    keys = (inchikey_from_smiles(smi) for smi in SOLVENT_BLACKLIST_SMILES)
    return frozenset(k for k in keys if k is not None)


def is_blocked_intermediate(
    smiles: Optional[str], source_smiles: Optional[str] = None, target_smiles: Optional[str] = None,
) -> bool:
    """True if a molecule is not allowed as an intermediate (blacklisted, or fewer than 2 heavy atoms).
    The start and the target of the query are never blocked."""
    if not smiles or smiles == source_smiles or smiles == target_smiles:
        return False
    key = inchikey_from_smiles(smiles)
    if key is None:
        return False
    for end_smiles in (source_smiles, target_smiles):
        if end_smiles and key == inchikey_from_smiles(end_smiles):
            return False
    if key in _solvent_blacklist_inchikeys():
        return True
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None and mol.GetNumHeavyAtoms() < MIN_HEAVY_ATOMS


# --- an oxidation artefact in the data: aldehyde + bare [O] -> ester -------------------------
_BARE_OXYGEN_AGENT_SMILES = "[O]"
_ALDEHYDE_SMARTS = "[CX3H1](=O)[#6]"
_FORMALDEHYDE_SMARTS = "[CX3H2]=O"
_ESTER_SMARTS = "[CX3](=O)[OX2H0][#6]"
_ANHYDRIDE_SMARTS = "[CX3](=O)[OX2][CX3](=O)"


def _smarts_matches_any(smiles_list, smarts: str) -> bool:
    """True if at least one of the SMILES contains the SMARTS pattern (empty or unparsable SMILES are skipped)."""
    pat = Chem.MolFromSmarts(smarts)
    if pat is None:
        return False
    for smi in smiles_list:
        if not smi:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is not None and m.HasSubstructMatch(pat):
            return True
    return False


def is_bare_oxidant_ester_from_aldehyde(reaction, repo) -> bool:
    """True for a database reaction "aldehyde + bare [O] -> ester/anhydride": a data artefact whose
    one-step route must not receive the direct-route bonus."""
    if reaction is None or reaction.is_hypothesis:
        return False

    reactant_smiles = []
    for mid in reaction.reactant_ids:
        mol = repo.get_molecule_by_id(mid)
        if mol is not None:
            reactant_smiles.append(mol.smiles)
    if _BARE_OXYGEN_AGENT_SMILES not in reactant_smiles:
        return False

    other_reactants = [s for s in reactant_smiles if s != _BARE_OXYGEN_AGENT_SMILES]
    has_aldehyde = (
        _smarts_matches_any(other_reactants, _ALDEHYDE_SMARTS)
        or _smarts_matches_any(other_reactants, _FORMALDEHYDE_SMARTS)
    )
    if not has_aldehyde:
        return False

    product_smiles = []
    for pid in reaction.product_ids:
        mol = repo.get_molecule_by_id(pid)
        if mol is not None:
            product_smiles.append(mol.smiles)
    return _smarts_matches_any(product_smiles, _ESTER_SMARTS) or _smarts_matches_any(
        product_smiles, _ANHYDRIDE_SMARTS
    )
