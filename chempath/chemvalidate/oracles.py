"""
chemvalidate.oracles
------------------------
Independent "oracles": each checks ONE specific chemical pathology of a
route (rather than folding everything into a single numeric score, like
the ChemRank Score in chemrank/scoring.py) and returns True/False.
triage_route() aggregates them into one of two verdicts:

    "reliable" -- no oracle fired -- the route can be shown as an answer.
    "rejected" -- the route is chemically UNSOUND, not merely uncertain:
                  a blocked intermediate (a bare ion, a trap solvent,
                  CO2/CO/O2/NMP/DIC/... as an internal node), a "dead
                  cycle" (the same substance appears twice in the route),
                  or the query's target substance appears as a reactant
                  before the final step (a graph artifact).

This used to also flag routes as "dubious" for softer signals (a carbon-
skeleton jump, a lone hypothesis step bridging an otherwise factual
chain, an oversized multi-component reaction, any hypothesis step at
all) -- that tier was removed: every one of those signals already lowers
the numeric ChemRank Score directly (chemical_constraints_score,
severity_score, hypothesis_layer_cap in scoring.py), and a hypothesis
step is already visible per-step in the printed route ("ГІПОТЕЗА" in the
source column). Slapping a second, separate "dubious" label on top of a
route that already scored lower and already shows which step is a
hypothesis added noise without adding information -- in practice it
could flag every returned route as "dubious" at once, which is not a
useful signal.

triage_route() is not a replacement for the ChemRank Score (that numeric
score is still computed as before, in scoring.py) -- it's a separate,
easily explained hard filter for "can this route be shown as an answer
at all", which chempath/cli.py (cmd_search) and chempath/api.py use to
drop "rejected" routes before the user ever sees them -- a second,
independent line of defense on top of hard_block_nodes at the search
level itself (chemgraph.structure_constraints/chemsearch.pathfinder),
not a replacement for it."""
from __future__ import annotations

from typing import Optional

from chempath.chemgraph.structure_constraints import is_blocked_intermediate
from chempath.chemsearch.pathfinder import ReactionPath

# Verdict literals (to avoid magic strings throughout the codebase).
RELIABLE = "reliable"
REJECTED = "rejected"


def blacklisted_intermediate(
    path: ReactionPath, repo,
    source_smiles: Optional[str] = None, target_smiles: Optional[str] = None,
) -> bool:
    """True if any of the route's INTERMEDIATE (not start/end) nodes is a
    blacklisted substance (structural checks: is_blocked_intermediate --
    chemgraph.structure_constraints). This is a second check, independent
    of find_k_best_paths(hard_block_nodes=...) -- useful in particular
    for routes assembled before a graph rebuild picked up new blocking
    rules (a stale on-disk hard_block_nodes cache)."""
    for mid in path.molecule_ids[1:-1]:
        mol = repo.get_molecule_by_id(mid)
        if mol is None:
            continue
        if is_blocked_intermediate(mol.smiles, source_smiles, target_smiles):
            return True
    return False


def dead_cycle(path: ReactionPath) -> bool:
    """True if the route visits the same substance (molecule_id) twice.
    find_k_best_paths builds SIMPLE paths (nx.shortest_simple_paths), so
    this shouldn't normally happen -- but ChemPredict adds hypothetical
    edges to the graph DURING the search (add_hypothesis_edge), so this
    is a safety check in case a "there and back" step slips through via
    a combination of real and hypothetical edges."""
    return len(set(path.molecule_ids)) != len(path.molecule_ids)


def target_on_left(path: ReactionPath, target_id: int) -> bool:
    """True if the query's target substance appears as a REACTANT (the
    left/from_molecule_id side) of any step except the very last one
    (where it is legitimately the product/"to" side) -- a direct sign of
    a broken/cyclic graph artifact (the target already appeared partway
    through its own route, before itself)."""
    for step in path.steps[:-1]:
        if step.from_molecule_id == target_id:
            return True
    return False


def triage_route(
    path: ReactionPath, repo, source_id: int, target_id: int,
    source_smiles: Optional[str] = None, target_smiles: Optional[str] = None,
) -> str:
    """Aggregates the oracles above into REJECTED (a hard filter -- the
    route is chemically broken, not just uncertain) or RELIABLE (no
    oracle fired)."""
    if (
        blacklisted_intermediate(path, repo, source_smiles, target_smiles)
        or dead_cycle(path)
        or target_on_left(path, target_id)
    ):
        return REJECTED
    return RELIABLE
