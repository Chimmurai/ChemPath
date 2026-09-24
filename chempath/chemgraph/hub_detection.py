"""
chemgraph.hub_detection
--------------------------
Protection against "hub molecules" -- a well-known problem in
cheminformatics: water, O2, H2, HCl, NaOH, and similar small substances
are a reactant/product in a huge fraction of all reactions at once.
Without protection, graph search starts finding "fake" short paths
through them -- almost any organic substance can be "reached" in 1-2
steps via water simply because water participates in thousands of
unrelated reactions, not because a meaningful synthetic connection
exists between the queried substances.

Two independent hub-detection mechanisms:
  1. A CURATED list -- known "cheap", ubiquitous small substances
     (water, oxygen, hydrogen, nitrogen, CO2, ammonia, common
     acids/bases). Computed via the same RDKit normalization used
     elsewhere (rather than hardcoded InChIKeys), to guarantee they
     match how the rest of the system sees them.
  2. A DYNAMIC threshold on node degree -- any substance that, in the
     CURRENT database, has an abnormally large number of neighbors
     (reactions) is also flagged as a hub, even if it's absent from the
     curated list. This adapts to the specific dataset (e.g. an
     industrial catalyst that acts as a hub in one data source but not
     in general).

Hub nodes are NOT excluded from the graph entirely (water can be a
legitimate source/target the user is searching for!) -- they only get
a penalty on edge cost during path search (ChemSearch) and are excluded
from the "structural analogs" list when generating hypotheses
(ChemPredict), EXCEPT when the hub itself is the molecule the user is
explicitly searching for.
"""
from __future__ import annotations

from typing import Iterable, Optional

import networkx as nx

from chempath.chemdata.molecule import try_normalize_smiles

# Deliberately small, easily auditable list: small inorganic substances
# and the most common acids/bases, which are almost never an
# "interesting" synthetic product by themselves, but rather a
# byproduct/reagent.
COMMON_SMALL_MOLECULE_SMILES = [
    "O",                    # вода
    "[H][H]",               # водень
    "O=O",                  # кисень
    "N#N",                  # азот
    "O=C=O",                # вуглекислий газ
    "N",                    # аміак
    "Cl",                   # хлороводень (HCl)
    "Br",                   # бромоводень
    "I",                    # йодоводень
    "OO",                   # пероксид водню
    "[Na+].[OH-]",          # гідроксид натрію
    "[K+].[OH-]",           # гідроксид калію
    "OS(=O)(=O)O",          # сірчана кислота
    "O=[N+]([O-])O",        # нітратна кислота
    "[Na+].[Cl-]",          # хлорид натрію (кухонна сіль)
    "[NH4+].[OH-]",         # гідроксид амонію (нашатирний спирт)
]


def _common_hub_inchikeys() -> set:
    keys = set()
    for smi in COMMON_SMALL_MOLECULE_SMILES:
        mol = try_normalize_smiles(smi, source="hub_detection")
        if mol is not None:
            keys.add(mol.inchikey)
    return keys


def compute_hub_nodes(
    graph: nx.MultiDiGraph,
    degree_percentile: float = 99.0,
    min_degree_threshold: int = 200,
    extra_inchikeys: Optional[Iterable[str]] = None,
    light_fragment_mw_threshold: float = 40.0,
) -> set:
    """Returns the set of node_ids that should be considered "hubs" in
    the current graph -- the union of the CURATED list, the DYNAMIC
    degree threshold, and a THIRD, independent mechanism: LIGHT
    FRAGMENTS.

    degree_percentile / min_degree_threshold: a node is considered a hub
    by degree if its degree (in + out edges) is at least
    max(min_degree_threshold, the value at the given percentile of the
    degree distribution over all graph nodes). min_degree_threshold
    guards against false positives on small graphs (where even the 99th
    percentile can be a small number like 3).

    light_fragment_mw_threshold: any node with molecular weight BELOW
    this threshold (e.g. bare ions [Na+]/[Mg+2], lone Br/I atoms,
    formaldehyde, etc.) is considered a hub regardless of degree --
    unlike the dynamic degree threshold, some of these "incorrectly
    parsed" fragments (from malformed multi-component reaction records)
    can have low degree in a particular graph and slip past the top-1%
    threshold, yet are chemically never a meaningful standalone
    "intermediate product" for larger organic molecules. Set to 0 to
    disable this mechanism."""
    if graph.number_of_nodes() == 0:
        return set()

    known_keys = _common_hub_inchikeys()
    if extra_inchikeys:
        known_keys |= set(extra_inchikeys)

    hub_nodes = {
        node_id for node_id, data in graph.nodes(data=True)
        if data.get("inchikey") in known_keys
    }

    if light_fragment_mw_threshold > 0:
        for node_id, data in graph.nodes(data=True):
            mw = data.get("mol_weight")
            if mw is not None and 0 < mw < light_fragment_mw_threshold:
                hub_nodes.add(node_id)

    degrees = [graph.in_degree(n) + graph.out_degree(n) for n in graph.nodes]
    degrees.sort()
    idx = min(len(degrees) - 1, int(len(degrees) * degree_percentile / 100))
    percentile_value = degrees[idx] if degrees else 0
    threshold = max(min_degree_threshold, percentile_value)

    for node_id in graph.nodes:
        deg = graph.in_degree(node_id) + graph.out_degree(node_id)
        if deg >= threshold:
            hub_nodes.add(node_id)

    return hub_nodes


def get_or_compute_hub_nodes(
    graph: nx.MultiDiGraph,
    degree_percentile: float = 99.0,
    min_degree_threshold: int = 200,
    light_fragment_mw_threshold: float = 40.0,
) -> set:
    """Like compute_hub_nodes, but caches the result on the graph object
    itself (similar to get_inchikey_index in graph_builder.py), so node
    degrees aren't recomputed on every search."""
    cache = graph.graph.get("_hub_nodes")
    if cache is not None and cache.get("n_nodes") == graph.number_of_nodes():
        return cache["nodes"]

    nodes = compute_hub_nodes(
        graph, degree_percentile, min_degree_threshold, light_fragment_mw_threshold=light_fragment_mw_threshold
    )
    graph.graph["_hub_nodes"] = {"n_nodes": graph.number_of_nodes(), "nodes": nodes}
    return nodes


def compute_hub_scores(
    graph: nx.MultiDiGraph,
    degree_percentile: float = 99.0,
    min_degree_threshold: int = 200,
    light_fragment_mw_threshold: float = 40.0,
) -> dict:
    """A graded (not binary hub/non-hub) version of hub detection. A
    hard 99th-percentile cutoff only catches the loudest hubs (water,
    O2), while a substance at the 90th percentile -- a common "building
    block" (e.g. acetone or methanol used as a solvent in hundreds of
    reactions: not quite a meaningless bridge, but not a neutral node
    either) still gets the FULL hub_penalty the moment it crosses the
    threshold, and ZERO penalty just below it. This sharp cutoff is a
    source of unintuitive behavior right at the threshold boundary.

    Returns a dict {node_id: hub_score}, where hub_score in [0, 1] grows
    smoothly with the node's degree rank (percentile rank) instead of
    switching abruptly. The curated list and light fragments get
    score=1.0 -- for these a binary score makes sense, since they are
    known to be uninformative "hubs" regardless of degree in any
    particular graph."""
    if graph.number_of_nodes() == 0:
        return {}

    known_keys = _common_hub_inchikeys()
    degrees = {n: graph.in_degree(n) + graph.out_degree(n) for n in graph.nodes}
    sorted_nodes = sorted(degrees, key=lambda n: degrees[n])
    n = len(sorted_nodes)
    rank_of = {node: i for i, node in enumerate(sorted_nodes)}

    scores = {}
    for node_id, data in graph.nodes(data=True):
        if data.get("inchikey") in known_keys:
            scores[node_id] = 1.0
            continue
        mw = data.get("mol_weight")
        if mw is not None and 0 < mw < light_fragment_mw_threshold:
            scores[node_id] = 1.0
            continue

        percentile_rank = rank_of[node_id] / max(1, n - 1)  # 0..1, smooth
        # Soft nonlinearity: near zero for a typical node (below the
        # ~80th percentile), smooth growth through the 80th-99th
        # percentile "gray zone" (where a binary threshold would jump
        # straight from 0 to full penalty), maxing out at the very top
        # of the degree distribution.
        if percentile_rank < 0.80:
            scores[node_id] = 0.0
        else:
            scores[node_id] = ((percentile_rank - 0.80) / 0.20) ** 2

    return scores


def get_or_compute_hub_scores(
    graph: nx.MultiDiGraph,
    degree_percentile: float = 99.0,
    min_degree_threshold: int = 200,
    light_fragment_mw_threshold: float = 40.0,
) -> dict:
    """Cached version of compute_hub_scores (analogous to get_or_compute_hub_nodes)."""
    cache = graph.graph.get("_hub_scores")
    if cache is not None and cache.get("n_nodes") == graph.number_of_nodes():
        return cache["scores"]

    scores = compute_hub_scores(
        graph, degree_percentile, min_degree_threshold, light_fragment_mw_threshold=light_fragment_mw_threshold
    )
    graph.graph["_hub_scores"] = {"n_nodes": graph.number_of_nodes(), "scores": scores}
    return scores
