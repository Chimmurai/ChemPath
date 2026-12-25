"""chemgraph.graph: loading the prebuilt reaction graph and the helpers around it.

Graph: a NetworkX MultiDiGraph. Node = molecule (id from the database). Edge =
one reaction between one reactant and one product, with the attributes
reaction_id, reaction_type, frequency, is_hypothesis, hypothesis_confidence,
mass_balance_score, pair_mass_ratio, pair_carbon_ratio, is_peripheral, ...

graph.gpickle also carries four precomputed sets (hub molecules, hub scores,
stop nodes, element counts). They are built once by the database-building
pipeline, which is not part of this version; here they are only read.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set

import networkx as nx

from chempath.chemgraph.structure_constraints import blacklist_signature


class GraphFileError(RuntimeError):
    """graph.gpickle does not contain what the program needs."""


@dataclass
class GraphBundle:
    """The reaction graph together with the precomputed sets that were stored inside it."""

    graph: nx.MultiDiGraph
    hub_nodes: Set[int]
    hub_scores: Dict[int, float]
    hard_block_nodes: Set[int]
    element_counts: Dict[int, Dict[str, int]]
    hard_block_info: dict      # signature and build date of the stop-node cache (shown by "stats")


def load_graph(path: str | Path) -> GraphBundle:
    """Unpickles the graph and takes the four precomputed sets out of it.
    Raises GraphFileError if any of them is missing or does not match the graph."""
    with open(path, "rb") as f:
        graph = pickle.load(f)
    if not isinstance(graph, nx.MultiDiGraph):
        raise GraphFileError("graph.gpickle не містить графа реакцій (nx.MultiDiGraph).")

    n_nodes = graph.number_of_nodes()

    def cached(key: str, field: str):
        """One precomputed set; valid only if it was built for a graph with the same number of nodes."""
        entry = graph.graph.get(key)
        if entry is None or entry.get("n_nodes") != n_nodes or field not in entry:
            raise GraphFileError(
                f"У graph.gpickle немає актуального кешу {key}: файл збудовано іншою версією ChemPath "
                f"або пошкоджено. Завантажте граф із набору даних заново."
            )
        return entry[field]

    hub_nodes = cached("_hub_nodes", "nodes")
    hub_scores = cached("_hub_scores", "scores")
    element_counts = cached("_element_counts", "counts")

    hard_block = graph.graph.get("_hard_block_nodes")
    if hard_block is None or hard_block.get("sig") != (n_nodes, 2, blacklist_signature()):
        raise GraphFileError(
            "Кеш стоп-вузлів у graph.gpickle не відповідає списку заборонених речовин цієї версії коду "
            "(кількість вузлів або довжина чорного списку інші). Завантажте граф із набору даних заново."
        )
    return GraphBundle(
        graph=graph, hub_nodes=hub_nodes, hub_scores=hub_scores,
        hard_block_nodes=hard_block["nodes"], element_counts=element_counts,
        hard_block_info={"sig": hard_block["sig"], "built_at": hard_block.get("built_at", "?")},
    )


def pair_mass_ratio(graph: nx.MultiDiGraph, u: int, v: int) -> Optional[float]:
    """min(M_u, M_v) / max(M_u, M_v): near 0 means the reactant and the product differ hugely in size."""
    if u not in graph.nodes or v not in graph.nodes:
        return None
    mw_u = graph.nodes[u].get("mol_weight")
    mw_v = graph.nodes[v].get("mol_weight")
    if not mw_u or not mw_v or mw_u <= 0 or mw_v <= 0:
        return None
    return min(mw_u, mw_v) / max(mw_u, mw_v)


def get_inchikey_index(graph: nx.MultiDiGraph) -> dict:
    """InChIKey -> node id for every node; built on first use and kept on the graph object."""
    cache = graph.graph.get("_inchikey_index")
    if cache is not None and cache.get("n_nodes") == graph.number_of_nodes():
        return cache["index"]
    index = {data.get("inchikey"): node_id for node_id, data in graph.nodes(data=True)}
    graph.graph["_inchikey_index"] = {"n_nodes": graph.number_of_nodes(), "index": index}
    return index


def register_node_in_index(graph: nx.MultiDiGraph, node_id: int, inchikey: str) -> None:
    """Adds a node that was just added to the graph to the index (get_inchikey_index must have been called before)."""
    cache = graph.graph["_inchikey_index"]
    cache["index"][inchikey] = node_id
    cache["n_nodes"] = graph.number_of_nodes()
