"""chemsearch.pathfinder: search for routes in the reaction graph.

1. bidirectional_explore / bidirectional_reachable: breadth-first search from the
   start and from the target at the same time; if the two fronts meet, a route exists.
2. find_k_best_paths: Yen's algorithm (networkx.shortest_simple_paths) over a weighted
   simple graph in which parallel reactions are collapsed to the cheapest one. Cost of an
   edge: see _edge_cost; hubs, lost N/S/P and near-copies of the target add penalties.

The search only walks the graph; scoring is done by chemrank.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx


@dataclass
class ReactionStep:
    """One step of a route: reactant -> product through one reaction."""
    from_molecule_id: int
    to_molecule_id: int
    reaction_id: int
    reaction_type: str
    is_hypothesis: bool
    hypothesis_confidence: Optional[float]
    frequency: int
    mass_balance_score: Optional[float]
    pair_mass_ratio: Optional[float] = None
    pair_carbon_ratio: Optional[float] = None
    explanation: Optional[str] = None
    is_peripheral: Optional[bool] = None


@dataclass
class ReactionPath:
    """A route: molecule ids from start to target and the n - 1 steps between them."""

    molecule_ids: List[int]
    steps: List[ReactionStep]

    @property
    def length(self) -> int:
        """Number of steps."""
        return len(self.steps)

    @property
    def has_hypothesis_steps(self) -> bool:
        """True if at least one step is a hypothesis (not a reaction recorded in the database)."""
        return any(s.is_hypothesis for s in self.steps)


# --- reachability -----------------------------------------------------------------------
def bidirectional_reachable(
    graph: nx.MultiDiGraph, source: int, target: int, max_depth: int,
    hard_block_nodes: set, max_search_seconds: float,
) -> Tuple[bool, Optional[set]]:
    """Is the target reachable within max_depth steps? Returns (answer, nodes where the fronts met).
    Stop nodes (hard_block_nodes) cannot be passed through; the start and the target are exempt."""
    reachable, meeting, _, _ = bidirectional_explore(
        graph, source, target, max_depth=max_depth, hard_block_nodes=hard_block_nodes,
        max_search_seconds=max_search_seconds,
    )
    return reachable, meeting


def bidirectional_explore(
    graph: nx.MultiDiGraph, source: int, target: int, max_depth: int,
    hard_block_nodes: set, max_search_seconds: float,
) -> Tuple[bool, Optional[set], Dict[int, int], Dict[int, int]]:
    """Bidirectional BFS. Besides the answer returns both explored fronts (node -> depth from the
    start / from the target); ChemPredict seeds its hypotheses from the deepest nodes of each front."""
    if source == target:
        return True, {source}, {source: 0}, {target: 0}
    if source not in graph or target not in graph:
        return False, None, {}, {}

    blocked = hard_block_nodes - {source, target}

    forward_visited: Dict[int, int] = {source: 0}
    backward_visited: Dict[int, int] = {target: 0}
    forward_frontier = deque([source])
    backward_frontier = deque([target])

    half = max(1, max_depth // 2 + 1)

    depth = 0
    toggle_forward = True      # on equal front sizes the two sides take turns
    t0 = time.time()
    while forward_frontier and backward_frontier and depth <= half:
        if (time.time() - t0) > max_search_seconds:
            break
        if len(forward_frontier) < len(backward_frontier):
            expand_forward = True
        elif len(backward_frontier) < len(forward_frontier):
            expand_forward = False
        else:
            expand_forward = toggle_forward
            toggle_forward = not toggle_forward

        if expand_forward:
            meeting = _expand_frontier(graph, forward_frontier, forward_visited, backward_visited,
                                       forward=True, blocked=blocked)
        else:
            meeting = _expand_frontier(graph, backward_frontier, backward_visited, forward_visited,
                                       forward=False, blocked=blocked)
        if meeting:
            return True, meeting, forward_visited, backward_visited
        depth += 1

    common = set(forward_visited) & set(backward_visited)
    if common:
        return True, common, forward_visited, backward_visited
    return False, None, forward_visited, backward_visited


def _expand_frontier(graph, frontier: deque, own_visited: Dict[int, int], other_visited: Dict[int, int],
                     forward: bool, blocked: set) -> Optional[set]:
    """Expands one whole BFS level of a front (successors if forward, predecessors otherwise).
    Returns the new nodes that the other front has already visited, or None if the fronts did not meet."""
    next_level = deque()
    current_depth = own_visited[frontier[0]] if frontier else 0
    meeting_nodes = set()

    while frontier:
        node = frontier.popleft()
        neighbors = graph.successors(node) if forward else graph.predecessors(node)
        for nbr in neighbors:
            if nbr in blocked:
                continue
            if nbr not in own_visited:
                own_visited[nbr] = current_depth + 1
                next_level.append(nbr)
                if nbr in other_visited:
                    meeting_nodes.add(nbr)

    frontier.extend(next_level)
    return meeting_nodes if meeting_nodes else None


# --- k best routes ----------------------------------------------------------------------
def find_k_best_paths(
    graph: nx.MultiDiGraph, source: int, target: int, k: int, max_length: int,
    hub_nodes: set, hub_penalty: float, hub_scores: Dict[int, float], hard_block_nodes: set,
    element_loss_nodes: set, element_loss_penalty: float, target_analog_nodes: set,
    max_search_seconds: float, max_yen_iterations: int,
) -> List[ReactionPath]:
    """Up to k cheapest simple routes from source to target, at most max_length steps long.

    hub_nodes / hub_scores: passing through a hub (water, O2, HCl ...) costs hub_penalty extra
        (hub_scores: a graded version for "hidden hubs"); the start and the target are exempt.
    hard_block_nodes: stop nodes; edges to or from them are removed from the search graph.
    element_loss_nodes: nodes that lose an N/S/P present in both ends; they cost element_loss_penalty extra.
    target_analog_nodes: near-copies of the target; a step from such a node into the target
        (or into another near-copy) is forbidden, since it is usually a data artefact.
    max_search_seconds / max_yen_iterations: two independent limits; when either is hit the routes
        found so far are returned.
    """
    if source not in graph or target not in graph:
        return []

    weight = _query_weight(
        hub_nodes=hub_nodes, hub_penalty=hub_penalty, hub_scores=hub_scores,
        exempt={source, target}, hard_block_nodes=hard_block_nodes - {source, target},
        element_loss_nodes=element_loss_nodes, element_loss_penalty=element_loss_penalty,
        target_analog_nodes=target_analog_nodes - {source, target}, target=target,
    )

    t0 = time.time()
    paths: List[ReactionPath] = []
    base = _base_weighted_graph(graph)
    undo = _apply_transient_overlay(graph, base)
    try:
        if not nx.has_path(base, source, target):
            return []
        generator = nx.shortest_simple_paths(base, source, target, weight=weight)
        for iteration, node_path in enumerate(generator, start=1):
            if (time.time() - t0) > max_search_seconds:
                break
            if iteration > max_yen_iterations:
                break
            if len(node_path) - 1 > max_length:
                continue
            steps = _path_to_steps(graph, node_path)
            if steps is None:
                continue
            paths.append(ReactionPath(molecule_ids=node_path, steps=steps))
            if len(paths) >= k:
                break
    except nx.NetworkXNoPath:
        return []
    finally:
        _undo_transient_overlay(base, undo)
    return paths


# The weighted simple graph is built once per graph object (about a minute on the full graph) and reused.
_base_cache: dict = {"graph": None, "base": None}


def _base_weighted_graph(graph: nx.MultiDiGraph) -> nx.DiGraph:
    """Simple DiGraph: one edge per (u, v) with the cheapest cost among the parallel reactions.
    Temporary hypothesis edges (reaction_id == -1) and temporary nodes (negative ids) are left out."""
    if _base_cache["graph"] is graph:
        return _base_cache["base"]
    base = nx.DiGraph()
    base.add_nodes_from(n for n in graph.nodes() if n >= 0)
    succ = base._succ
    for u, v, data in graph.edges(data=True):
        if data.get("reaction_id") == -1:
            continue
        cost = _edge_cost(data)
        existing = succ[u].get(v)
        if existing is None:
            base.add_edge(u, v, cost=cost)
        elif cost < existing["cost"]:
            existing["cost"] = cost
    _base_cache["graph"], _base_cache["base"] = graph, base
    return base


def _apply_transient_overlay(graph: nx.MultiDiGraph, base: nx.DiGraph) -> list:
    """Adds the current temporary hypothesis edges to the cached base graph; returns what to undo."""
    registry = graph.graph.get("_transient_added")
    if not registry or not registry["edges"]:
        return []
    undo = []
    for u, v, key in registry["edges"]:
        data = graph.get_edge_data(u, v, key)
        if data is None:
            continue
        cost = _edge_cost(data)
        new_nodes = [n for n in (u, v) if n not in base]
        previous = base[u][v]["cost"] if base.has_edge(u, v) else None
        if previous is None or cost < previous:
            base.add_edge(u, v, cost=cost)
            undo.append((u, v, previous, new_nodes))
    return undo


def _undo_transient_overlay(base: nx.DiGraph, undo: list) -> None:
    """Reverts _apply_transient_overlay, so the cached base graph is the same before and after each query."""
    for u, v, previous, new_nodes in reversed(undo):
        if previous is None:
            base.remove_edge(u, v)
        else:
            base[u][v]["cost"] = previous
        for node in new_nodes:
            if node in base:
                base.remove_node(node)


def _query_weight(
    hub_nodes, hub_penalty, hub_scores, exempt, hard_block_nodes,
    element_loss_nodes, element_loss_penalty, target_analog_nodes, target,
):
    """Edge weight function of one query: base cost plus node penalties; None hides the edge."""
    analog_block = target_analog_nodes | {target}

    def node_extra(node):
        """Penalty for passing through a node: hub, graded hub score, element loss (none for start and target)."""
        if node in exempt:
            return 0.0
        extra = 0.0
        if node in hub_nodes:
            extra += hub_penalty
        extra += hub_penalty * hub_scores.get(node, 0.0)
        if node in element_loss_nodes:
            extra += element_loss_penalty
        return extra

    def weight(u, v, data):
        """Cost of the edge u -> v for networkx; returning None hides the edge from the search."""
        if u in hard_block_nodes or v in hard_block_nodes:
            return None
        if u in target_analog_nodes and v in analog_block:
            return None
        return data["cost"] + node_extra(u) + node_extra(v)

    return weight


def _edge_cost(data: dict) -> float:
    """Cost of one reaction edge (lower = better). Starts at 1 and
    - hypotheses are dearer the less confident they are;
    - frequent reactions (recorded many times) get a small discount;
    - a bad mass balance of the whole reaction adds up to 0.5;
    - a big difference in mass or carbon count between this reactant and this product adds a
      quadratic penalty (a typical sign of a wrong edge such as "acetic acid -> water");
    - a peripheral molecule (not the heaviest of its side: solvent, catalyst, by-product) adds 4."""
    base = 1.0
    if data.get("is_hypothesis"):
        conf = data.get("hypothesis_confidence") or 0.3
        base += (1.0 - conf) * 2.0
    freq = data.get("frequency", 1)
    base -= min(0.3, 0.05 * (freq - 1))
    mbs = data.get("mass_balance_score")
    if mbs is not None:
        base += (1.0 - mbs) * 0.5
    pmr = data.get("pair_mass_ratio")
    if pmr is not None:
        base += (1.0 - pmr) ** 2 * 3.0
    pcr = data.get("pair_carbon_ratio")
    if pcr is not None:
        base += (1.0 - pcr) ** 2 * 2.5
    if data.get("is_peripheral"):
        base += 4.0
    return max(0.05, base)


def _path_to_steps(graph: nx.MultiDiGraph, node_path: List[int]) -> Optional[List[ReactionStep]]:
    """Turns a node sequence into ReactionSteps, choosing the cheapest parallel reaction for every transition.
    None if a transition has no edge in the graph."""
    steps = []
    for u, v in zip(node_path[:-1], node_path[1:]):
        edge_dict = graph.get_edge_data(u, v)
        if not edge_dict:
            return None
        # among parallel edges (several reactions give the same transition) take the cheapest
        best_key, best_data = min(edge_dict.items(), key=lambda kv: _edge_cost(kv[1]))
        steps.append(ReactionStep(
            from_molecule_id=u, to_molecule_id=v,
            reaction_id=best_data["reaction_id"],
            reaction_type=best_data.get("reaction_type", "невизначений"),
            is_hypothesis=bool(best_data.get("is_hypothesis")),
            hypothesis_confidence=best_data.get("hypothesis_confidence"),
            frequency=best_data.get("frequency", 1),
            mass_balance_score=best_data.get("mass_balance_score"),
            pair_mass_ratio=best_data.get("pair_mass_ratio"),
            pair_carbon_ratio=best_data.get("pair_carbon_ratio"),
            explanation=best_data.get("explanation"),
            is_peripheral=best_data.get("is_peripheral"),
        ))
    return steps
