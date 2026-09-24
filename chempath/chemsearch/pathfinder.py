"""
chemsearch.pathfinder
------------------------
Двосторонній пошук шляхів у графі реакцій.

Складається з двох частин:

1. bidirectional_reachable() -- класичний двосторонній BFS (одночасно від
   стартової та від кінцевої речовини), який швидко відповідає на питання
   "чи існує взагалі шлях у межах max_depth кроків" і де саме графи
   "зустрічаються". Це основний засіб виявлення розриву графа --
   якщо BFS з обох боків не зустрілися, викликається ChemPredict.

2. find_k_best_paths() -- перелічує кілька (до k) найкращих простих шляхів
   між двома речовинами, які потім оцінює ChemRank.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx


@dataclass
class ReactionStep:
    """Один крок ланцюга: реагент -> продукт через конкретну реакцію."""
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
    # FACT/TEMPLATE/HYPOTHESIS, read from the graph edge's "layer"
    # attribute (chemgraph.graph_builder._add_reaction_edges /
    # chempredict.hypothesis._add_transient_hypothesis_edge). None means
    # the graph was cached before this attribute existed (an old pickle)
    # -- chemdata.layers.worst_layer treats None as FACT.
    layer: Optional[str] = None


@dataclass
class ReactionPath:
    molecule_ids: List[int]
    steps: List[ReactionStep]

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def has_hypothesis_steps(self) -> bool:
        return any(s.is_hypothesis for s in self.steps)


def bidirectional_reachable(
    graph: nx.MultiDiGraph, source: int, target: int, max_depth: int = 8,
    hard_block_nodes: Optional[set] = None,
    max_search_seconds: Optional[float] = 180.0,
    excluded_edges: Optional[set] = None,
) -> Tuple[bool, Optional[set]]:
    """Two-sided BFS: expand the frontier simultaneously from source
    (forward along edges) and from target (backward along edges). Stops
    when the frontiers meet, or when both are exhausted within
    max_depth/2 + max_depth/2.

    hard_block_nodes: nodes (bare ions, denylisted solvents -- see
    chemgraph.structure_constraints) that BFS must not pass through as an
    intermediate link (except when they are source/target themselves).
    Without this, bidirectional_reachable could report a path through a
    node that find_k_best_paths then rejects anyway, producing the
    contradiction "BFS says reachable, but no detailed route can be
    built".

    excluded_edges: a set of directed node pairs (u, v) to treat as if no
    edge existed between them -- all parallel reaction_id edges between u
    and v at once (the same semantics as
    chemvalidate/holdout_eval.py:_hide_all_edges_for_pair, but without
    mutating the graph: `graph` stays read-only, so multiple workers can
    safely share the same in-memory graph object instead of each
    hiding/restoring edges and racing over the same mutable state).

    Returns (is_reachable, meeting-node-set-or-None). A thin wrapper over
    bidirectional_explore -- see its docstring for the explored frontiers
    themselves, not just the reachability result."""
    reachable, meeting, _, _ = bidirectional_explore(
        graph, source, target, max_depth=max_depth, hard_block_nodes=hard_block_nodes,
        max_search_seconds=max_search_seconds, excluded_edges=excluded_edges,
    )
    return reachable, meeting


def bidirectional_explore(
    graph: nx.MultiDiGraph, source: int, target: int, max_depth: int = 8,
    hard_block_nodes: Optional[set] = None,
    max_search_seconds: Optional[float] = 180.0,
    excluded_edges: Optional[set] = None,
) -> Tuple[bool, Optional[set], Dict[int, int], Dict[int, int]]:
    """Like bidirectional_reachable, but additionally returns the
    explored frontiers themselves (forward_visited, backward_visited --
    node_id -> depth from source/target respectively). This lets a
    caller (chempredict/hypothesis.py's reconstruct_graph_gap) seed
    hypothesis generation from the deepest nodes actually reached on
    each side, rather than restarting from the raw source_id/target_id
    every time -- so a generated hypothesis attaches where the real data
    actually runs out (the real gap), not always right next to the query
    endpoints."""
    if source == target:
        return True, {source}, {source: 0}, {target: 0}
    if source not in graph or target not in graph:
        return False, None, {}, {}

    blocked = (hard_block_nodes or set()) - {source, target}
    excluded_edges = excluded_edges or set()

    forward_visited: Dict[int, int] = {source: 0}
    backward_visited: Dict[int, int] = {target: 0}
    forward_frontier = deque([source])
    backward_frontier = deque([target])

    half = max(1, max_depth // 2 + 1)

    # Expanding the "smaller frontier" on a tie always chose forward: if
    # both frontiers stayed the same (typically small) size, the backward
    # side would never get a turn, and backward_visited would stay stuck
    # at {target: 0}. toggle_forward ensures fair alternation specifically
    # on ties, without disturbing the "expand the smaller frontier"
    # heuristic otherwise.
    depth = 0
    toggle_forward = True
    t0 = time.time()
    while forward_frontier and backward_frontier and depth <= half:
        # Hang guard (the same class of problem as in find_k_best_paths):
        # if one frontier level turns out to be unusually large (e.g. due
        # to a moderately popular node that hard_block_nodes didn't
        # cover), it's better to return "not found within the time
        # budget" -- ChemPredict will still try hypotheses -- than to
        # hang indefinitely.
        if max_search_seconds is not None and (time.time() - t0) > max_search_seconds:
            break
        if len(forward_frontier) < len(backward_frontier):
            expand_forward = True
        elif len(backward_frontier) < len(forward_frontier):
            expand_forward = False
        else:
            expand_forward = toggle_forward
            toggle_forward = not toggle_forward

        if expand_forward:
            meeting = _expand_frontier(
                graph, forward_frontier, forward_visited, backward_visited, forward=True,
                blocked=blocked, excluded_edges=excluded_edges,
            )
        else:
            meeting = _expand_frontier(
                graph, backward_frontier, backward_visited, forward_visited, forward=False,
                blocked=blocked, excluded_edges=excluded_edges,
            )
        if meeting:
            return True, meeting, forward_visited, backward_visited
        depth += 1

    common = set(forward_visited) & set(backward_visited)
    if common:
        return True, common, forward_visited, backward_visited
    return False, None, forward_visited, backward_visited


def _expand_frontier(graph, frontier: deque, own_visited: Dict[int, int],
                      other_visited: Dict[int, int], forward: bool,
                      blocked: Optional[set] = None,
                      excluded_edges: Optional[set] = None) -> Optional[set]:
    blocked = blocked or set()
    excluded_edges = excluded_edges or set()
    next_level = deque()
    current_depth = own_visited[frontier[0]] if frontier else 0
    meeting_nodes = set()

    while frontier:
        node = frontier.popleft()
        neighbors = graph.successors(node) if forward else graph.predecessors(node)
        for nbr in neighbors:
            if nbr in blocked:
                continue
            # (node, nbr) is the edge's actual direction when expanding
            # forward (node -> nbr); when expanding backward the edge runs
            # nbr -> node (nbr is a predecessor of node), so the pair
            # checked against excluded_edges is flipped accordingly.
            edge_pair = (node, nbr) if forward else (nbr, node)
            if edge_pair in excluded_edges:
                continue
            if nbr not in own_visited:
                own_visited[nbr] = current_depth + 1
                next_level.append(nbr)
                if nbr in other_visited:
                    meeting_nodes.add(nbr)

    frontier.extend(next_level)
    return meeting_nodes if meeting_nodes else None


def find_k_best_paths(
    graph: nx.MultiDiGraph, source: int, target: int,
    k: int = 10, max_length: int = 8,
    hub_nodes: Optional[set] = None, hub_penalty: float = 5.0,
    hub_scores: Optional[Dict[int, float]] = None,
    hard_block_nodes: Optional[set] = None,
    element_loss_nodes: Optional[set] = None, element_loss_penalty: float = 8.0,
    target_analog_nodes: Optional[set] = None,
    max_search_seconds: Optional[float] = 180.0,
    max_yen_iterations: int = 15000,
    excluded_edges: Optional[set] = None,
) -> List[ReactionPath]:
    """Returns up to k shortest simple paths (by number of steps) between
    source and target, no longer than max_length edges.
    Uses nx.shortest_simple_paths (Yen's algorithm) on a graph weighted
    so that frequent, confirmed (non-hypothetical) reactions are
    prioritized -- this is a cheap, preliminary ranking; ChemRank does
    the final scoring.

    hub_nodes: a set of "hub molecules" (water, O2, HCl, etc. -- see
    chemgraph.hub_detection). Passing through them is penalized
    (hub_penalty is added to the edge cost), except when the hub is
    itself the source or target (then no penalty applies -- the user may
    be explicitly searching for a path from/to water). Without this, the
    search keeps "cutting through" water/O2/HCl as a false shortcut
    simply because they appear in a huge fraction of all reactions.

    hub_scores: a graduated alternative/complement to hub_nodes (see
    chemgraph.hub_detection.compute_hub_scores) -- instead of a sharp
    hub/non-hub switch at a fixed percentile, each node gets a smooth
    penalty proportional to its hub_score in [0, 1]. This catches
    "hidden mid-tier hubs" (typical solvents/reagents around the
    85th-98th percentile) that a hard threshold would otherwise either
    not penalize at all or penalize at full strength. If both hub_nodes
    and hub_scores are passed, both apply (not mutually exclusive).

    hard_block_nodes: (chemgraph.structure_constraints) bare ions/atoms
    and denylisted solvents. Unlike hub_nodes/hub_scores (a penalty),
    these nodes are fully excluded from the graph used for the search --
    no edge into or out of them is added to the weighted graph (except
    for source/target themselves). A bare ion or similar node should
    never be usable as an intermediate step, regardless of how favorable
    its other scores look.

    element_loss_nodes / element_loss_penalty: nodes that completely
    lose a rare heteroatom (N/S/P) shared between the query's source and
    target (chemgraph.structure_constraints.conserved_elements_for_query)
    -- e.g. hydrazine (N-N) -> chloride as an intermediate step toward
    synthesizing a pyrazole (which also contains N-N) is chemically
    nonsensical. A soft penalty rather than a hard block, since
    legitimate multi-step routes sometimes temporarily lose and later
    regain a heteroatom via a longer detour.

    target_analog_nodes: nodes structurally almost identical to the
    query's target (the same scaffold plus or minus a small difference,
    see chemgraph.structure_constraints.target_analog_nodes_for_query).
    Such a node is forbidden as a reactant (the "from" side) specifically
    for an edge leading into the target-analog "cloud" -- into the
    target itself or into another target-analog node -- since "a target
    analog gets cut down to the target as a supposed final step" is
    usually an artifact of a bad edge, not a real one-step reaction. As
    a reactant for an edge leading to any other node (not into the
    target/target-analog cloud), the node remains fully usable.

    This scope is intentionally narrower than blocking the reactant role
    globally, wherever a target-analog node appears anywhere in the
    graph: an earlier, broader version of this filter (blocking the
    reactant role unconditionally) was found to significantly hurt
    recall, since it also removed edges in parts of the graph entirely
    unrelated to the target -- many legitimate steps that simply
    happened to start from a target-analog node. The current, narrower
    scope blocks only the specific pattern described above.

    max_search_seconds / max_yen_iterations: a hang guard. Root cause:
    nx.shortest_simple_paths (Yen's algorithm) yields candidates in
    order of increasing cost, and the max_length (hop-count) filter is
    applied after generation -- if the graph has many cheap but overly
    long candidates before k suitable ones appear, the generator can end
    up examining a very large number of simple paths on a graph with
    millions of edges (Yen's algorithm is O(k*V*(E+V*log V)) per new
    path in the worst case). Both limits are independent guards
    (whichever triggers first): max_search_seconds by wall-clock time
    (reliable regardless of hardware speed), max_yen_iterations by
    candidate count (a backstop, in case even a time.time() check is
    reached too rarely because a single Yen step takes a long time
    internally). When triggered, returns whatever suitable paths were
    found so far (possibly none) instead of hanging indefinitely.

    excluded_edges: a set of directed node pairs (u, v) to skip entirely
    when building the weighted graph for Yen's algorithm -- equivalent
    to the old _hide_all_edges_for_pair(graph, reaction_ids)/
    _restore_reaction approach, but without mutating graph. This lets
    multiple worker processes share one in-memory graph (read-only),
    each with its own excluded_edges for the pair it is holding out,
    without racing to mutate millions of shared edges. This is
    semantically equivalent to hiding all parallel reaction_id edges
    between (u, v), since sample_hypothesis_candidates already groups
    all reaction_ids for one sample by their shared (u, v) pair."""
    if source not in graph or target not in graph:
        return []

    blocked = (hard_block_nodes or set()) - {source, target}

    if not nx.has_path(graph, source, target):
        return []

    exempt = {source, target}
    weighted = _weight_view(
        graph, hub_nodes=hub_nodes, hub_penalty=hub_penalty, exempt=exempt, hub_scores=hub_scores,
        hard_block_nodes=blocked, element_loss_nodes=element_loss_nodes,
        element_loss_penalty=element_loss_penalty,
        target_analog_nodes=(target_analog_nodes or set()) - {source, target},
        target=target,
        excluded_edges=excluded_edges,
    )

    t0 = time.time()
    paths: List[ReactionPath] = []
    try:
        generator = nx.shortest_simple_paths(weighted, source, target, weight="cost")
        for iteration, node_path in enumerate(generator, start=1):
            if max_search_seconds is not None and (time.time() - t0) > max_search_seconds:
                break
            if iteration > max_yen_iterations:
                break
            if len(node_path) - 1 > max_length:
                # subsequent paths in Yen's algorithm are only longer/equal in cost,
                # but not guaranteed monotonic in hop-count, so we skip, not break
                continue
            steps = _path_to_steps(graph, node_path)
            if steps is None:
                continue
            paths.append(ReactionPath(molecule_ids=node_path, steps=steps))
            if len(paths) >= k:
                break
    except nx.NetworkXNoPath:
        return []

    return paths


def _weight_view(graph: nx.MultiDiGraph, hub_nodes: Optional[set] = None,
                  hub_penalty: float = 5.0, exempt: Optional[set] = None,
                  hub_scores: Optional[Dict[int, float]] = None,
                  hard_block_nodes: Optional[set] = None,
                  element_loss_nodes: Optional[set] = None,
                  element_loss_penalty: float = 8.0,
                  target_analog_nodes: Optional[set] = None,
                  target: Optional[int] = None,
                  excluded_edges: Optional[set] = None) -> nx.DiGraph:
    """Yen's shortest_simple_paths needs a simple (not multi-) graph with
    a single weight per edge. Builds a DiGraph where, for each pair of
    nodes, the cheapest of the possible parallel edges (the most
    frequent/reliable reaction) is kept, and edge cost is set so that
    hypothetical and rare reactions cost more, and passing through a hub
    molecule (other than source/target itself) costs significantly more.
    Nodes in hard_block_nodes are excluded entirely (no edge into or out
    of them enters the weighted graph).

    target_analog_nodes / target: see the find_k_best_paths docstring
    for the full rationale. A node from target_analog_nodes is forbidden
    as a reactant (side u) only for an edge leading into the "target
    cloud" -- the target itself or another target_analog node. As a
    reactant for an edge to any other node, it remains allowed. If
    target is None (a call without it -- doesn't happen from
    find_k_best_paths, which always passes its own required target),
    target_analog_block narrows to target_analog_nodes alone, so an
    analog->target edge isn't blocked (nothing to compare against), but
    analog->analog edges within target_analog_nodes itself are still
    blocked -- a conservative choice, not a silent no-op.

    excluded_edges: no edge graph[u][v][*] is added to the weighted
    graph for a pair in this set, regardless of how many parallel
    reaction_id edges exist between u and v in the source MultiDiGraph.
    graph itself is not mutated -- this is purely a filter applied while
    building the simple representation for Yen's algorithm."""
    hub_nodes = hub_nodes or set()
    exempt = exempt or set()
    hub_scores = hub_scores or {}
    hard_block_nodes = hard_block_nodes or set()
    element_loss_nodes = element_loss_nodes or set()
    target_analog_nodes = target_analog_nodes or set()
    target_analog_block = target_analog_nodes | ({target} if target is not None else set())
    excluded_edges = excluded_edges or set()

    simple = nx.DiGraph()
    simple.add_nodes_from(n for n in graph.nodes() if n not in hard_block_nodes)
    for u, v, data in graph.edges(data=True):
        if u in hard_block_nodes or v in hard_block_nodes:
            continue
        if (u, v) in excluded_edges:
            continue
        if u in target_analog_nodes and v in target_analog_block:
            continue
        cost = _edge_cost(data)
        if u in hub_nodes and u not in exempt:
            cost += hub_penalty
        if v in hub_nodes and v not in exempt:
            cost += hub_penalty
        if u not in exempt:
            cost += hub_penalty * hub_scores.get(u, 0.0)
        if v not in exempt:
            cost += hub_penalty * hub_scores.get(v, 0.0)
        if u in element_loss_nodes and u not in exempt:
            cost += element_loss_penalty
        if v in element_loss_nodes and v not in exempt:
            cost += element_loss_penalty
        if simple.has_edge(u, v):
            if cost < simple[u][v]["cost"]:
                simple[u][v]["cost"] = cost
        else:
            simple.add_edge(u, v, cost=cost)
    return simple


def _edge_cost(data: dict) -> float:
    base = 1.0
    if data.get("is_hypothesis"):
        conf = data.get("hypothesis_confidence") or 0.3
        base += (1.0 - conf) * 2.0  # less confident hypotheses cost more
    freq = data.get("frequency", 1)
    base -= min(0.3, 0.05 * (freq - 1))  # frequent reactions are slightly cheaper
    mbs = data.get("mass_balance_score")
    if mbs is not None:
        base += (1.0 - mbs) * 0.5
    # pair_mass_ratio penalizes a "jump" between a reactant and product of
    # very different size on this specific edge (as opposed to
    # mass_balance_score above, which looks at the whole multi-component
    # reaction). Edges with a poor pair_mass_ratio (~0.1, e.g. "acetic
    # acid -> water") get a substantial additional penalty, growing
    # quadratically as the ratio approaches 0, while ordinary co-reactants
    # (e.g. the alcohol in an esterification, ratio ~0.5) are barely
    # penalized.
    pmr = data.get("pair_mass_ratio")
    if pmr is not None:
        base += (1.0 - pmr) ** 2 * 3.0
    # pair_carbon_ratio is a separate, specifically "organic" signal (see
    # graph_builder.pair_carbon_ratio): it catches a catastrophic jump in
    # carbon-skeleton length (C2 -> C6 in one step) that pair_mass_ratio
    # can miss when the total mass happens to be comparable despite a
    # very different skeleton.
    pcr = data.get("pair_carbon_ratio")
    if pcr is not None:
        base += (1.0 - pcr) ** 2 * 2.5
    # is_peripheral marks a reactant/product that is not the heaviest
    # molecule on its side of a multi-component reaction (typically a
    # solvent/catalyst/byproduct role). pair_mass_ratio doesn't catch
    # this when the peripheral molecule happens to have a mass comparable
    # to the real product (e.g. ethanol-as-solvent and
    # acetone-as-byproduct in the same reaction), so a substantial
    # separate penalty is applied for it.
    if data.get("is_peripheral"):
        base += 4.0
    return max(0.05, base)


def _path_to_steps(graph: nx.MultiDiGraph, node_path: List[int]) -> Optional[List[ReactionStep]]:
    steps = []
    for u, v in zip(node_path[:-1], node_path[1:]):
        edge_dict = graph.get_edge_data(u, v)
        if not edge_dict:
            return None
        # серед паралельних ребер (кілька реакцій дають той самий перехід)
        # беремо найкращу: не-гіпотезу і з найвищою частотою
        best_key, best_data = min(
            edge_dict.items(),
            key=lambda kv: _edge_cost(kv[1]),
        )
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
            layer=best_data.get("layer"),
        ))
    return steps
