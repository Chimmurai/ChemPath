"""
chemgraph.graph_builder
--------------------------
Будує граф реакцій із бази ChemPath.

Вузол графа = молекула (molecule_id).
Ребро графа = реакція: реагент -> продукт, з атрибутами
    reaction_id, reaction_type, frequency, is_hypothesis, mass_balance_score

Оскільки в реакції зазвичай кілька реагентів і кілька продуктів,
ми будуємо ребро від КОЖНОГО реагента до КОЖНОГО продукту тієї самої
реакції -- це стандартний спосіб проєктувати гіперграф реакції
у звичайний орієнтований граф для пошуку шляхів.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import networkx as nx

from chempath.chemdata.layers import reaction_layer
from chempath.chemstorage.repository import ChemRepository, StoredReaction


def build_graph(repo: ChemRepository, progress_every: Optional[int] = 200_000) -> nx.MultiDiGraph:
    """progress_every: друкує проміжний прогрес кожні N вузлів/ребер (щоб
    користувач бачив, що програма щось робить, а не "зависла" -- на
    мільйонах молекул/реакцій цей крок сам по собі займає хвилини).
    None вимикає прогрес (тихий режим, напр. для тестів)."""
    graph = nx.MultiDiGraph()

    molecules = repo.all_molecules()
    if progress_every:
        print(f"    [ChemGraph] Додаю {len(molecules):,} молекул-вузлів...".replace(",", " "))
    for i, mol in enumerate(molecules, start=1):
        graph.add_node(
            mol.id,
            smiles=mol.smiles,
            inchikey=mol.inchikey,
            formula=mol.formula,
            mol_weight=mol.mol_weight,
            name=mol.name,
        )
        if progress_every and i % progress_every == 0:
            print(f"    ... вузлів додано: {i:,}".replace(",", " "))

    reactions = repo.all_reactions()
    if progress_every:
        print(f"    [ChemGraph] Додаю ребра для {len(reactions):,} реакцій...".replace(",", " "))
    for i, reaction in enumerate(reactions, start=1):
        _add_reaction_edges(graph, reaction)
        if progress_every and i % progress_every == 0:
            print(f"    ... реакцій оброблено: {i:,} ({graph.number_of_edges():,} ребер)".replace(",", " "))

    return graph


def pair_mass_ratio(graph: nx.MultiDiGraph, u: int, v: int) -> Optional[float]:
    """How plausible it is that this specific reactant (u) -> product
    (v) transition is a "meaningful" chemical transformation, rather
    than an incidental crossing in the reaction hypergraph (when a
    reaction has more than one reactant/product, graph_builder projects
    it onto every u->v pair -- see the module docstring above).

    Returns the ratio mol_weight(smaller)/mol_weight(larger) in [0, 1],
    where 1 means the masses are comparable (a typical meaningful
    transformation: a small mass change per step), and values close to
    0 mean u and v have very different "sizes" -- typical of a spurious
    edge like "acetic acid -> water": a catastrophic break in the
    carbon skeleton that the linear ChemRank formula alone
    under-penalizes.
    Returns None if either node's mol_weight is unknown/zero -- in that
    case both ChemSearch and ChemRank should treat it as "not enough
    information" (neither penalize nor reward)."""
    if u not in graph.nodes or v not in graph.nodes:
        return None
    mw_u = graph.nodes[u].get("mol_weight")
    mw_v = graph.nodes[v].get("mol_weight")
    if not mw_u or not mw_v or mw_u <= 0 or mw_v <= 0:
        return None
    return min(mw_u, mw_v) / max(mw_u, mw_v)


def pair_carbon_ratio(graph: nx.MultiDiGraph, u: int, v: int) -> Optional[float]:
    """Like pair_mass_ratio, but by CARBON ATOM COUNT rather than total
    mass. pair_mass_ratio can miss an implausible jump in carbon-skeleton
    length when the total MASS of both substances happens to be
    comparable (heavy heteroatoms or numerous substituents can offset
    the mass even with a radically different carbon-chain length) --
    counting carbon specifically catches this more reliably for organic
    chemistry.
    Computed from the node's existing "formula" attribute (a string
    like "C4H7NO4") with no extra RDKit parsing -- so it's free at the
    speed cost of pair_mass_ratio-like metrics, which would need a
    separate pass.
    Returns None if either node's formula is unknown, OR if NEITHER
    side contains any carbon at all (comparing "carbon count" is then
    meaningless -- that's the responsibility of
    pair_mass_ratio/hard_block_nodes, not this metric)."""
    from chempath.chemgraph.structure_constraints import carbon_count_from_formula

    if u not in graph.nodes or v not in graph.nodes:
        return None
    c_u = carbon_count_from_formula(graph.nodes[u].get("formula"))
    c_v = carbon_count_from_formula(graph.nodes[v].get("formula"))
    if c_u is None or c_v is None or (c_u == 0 and c_v == 0):
        return None
    if c_u == 0 or c_v == 0:
        return 0.0
    return min(c_u, c_v) / max(c_u, c_v)


def _add_reaction_edges(graph: nx.MultiDiGraph, reaction: StoredReaction) -> None:
    # Degenerate (no-op) reactions: the reactant set EQUALS the product
    # set -- a typical ORD/USPTO artifact where a solvent or catalyst is
    # recorded as both a reactant AND a product (nothing actually
    # transforms). Such "reactions" carry no synthetic information and
    # only clutter the graph with no-op edges (while artificially
    # inflating frequency). Skip them ENTIRELY -- no edges are added
    # for this reaction.
    if set(reaction.reactant_ids) == set(reaction.product_ids):
        return

    # The "main" reactant/product pair of this reaction -- the heaviest
    # (by mol_weight) reactant and the heaviest product. In a
    # multi-component reaction such as "complex molecule + ethanol + ...
    # -> ... + acetone", ethanol and acetone are merely INCIDENTAL
    # reactant/product (solvent/byproduct from the source patent), not
    # the transformation actually being studied. pair_mass_ratio alone
    # does not catch this (46 and 58 g/mol are comparable masses), since
    # it only looks at the pair (u, v), not their role WITHIN a specific
    # multi-component reaction. is_peripheral marks exactly this: whether
    # a given reactant/product is NOT the heaviest on its side of the
    # reaction (a typical sign of a "solvent"/"catalyst"/"byproduct"
    # role rather than the main substance under study).
    main_reactant_id = None
    main_product_id = None
    if len(reaction.reactant_ids) > 1:
        main_reactant_id = max(
            reaction.reactant_ids,
            key=lambda mid: graph.nodes[mid].get("mol_weight") or 0.0,
        )
    if len(reaction.product_ids) > 1:
        main_product_id = max(
            reaction.product_ids,
            key=lambda mid: graph.nodes[mid].get("mol_weight") or 0.0,
        )

    for r_id in reaction.reactant_ids:
        for p_id in reaction.product_ids:
            if r_id == p_id:
                continue
            is_peripheral = (
                (main_reactant_id is not None and r_id != main_reactant_id)
                or (main_product_id is not None and p_id != main_product_id)
            )
            graph.add_edge(
                r_id, p_id,
                key=f"rxn_{reaction.id}",
                reaction_id=reaction.id,
                reaction_type=reaction.reaction_type,
                frequency=reaction.frequency,
                is_hypothesis=reaction.is_hypothesis,
                hypothesis_confidence=reaction.hypothesis_confidence,
                # FACT/TEMPLATE/HYPOTHESIS layer is computed ONCE here
                # (at graph build time, while reaction.source is still
                # available) rather than recomputed per query --
                # chemsearch.pathfinder reads it directly from the edge
                # attribute.
                layer=reaction_layer(reaction.is_hypothesis, reaction.source),
                mass_balance_score=reaction.mass_balance_score,
                pair_mass_ratio=pair_mass_ratio(graph, r_id, p_id),
                pair_carbon_ratio=pair_carbon_ratio(graph, r_id, p_id),
                is_peripheral=is_peripheral,
                n_coreactants=len(reaction.reactant_ids) - 1,
                n_coproducts=len(reaction.product_ids) - 1,
            )


def add_hypothesis_edge(graph: nx.MultiDiGraph, reaction: StoredReaction) -> None:
    """Додає в уже побудований граф тимчасове ребро-гіпотезу (використовується
    ChemPredict, коли граф "добудовується" під час пошуку)."""
    _add_reaction_edges(graph, reaction)


def save_graph(graph: nx.MultiDiGraph, path: str | Path) -> None:
    import time
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"    [ChemGraph] Зберігаю граф на диск ({graph.number_of_nodes():,} вузлів, "
          f"{graph.number_of_edges():,} ребер)...".replace(",", " "))
    with open(path, "wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"    ... збережено за {time.time() - t0:.1f} с")


def load_graph(path: str | Path) -> Optional[nx.MultiDiGraph]:
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def get_inchikey_index(graph: nx.MultiDiGraph) -> dict:
    """Повертає (і кешує на самому графі) словник inchikey -> node_id, щоб
    ChemPredict не мусив лінійно сканувати всі вузли графа при кожній
    добудові гіпотези. Кеш інвалідовується автоматично, якщо кількість
    вузлів змінилась з моменту останньої побудови індексу."""
    cache = graph.graph.get("_inchikey_index")
    if cache is not None and cache.get("n_nodes") == graph.number_of_nodes():
        return cache["index"]

    index = {data.get("inchikey"): node_id for node_id, data in graph.nodes(data=True)}
    graph.graph["_inchikey_index"] = {"n_nodes": graph.number_of_nodes(), "index": index}
    return index


def register_node_in_index(graph: nx.MultiDiGraph, node_id: int, inchikey: str) -> None:
    """Додає новий вузол у вже існуючий кеш індексу (без повного перерахунку)."""
    cache = graph.graph.get("_inchikey_index")
    if cache is None:
        get_inchikey_index(graph)
        cache = graph.graph["_inchikey_index"]
    cache["index"][inchikey] = node_id
    cache["n_nodes"] = graph.number_of_nodes()


def graph_stats(graph: nx.MultiDiGraph) -> dict:
    n_hypothesis_edges = sum(
        1 for _, _, d in graph.edges(data=True) if d.get("is_hypothesis")
    )
    return {
        "n_molecules": graph.number_of_nodes(),
        "n_reaction_edges": graph.number_of_edges(),
        "n_hypothesis_edges": n_hypothesis_edges,
        "n_weakly_connected_components": nx.number_weakly_connected_components(graph),
    }
