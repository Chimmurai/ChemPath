"""chempath.session: the one search scenario "substance A -> substance B", without any printing.

Order of one search (thesis, section 3.1):
  1. both substances are found in the database (by SMILES);
  2. rules for this query: stop nodes, A9 (inorganic ends), carbon-free intermediates;
  3. bidirectional reachability check, then up to 10 best routes (Yen);
  4. ChemPredict adds temporary hypothesis edges (always); if there was no real route, search again;
  5. ChemRank scores the routes; routes without hypotheses always come first;
  6. the temporary edges are removed from the graph.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from chempath.config import load_config
from chempath.chemstorage.files import require_data_files
from chempath.chemstorage.repository import (
    ChemRepository, StoredMolecule, open_database, schema_problems,
)
from chempath.chemgraph.graph import GraphBundle, load_graph
from chempath.chemgraph.structure_constraints import (
    carbonless_intermediate_block_nodes_for_query, compute_element_loss_nodes, conserved_elements_for_query,
    inorganic_intermediate_block_nodes_for_query, target_analog_nodes_for_query,
)
from chempath.chemembedding.embedding_store import EmbeddingIndex, load_index
from chempath.chemsearch.pathfinder import ReactionPath, bidirectional_reachable, find_k_best_paths
from chempath.chempredict.hypothesis import clear_transient_hypotheses, path_is_reliable, reconstruct_graph_gap
from chempath.chemrank.scoring import ScoreBreakdown, rank_paths
from chempath.chemvalidate.no_path_reason import format_no_path_reason

Progress = Optional[Callable[[str], None]]


class StartupError(RuntimeError):
    """The data files do not fit each other or the database has the wrong structure."""


@dataclass
class RankedRoute:
    """A route together with its ChemRank score."""

    path: ReactionPath
    score: ScoreBreakdown

    @property
    def is_hypothesis(self) -> bool:
        """True if the route contains at least one hypothesis step."""
        return self.path.has_hypothesis_steps


@dataclass
class ResolveResult:
    """The molecule found for a SMILES string, or an error message (exactly one of them is set)."""

    molecule: Optional[StoredMolecule] = None
    error: Optional[str] = None


@dataclass
class SearchResult:
    """Everything one search produced: ranked routes, counters, notes, or the reason why there is no route."""

    start: Optional[StoredMolecule] = None
    end: Optional[StoredMolecule] = None
    same_molecule: bool = False
    reachable: bool = False
    n_hypotheses: int = 0
    had_real_path: bool = False                  # a route without hypotheses was found before ChemPredict
    no_path_reason: Optional[str] = None         # set only when no route was found
    routes: List[RankedRoute] = field(default_factory=list)      # ranked: real routes first
    notes: List[str] = field(default_factory=list)
    error: Optional[str] = None
    elapsed_seconds: float = 0.0
    molecules: Dict[int, StoredMolecule] = field(default_factory=dict)


class ChemPathSession:
    """Opens the database and loads the graph and the vectors once; then answers any number of queries."""

    def __init__(self, cfg: Optional[dict] = None):
        """Checks the data files and the database structure and opens the database (read-only).
        Raises DataFilesError or StartupError with an explanation instead of starting on missing or wrong data.
        The graph and the vectors are not loaded yet: call load()."""
        self.cfg = cfg if cfg is not None else load_config()
        require_data_files(self.cfg)
        self.conn = open_database(self.cfg["paths"]["db_file"])
        problems = schema_problems(self.conn)
        if problems:
            raise StartupError("Структура бази даних не та, що очікується: " + "; ".join(problems))
        self.repo = ChemRepository(self.conn)
        self.bundle: Optional[GraphBundle] = None
        self.embedding_index: Optional[EmbeddingIndex] = None

    @property
    def graph(self):
        """The reaction graph (available after load())."""
        return self.bundle.graph

    def load(self, progress: Progress = None) -> None:
        """Loads the embedding files and graph.gpickle (about 20 seconds, ~11 GB of memory; see README)."""
        say = progress or (lambda message: None)
        # the vectors go first: unpacking their large arrays needs several GB for a moment, and this is
        # cheaper while the graph is not in memory yet
        say("Завантажую вектори молекул (fingerprints.npz, neural_embeddings.npz)...")
        self.embedding_index = load_index(
            self.cfg["paths"]["fingerprint_cache"], self.cfg["paths"]["neural_embedding_cache"],
            blend_weight=self.cfg["embedding"]["blend_weight"],
        )
        say("Завантажую граф реакцій (graph.gpickle)...")
        self.bundle = load_graph(self.cfg["paths"]["graph_cache"])
        n_db = self.repo.count_molecules()
        n_graph = self.bundle.graph.number_of_nodes()
        if n_db != n_graph:
            raise StartupError(f"У базі {n_db} речовин, а в графі {n_graph}: файли даних від різних версій.")
        if len(self.embedding_index.ids) != n_graph:
            raise StartupError(
                f"У графі {n_graph} речовин, а векторів {len(self.embedding_index.ids)}: файли даних від різних версій."
            )

    # --- finding molecules ---------------------------------------------------------------
    def resolve_molecule(self, smiles: str) -> ResolveResult:
        """Finds a molecule of the database by its SMILES (any valid SMILES of the same molecule works).
        The database has no substance names, so names are not searched."""
        smiles = smiles.strip()
        mol = self.repo.get_molecule_by_smiles(smiles)
        if mol is not None:
            return ResolveResult(molecule=mol)
        if "." in smiles:
            parts = [p for p in smiles.split(".") if p.strip()]
            return ResolveResult(error=(
                f"'{smiles}' виглядає як {len(parts)} окремі речовини (розділені крапкою), "
                f"а не одна, і як єдина сполука в базі не знайдена."
            ))
        return ResolveResult(error=f"'{smiles}': не вдалося розпізнати SMILES або такої речовини немає в базі.")

    # --- the search ----------------------------------------------------------------------
    def search(self, start: StoredMolecule, end: StoredMolecule, progress: Progress = None) -> SearchResult:
        """Routes from start to end. The temporary hypothesis edges are always removed from the graph afterwards,
        so consecutive searches do not influence each other."""
        try:
            return self._search(start, end, progress or (lambda message: None))
        finally:
            clear_transient_hypotheses(self.graph)

    def _search(self, start_mol: StoredMolecule, end_mol: StoredMolecule, say) -> SearchResult:
        """The steps listed in the module docstring; `say` receives progress messages."""
        t0 = time.time()
        result = SearchResult(start=start_mol, end=end_mol)
        if start_mol.id == end_mol.id:
            result.same_molecule = True
            result.reachable = True
            return result

        cfg = self.cfg
        search_cfg = cfg["search"]
        predict_cfg = cfg["predict"]
        graph = self.graph

        # 2. stop nodes of this query
        query_hard_block = self.bundle.hard_block_nodes
        inorganic_block = inorganic_intermediate_block_nodes_for_query(graph, start_mol.id, end_mol.id)
        if inorganic_block:
            query_hard_block = query_hard_block | inorganic_block
            result.notes.append(
                f"Обидві речовини неорганічні -- {len(inorganic_block)} органічних вузлів "
                f"виключено з проміжних ланок цього запиту (A9)."
            )
        carbon_block = carbonless_intermediate_block_nodes_for_query(graph, start_mol.id, end_mol.id)
        if carbon_block:
            query_hard_block = query_hard_block | carbon_block

        # 3. reachability and the first search
        say("Перевіряю досяжність (двосторонній BFS)...")
        reachable, _ = bidirectional_reachable(
            graph, start_mol.id, end_mol.id, max_depth=search_cfg["max_path_length"],
            hard_block_nodes=query_hard_block, max_search_seconds=search_cfg["max_search_seconds"],
        )

        conserved_elements = conserved_elements_for_query(
            graph, start_mol.id, end_mol.id, element_counts_all=self.bundle.element_counts,
        )
        element_loss_nodes = (
            compute_element_loss_nodes(self.bundle.element_counts, conserved_elements)
            if conserved_elements else set()
        )
        if conserved_elements:
            result.notes.append(
                f"Запит зберігає рідкісні гетероатоми {sorted(conserved_elements)} -- "
                f"проміжні речовини без них отримають штраф."
            )
        target_analogs = target_analog_nodes_for_query(self.embedding_index, end_mol.id)

        def find_paths(k: int) -> List[ReactionPath]:
            """The k best routes of this query with all its penalties and stop nodes."""
            return find_k_best_paths(
                graph, start_mol.id, end_mol.id, k=k, max_length=search_cfg["max_path_length"],
                hub_nodes=self.bundle.hub_nodes, hub_penalty=search_cfg["hub_penalty"],
                hub_scores=self.bundle.hub_scores, hard_block_nodes=query_hard_block,
                element_loss_nodes=element_loss_nodes, element_loss_penalty=search_cfg["element_loss_penalty"],
                target_analog_nodes=target_analogs,
                max_search_seconds=search_cfg["max_search_seconds"],
                max_yen_iterations=search_cfg["max_yen_iterations"],
            )

        say("Шукаю k найкращих маршрутів...")
        paths: List[ReactionPath] = find_paths(search_cfg["max_paths_returned"]) if reachable else []
        has_real_path = bool(paths) and path_is_reliable(paths[0])
        result.had_real_path = has_real_path

        # 4. ChemPredict (always); a second search only if there was no real route before
        say("ChemPredict: добудовую граф гіпотезами...")
        hyp_result = reconstruct_graph_gap(
            self.repo, graph, self.embedding_index, start_mol.id, end_mol.id,
            predict_cfg=predict_cfg, conf_cfg=cfg["predict_confidence"], max_depth=search_cfg["max_path_length"],
            hub_nodes=self.bundle.hub_nodes, hard_block_nodes=query_hard_block, target_analog_nodes=target_analogs,
            reach_seconds=search_cfg["max_search_seconds"],
            max_search_seconds=search_cfg["max_hypothesis_search_seconds"],
        )
        result.n_hypotheses = len(hyp_result.used_hypotheses)
        reachable = reachable or hyp_result.reachable
        if reachable and not has_real_path:
            say("Шукаю k найкращих маршрутів (з гіпотезами)...")
            paths = find_paths(search_cfg["max_paths_returned"])
        result.reachable = reachable

        if not reachable or not paths:
            reachable_without_blacklist = None
            if not reachable:
                reachable_without_blacklist, _ = bidirectional_reachable(
                    graph, start_mol.id, end_mol.id, max_depth=search_cfg["max_path_length"],
                    hard_block_nodes=set(), max_search_seconds=search_cfg["max_search_seconds"],
                )
            result.no_path_reason = format_no_path_reason(
                graph_has_start=start_mol.id in graph, graph_has_end=end_mol.id in graph,
                reachable_without_blacklist=reachable_without_blacklist, inorganic_block=inorganic_block,
                n_hypotheses=result.n_hypotheses, start_smiles=start_mol.smiles, end_smiles=end_mol.smiles,
            )
            result.elapsed_seconds = time.time() - t0
            return result

        # 5. ChemRank
        say("Ранжую маршрути (ChemRank)...")
        for path, score in rank_paths(paths, self.embedding_index, cfg, query_hard_block, self.repo):
            result.routes.append(RankedRoute(path=path, score=score))
        wanted = {start_mol.id, end_mol.id}
        for route in result.routes:
            wanted.update(route.path.molecule_ids)
        for mid in wanted:
            stored = self.repo.get_molecule_by_id(mid) if mid >= 0 else None
            if stored is not None:
                result.molecules[mid] = stored
        result.elapsed_seconds = time.time() - t0
        return result

    # --- statistics ----------------------------------------------------------------------
    def stats(self) -> Dict[str, object]:
        """Counts of the database and the graph, as label -> value (labels are shown in the console as they are)."""
        info = self.bundle.hard_block_info
        return {
            "Речовин у базі": self.repo.count_molecules(),
            "Реакцій у базі": self.repo.count_reactions(),
            "Вузлів у графі": self.graph.number_of_nodes(),
            "Ребер у графі": self.graph.number_of_edges(),
            "Хаб-молекул": len(self.bundle.hub_nodes),
            "Стоп-вузлів": len(self.bundle.hard_block_nodes),
            "Стоп-вузли збудовано": info["built_at"],
        }


def routes_to_show(result: SearchResult, search_cfg: dict) -> Tuple[List[RankedRoute], List[RankedRoute], int]:
    """What the console shows: (routes from the database, routes with hypotheses, how many were left out).
    Routes with severity < 0.5 are dropped if sound routes exist; of the rest at least min_paths_shown are
    shown, and further ones while score / best score >= route_score_ratio_threshold."""
    def sound_first(routes: List[RankedRoute]) -> List[RankedRoute]:
        """Routes with severity >= 0.5; if there are none, all of them."""
        sound = [r for r in routes if r.score.severity_score >= 0.5]
        return sound or routes

    def select(routes: List[RankedRoute]) -> List[RankedRoute]:
        """The first min_paths_shown routes plus the following ones that are close enough to the best score."""
        min_shown = search_cfg["min_paths_shown"]
        if len(routes) <= min_shown:
            return routes
        top_score = routes[0].score.total
        if not top_score:
            return routes
        selected = list(routes[:min_shown])
        for route in routes[min_shown:]:
            if route.score.total / top_score < search_cfg["route_score_ratio_threshold"]:
                break
            selected.append(route)
        return selected

    base = sound_first([r for r in result.routes if not r.is_hypothesis])
    hypothesis = sound_first([r for r in result.routes if r.is_hypothesis])
    shown_base, shown_hypothesis = select(base), select(hypothesis)
    n_hidden = (len(base) - len(shown_base)) + (len(hypothesis) - len(shown_hypothesis))
    return shown_base, shown_hypothesis, n_hidden
