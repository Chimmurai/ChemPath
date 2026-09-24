"""
chempath.api
---------------
A thin, UI-independent facade over the ChemPath core.

What this is, and what it isn't:
  - Not new search/ranking logic -- it calls the same low-level core
    functions as chempath.cli.ChemPathApp (bidirectional_reachable,
    find_k_best_paths, rank_paths, reconstruct_graph_gap, etc.). The
    core itself (chemsearch/chemrank/chemembedding/chemgraph) is
    untouched.
  - chempath.cli.py does not depend on this module -- the existing
    console interface keeps working exactly as before. This is a purely
    additive, parallel way to call the same core.
  - Unlike ChemPathApp (which prints straight to rich.Console and reads
    interactive Prompt/Confirm during execution), the functions here have
    no dependency on the console or user input -- just plain Python
    dataclasses in and out. That's what makes this ready for a future UI:
    any future layer (a web API, a GUI, a Jupyter widget) can import
    ChemPathSession and get back structured data, deciding for itself how
    to present it, without parsing console text.

Example usage from a future UI (or just a script):

    from chempath.api import ChemPathSession

    session = ChemPathSession()
    session.ensure_graph()
    session.ensure_embeddings()

    result = session.search("CCO", "CC(=O)O")
    if result.error:
        print(result.error)
    else:
        for route in result.routes:
            print(route.score.total, [s.reaction_type for s in route.path.steps])
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from chempath.config import get_config, ensure_dirs
from chempath.chemstorage.db import init_db
from chempath.chemstorage.repository import ChemRepository, StoredMolecule
from chempath.chemgraph.graph_builder import build_graph, load_graph, save_graph
from chempath.chemgraph.hub_detection import get_or_compute_hub_nodes, get_or_compute_hub_scores
from chempath.chemgraph.structure_constraints import (
    get_or_compute_hard_block_nodes, load_hard_block_nodes_cached, get_or_compute_element_counts,
    conserved_elements_for_query, compute_element_loss_nodes,
    target_analog_nodes_for_query, inorganic_intermediate_block_nodes_for_query,
)
from chempath.chemembedding.embedding_store import build_embedding_index, save_index, load_index, EmbeddingIndex
from chempath.chemsearch.pathfinder import bidirectional_reachable, find_k_best_paths, ReactionPath
from chempath.chempredict.hypothesis import reconstruct_graph_gap, should_run_predict, path_is_reliable
from chempath.chemvalidate.oracles import triage_route, REJECTED
from chempath.chemvalidate.no_path_reason import format_no_path_reason
from chempath.chemrank.scoring import rank_paths, ScoreBreakdown


# ---------------------------------------------------------------------------
# Прості, UI-незалежні результати -- жодних об'єктів rich/консолі всередині.
# ---------------------------------------------------------------------------
@dataclass
class GraphStatus:
    n_molecules: int
    n_reactions: int
    loaded_from_cache: bool
    # "fresh" (the hard-block cache was computed during this build call, or
    # its signature already matched), "stale" (a cache exists, but
    # SOLVENT_BLACKLIST_SMILES/the graph changed since the last build -- the
    # old set was returned rather than rescanned), or "missing" (no cache
    # yet, hard-block set is empty). The default "fresh" is only for
    # backward compatibility with old positional GraphStatus(...) calls that
    # omit this field -- ensure_graph below always sets the real status.
    hard_block_status: str = "fresh"


@dataclass
class EmbeddingStatus:
    n_molecules: int
    loaded_from_cache: bool


@dataclass
class ResolveResult:
    """Результат пошуку речовини за запитом (SMILES або назва) --
    навмисно не інтерактивний: на відміну від ChemPathApp.resolve_molecule
    (яка сама питає IntPrompt при кількох збігах), тут викликач сам
    вирішує, що робити зі списком candidates (напр. показати випадаючий
    список у UI)."""
    molecule: Optional[StoredMolecule] = None
    candidates: List[StoredMolecule] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class RankedRoute:
    path: ReactionPath
    score: ScoreBreakdown
    # chemvalidate.oracles.triage_route verdict: "reliable" or "rejected"
    # (a "rejected" route never reaches this list -- search() below drops
    # it before appending). The default "reliable" is only for backward
    # compatibility with old positional RankedRoute(p, s) calls that omit
    # this field.
    triage: str = "reliable"


@dataclass
class SearchResult:
    start: Optional[StoredMolecule] = None
    end: Optional[StoredMolecule] = None
    same_molecule: bool = False
    reachable: bool = False
    n_hypotheses_used: int = 0
    # Whether ChemPredict actually ran (should_run_predict returned True).
    # False means a reliable FACT/TEMPLATE path already existed before
    # ChemPredict and no hypothesis was added (mirrors cli.py's cmd_search /
    # view.print_hypotheses_summary(ran=...)).
    predict_ran: bool = False
    # Set only when no route was found -- one of the reasons produced by
    # chemvalidate.no_path_reason.format_no_path_reason(). None means a
    # route was found.
    no_path_reason: Optional[str] = None
    routes: List[RankedRoute] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    elapsed_seconds: float = 0.0


@dataclass
class DatasetStats:
    n_molecules: int
    n_reactions: int
    source_breakdown: list
    type_breakdown: list


class ChemPathSession:
    """UI-незалежний еквівалент chempath.cli.ChemPathApp -- той самий
    життєвий цикл (config -> db -> repo -> граф -> ембединги -> пошук),
    але кожен метод ПОВЕРТАЄ дані замість того, щоб друкувати їх."""

    def __init__(self):
        ensure_dirs()
        self.cfg = get_config()
        self.conn = init_db(self.cfg["paths"]["db_file"])
        self.repo = ChemRepository(self.conn)
        self.graph = None
        self.embedding_index: Optional[EmbeddingIndex] = None
        self.hub_nodes: set = set()
        self.hub_scores: dict = {}
        self.hard_block_nodes: set = set()
        self.element_counts: dict = {}

    # ------------------------------------------------------------------
    def ensure_graph(self, force_rebuild: bool = False) -> GraphStatus:
        graph_cache = self.cfg["paths"]["graph_cache"]
        loaded_from_disk = False
        if not force_rebuild:
            self.graph = load_graph(graph_cache)
            loaded_from_disk = self.graph is not None
        if self.graph is None or force_rebuild:
            self.graph = build_graph(self.repo)

        n_nodes = self.graph.number_of_nodes()

        def _cached(key):
            c = self.graph.graph.get(key)
            return c is not None and c.get("n_nodes") == n_nodes

        cache_was_complete = loaded_from_disk and all(
            _cached(k) for k in ("_hub_nodes", "_hub_scores", "_hard_block_nodes", "_element_counts")
        )

        hub_cfg = self.cfg.get("hub_detection", {})
        self.hub_nodes = get_or_compute_hub_nodes(
            self.graph, degree_percentile=hub_cfg.get("degree_percentile", 99.0),
            min_degree_threshold=hub_cfg.get("min_degree_threshold", 200),
        )
        self.hub_scores = get_or_compute_hub_scores(
            self.graph, degree_percentile=hub_cfg.get("degree_percentile", 99.0),
            min_degree_threshold=hub_cfg.get("min_degree_threshold", 200),
        )
        # Mirrors cli.py's ensure_graph (same principle): a full RDKit pass
        # of compute_hard_block_nodes over every graph node is only allowed
        # in a build context (an explicit force_rebuild, or the graph was
        # just built from scratch). A regular headless call
        # (force_rebuild=False, graph loaded from disk) only reads the
        # existing cache -- it never silently scans 1.58M nodes.
        is_build_context = force_rebuild or not loaded_from_disk
        if is_build_context:
            self.hard_block_nodes = get_or_compute_hard_block_nodes(self.graph)
            hard_block_status = "fresh"
        else:
            self.hard_block_nodes, hard_block_status = load_hard_block_nodes_cached(self.graph)
        self.element_counts = get_or_compute_element_counts(self.graph)

        if force_rebuild or not cache_was_complete:
            save_graph(self.graph, graph_cache)

        return GraphStatus(
            n_molecules=self.graph.number_of_nodes(),
            n_reactions=self.graph.number_of_edges(),
            loaded_from_cache=loaded_from_disk and cache_was_complete,
            hard_block_status=hard_block_status,
        )

    def ensure_embeddings(self, force_rebuild: bool = False) -> EmbeddingStatus:
        emb_cfg = self.cfg["embedding"]
        fp_path = self.cfg["paths"]["fingerprint_cache"]
        neural_path = self.cfg["paths"]["neural_embedding_cache"]
        checkpoint_path = Path(self.cfg["paths"]["processed_dir"]) / "autoencoder_checkpoint.pt"

        loaded_from_cache = False
        if not force_rebuild:
            self.embedding_index = load_index(
                fp_path, neural_path, blend_weight=emb_cfg["neural"]["blend_weight"]
            )
            loaded_from_cache = self.embedding_index is not None
        if self.embedding_index is None or force_rebuild:
            self.embedding_index = build_embedding_index(
                self.repo,
                radius=emb_cfg["fingerprint"]["radius"], n_bits=emb_cfg["fingerprint"]["n_bits"],
                train_neural=True, hidden_dim=emb_cfg["neural"]["hidden_dim"],
                latent_dim=emb_cfg["neural"]["latent_dim"], epochs=emb_cfg["neural"]["epochs"],
                batch_size=emb_cfg["neural"]["batch_size"], learning_rate=emb_cfg["neural"]["learning_rate"],
                blend_weight=emb_cfg["neural"]["blend_weight"],
                use_physchem_descriptors=emb_cfg["neural"].get("use_physchem_descriptors", True),
                reaction_aware=emb_cfg["neural"].get("reaction_aware", True),
                contrastive_weight=emb_cfg["neural"].get("contrastive_weight", 0.5),
                contrastive_margin=emb_cfg["neural"].get("contrastive_margin", 0.3),
                verbose=False, checkpoint_path=checkpoint_path,
                checkpoint_every=emb_cfg["neural"].get("checkpoint_every", 5),
                max_reaction_pairs_per_epoch=emb_cfg["neural"].get("max_reaction_pairs_per_epoch", 200_000),
            )
            save_index(self.embedding_index, fp_path, neural_path)

        return EmbeddingStatus(
            n_molecules=len(self.embedding_index.ids) if self.embedding_index else 0,
            loaded_from_cache=loaded_from_cache,
        )

    # ------------------------------------------------------------------
    def resolve_molecule(self, query: str) -> ResolveResult:
        query = query.strip()
        mol = self.repo.get_molecule_by_smiles(query)
        if mol is not None:
            return ResolveResult(molecule=mol)

        if "." in query:
            parts = [p for p in query.split(".") if p.strip()]
            return ResolveResult(error=(
                f"'{query}' виглядає як {len(parts)} окремі речовини (розділені крапкою), "
                f"а не одна, і як єдина сполука в базі не знайдена."
            ))

        candidates = self.repo.search_molecules_by_name(query, limit=5)
        if len(candidates) == 1:
            return ResolveResult(molecule=candidates[0])
        if len(candidates) > 1:
            return ResolveResult(candidates=candidates)
        return ResolveResult(error=f"Речовину '{query}' не знайдено в базі.")

    def dataset_stats(self) -> DatasetStats:
        return DatasetStats(
            n_molecules=self.repo.count_molecules(),
            n_reactions=self.repo.count_reactions(),
            source_breakdown=self.repo.reaction_source_breakdown(),
            type_breakdown=self.repo.reaction_type_breakdown(),
        )

    # ------------------------------------------------------------------
    def search(self, start_query: str, end_query: str, force_generate: Optional[bool] = None) -> SearchResult:
        """UI-незалежний еквівалент chempath.cli.ChemPathApp.cmd_search --
        та сама послідовність кроків (неорганічний режим, перевірка на
        однакову речовину, ChemPredict-добудова, find_k_best_paths,
        ChemRank), лише без console.print/console.status: попередження
        збираються в result.warnings, а не друкуються одразу. Ліниво
        довантажує граф/ембединги, якщо ще не готові (ensure_graph/
        ensure_embeddings з force_rebuild=False -- підхоплює кеш з диска,
        нічого не будує заново без потреби).

        force_generate: None (за замовчуванням) означає "автоматично" --
        should_run_predict() вирішує на основі реальної досяжності
        (config.yaml: predict.force_always_generate керує дефолтом).
        Явний True/False примусово перекриває автоматичне рішення."""
        result = SearchResult()
        t0 = time.time()

        if self.graph is None:
            self.ensure_graph(force_rebuild=False)
        if self.embedding_index is None:
            self.ensure_embeddings(force_rebuild=False)

        start_resolved = self.resolve_molecule(start_query)
        end_resolved = self.resolve_molecule(end_query)

        if start_resolved.molecule is None:
            result.error = start_resolved.error or f"Речовину '{start_query}' не знайдено."
            return result
        if end_resolved.molecule is None:
            result.error = end_resolved.error or f"Речовину '{end_query}' не знайдено."
            return result

        start_mol, end_mol = start_resolved.molecule, end_resolved.molecule
        result.start, result.end = start_mol, end_mol

        if start_mol.id == end_mol.id:
            result.same_molecule = True
            result.reachable = True
            result.elapsed_seconds = time.time() - t0
            return result

        search_cfg = self.cfg["search"]
        query_hard_block = self.hard_block_nodes
        inorganic_block = inorganic_intermediate_block_nodes_for_query(
            self.graph, start_mol.id, end_mol.id,
        )
        if inorganic_block:
            query_hard_block = self.hard_block_nodes | inorganic_block
            result.warnings.append(
                f"Обидві речовини неорганічні -- {len(inorganic_block)} органічних вузлів "
                f"виключено з проміжних ланок цього запиту (A9)."
            )

        reachable, _ = bidirectional_reachable(
            self.graph, start_mol.id, end_mol.id, max_depth=search_cfg["max_path_length"],
            hard_block_nodes=query_hard_block,
            max_search_seconds=search_cfg.get("max_search_seconds", 180.0),
        )

        conserved_elements = conserved_elements_for_query(
            self.graph, start_mol.id, end_mol.id, element_counts_all=self.element_counts,
        )
        element_loss_nodes = (
            compute_element_loss_nodes(self.element_counts, conserved_elements)
            if conserved_elements else set()
        )
        target_analogs = target_analog_nodes_for_query(self.embedding_index, end_mol.id)

        predict_cfg = self.cfg["predict"]
        hub_cfg = self.cfg.get("hub_detection", {})

        def _find_paths(k):
            return find_k_best_paths(
                self.graph, start_mol.id, end_mol.id,
                k=k, max_length=search_cfg["max_path_length"],
                hub_nodes=self.hub_nodes, hub_penalty=hub_cfg.get("hub_penalty", 5.0),
                hub_scores=self.hub_scores, hard_block_nodes=query_hard_block,
                element_loss_nodes=element_loss_nodes, target_analog_nodes=target_analogs,
                max_search_seconds=search_cfg.get("max_search_seconds", 180.0),
                max_yen_iterations=search_cfg.get("max_yen_iterations", 15000),
            )

        # Mirrors the same restructuring in cli.py's cmd_search:
        # find_k_best_paths is called once, before ChemPredict, so
        # should_run_predict() can judge "is there a reliable
        # (non-HYPOTHESIS) path" rather than the raw reachable bool from
        # bidirectional_reachable -- and so the same result can be reused as
        # final when ChemPredict isn't needed (no repeated O(E) pass over
        # the graph).
        paths: List[ReactionPath] = []
        if reachable:
            paths = _find_paths(search_cfg["max_paths_returned"])

        has_reliable_path = bool(paths) and path_is_reliable(paths[0])

        force_always = (
            predict_cfg.get("force_always_generate", False) if force_generate is None else force_generate
        )
        run_predict = should_run_predict(has_reliable_path, force_always=force_always)
        result.predict_ran = run_predict

        n_hypotheses = 0
        predict_reachable = False
        if run_predict:
            hyp_result = reconstruct_graph_gap(
                self.repo, self.graph, self.embedding_index, start_mol.id, end_mol.id,
                top_k_neighbors=predict_cfg["top_k_neighbors"], min_similarity=predict_cfg["min_similarity"],
                max_hypotheses_per_gap=predict_cfg["max_hypotheses_per_gap"],
                max_hypothesis_hops=predict_cfg["max_hypothesis_hops"], max_depth=search_cfg["max_path_length"],
                persist_to_db=False, hub_nodes=self.hub_nodes,
                min_structural_overlap=predict_cfg.get("min_structural_overlap", 0.25),
                hard_block_nodes=query_hard_block, target_analog_nodes=target_analogs,
                force_generate=True,  # сюди дійшли лише тому, що run_predict вже True
                max_search_seconds=search_cfg.get("max_hypothesis_search_seconds", 120.0),
            )
            n_hypotheses = len(hyp_result.used_hypotheses)
            predict_reachable = hyp_result.reachable
            result.n_hypotheses_used = n_hypotheses
            reachable = reachable or predict_reachable
            # Mirrors cli.py's cmd_search: a second full _find_paths pass
            # (O(E) _weight_view) only runs if there was no reliable
            # (FACT/TEMPLATE) path before ChemPredict. When one already
            # existed, the invariant in chemrank/scoring.py::rank_paths
            # guarantees no new HYPOTHESIS branch can outrank it in the top
            # spot, so recomputing the weighted graph a second time isn't
            # needed.
            if reachable and not has_reliable_path:
                paths = _find_paths(search_cfg["max_paths_returned"])

        result.reachable = reachable

        if not reachable or not paths:
            # Mirrors cli.py's cmd_search: the same format_no_path_reason
            # function, with the result stored in result.no_path_reason (not
            # printed -- api.py is UI-independent; printing is the
            # caller's/cli.py's responsibility).
            reachable_without_blacklist = None
            if not reachable and start_mol.id in self.graph and end_mol.id in self.graph:
                reachable_without_blacklist, _ = bidirectional_reachable(
                    self.graph, start_mol.id, end_mol.id, max_depth=search_cfg["max_path_length"],
                    hard_block_nodes=set(),
                    max_search_seconds=search_cfg.get("max_search_seconds", 180.0),
                )
            result.no_path_reason = format_no_path_reason(
                start_id=start_mol.id, end_id=end_mol.id,
                graph_has_start=start_mol.id in self.graph, graph_has_end=end_mol.id in self.graph,
                reachable_with_blacklist=reachable,
                reachable_without_blacklist=reachable_without_blacklist,
                inorganic_block=inorganic_block,
                run_predict=run_predict, n_hypotheses=n_hypotheses, predict_reachable=predict_reachable,
                start_smiles=start_mol.smiles, end_smiles=end_mol.smiles,
            )
            result.warnings.append(result.no_path_reason)
            result.elapsed_seconds = time.time() - t0
            return result

        scored = rank_paths(
            paths, self.embedding_index, self.cfg["scoring"],
            max_path_length=search_cfg["max_path_length"],
            hard_block_nodes=query_hard_block, repo=self.repo,
        )
        # Same oracle filtering as chempath.cli.ChemPathApp.cmd_search --
        # "rejected" routes never make it into result.routes at all.
        for p, s in scored:
            verdict = triage_route(
                p, self.repo, start_mol.id, end_mol.id,
                source_smiles=start_mol.smiles, target_smiles=end_mol.smiles,
            )
            if verdict == REJECTED:
                continue
            result.routes.append(RankedRoute(path=p, score=s, triage=verdict))
        result.elapsed_seconds = time.time() - t0
        return result
