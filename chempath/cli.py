"""
chempath.cli
--------------
Інтерактивний консольний інтерфейс ChemPath -- єдина точка входу для
користувача.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TaskProgressColumn
from rich.prompt import Prompt, IntPrompt

from chempath.config import get_config, ensure_dirs, validate_config
from chempath.chemstorage.db import init_db
from chempath.chemstorage.repository import ChemRepository
from chempath.chemgraph.graph_builder import build_graph, load_graph, save_graph, graph_stats
from chempath.chemgraph.hub_detection import get_or_compute_hub_nodes, get_or_compute_hub_scores
from chempath.chemgraph.structure_constraints import (
    get_or_compute_hard_block_nodes, load_hard_block_nodes_cached, get_or_compute_element_counts,
    conserved_elements_for_query, compute_element_loss_nodes, target_analog_nodes_for_query,
    inorganic_intermediate_block_nodes_for_query, carbon_count_from_formula,
)
from chempath.chemembedding.embedding_store import build_embedding_index, save_index, load_index
from chempath.chemsearch.pathfinder import bidirectional_reachable, find_k_best_paths
from chempath.chempredict.hypothesis import reconstruct_graph_gap, should_run_predict, path_is_reliable
from chempath.chemvalidate.oracles import triage_route, REJECTED
from chempath.chemvalidate.no_path_reason import format_no_path_reason
from chempath.chemrank.scoring import rank_paths
from chempath.chemviewer import console as view

console = Console()


def _select_routes_to_show(routes, min_shown=3, ratio_threshold=0.6):
    if len(routes) <= min_shown:
        return routes

    top_score = routes[0][1].total if routes[0][1] is not None else None
    if not top_score:
        return routes

    selected = list(routes[:min_shown])
    for path, score in routes[min_shown:]:
        if score is None or (score.total / top_score) < ratio_threshold:
            break
        selected.append((path, score))
    return selected


class ChemPathApp:
    def __init__(self):
        ensure_dirs()
        self.cfg = get_config()
        for warning in validate_config(self.cfg):
            console.print(f"[yellow][config][/yellow] {warning}")
        self.conn = init_db(self.cfg["paths"]["db_file"])
        self.repo = ChemRepository(self.conn)
        self.graph = None
        self.embedding_index = None
        self.hub_nodes = set()
        self.hub_scores = {}
        self.hard_block_nodes = set()
        self.element_counts = {}

    # ------------------------------------------------------------------
    def ensure_graph(self, force_rebuild: bool = False):
        graph_cache = self.cfg["paths"]["graph_cache"]
        loaded_from_disk = False
        if not force_rebuild:
            console.print("[dim]Завантажую збережений граф з диска...[/dim]")
            self.graph = load_graph(graph_cache)
            loaded_from_disk = self.graph is not None
        if self.graph is None or force_rebuild:
            console.print("[cyan]Будую граф реакцій з бази даних (це може зайняти "
                           "кілька хвилин на великій базі -- прогрес друкується нижче)...[/cyan]")
            self.graph = build_graph(self.repo)
        console.print(f"[green]Граф готовий:[/green] {self.graph.number_of_nodes()} речовин, "
                       f"{self.graph.number_of_edges()} реакцій-ребер.")

        n_nodes = self.graph.number_of_nodes()

        def _cached(key):
            c = self.graph.graph.get(key)
            return c is not None and c.get("n_nodes") == n_nodes

        cache_was_complete = loaded_from_disk and all(
            _cached(k) for k in ("_hub_nodes", "_hub_scores", "_hard_block_nodes", "_element_counts")
        )
        if not cache_was_complete:
            console.print("[cyan]Обчислюю допоміжні кеші (хаб-детекція, заборонені іони/"
                           "розчинники, гетероатоми) -- виконується один раз, прогрес нижче...[/cyan]")

        hub_cfg = self.cfg.get("hub_detection", {})
        self.hub_nodes = get_or_compute_hub_nodes(
            self.graph,
            degree_percentile=hub_cfg.get("degree_percentile", 99.0),
            min_degree_threshold=hub_cfg.get("min_degree_threshold", 200),
        )
        self.hub_scores = get_or_compute_hub_scores(
            self.graph,
            degree_percentile=hub_cfg.get("degree_percentile", 99.0),
            min_degree_threshold=hub_cfg.get("min_degree_threshold", 200),
        )
        if self.hub_nodes:
            console.print(f"[dim]Виявлено {len(self.hub_nodes)} явних хаб-молекул "
                            f"(вода/O2/HCl-подібні) -- вони отримають штраф у пошуку шляхів; "
                            f"додатково плавний штраф застосовується до \"прихованих\" хабів "
                            f"середньої популярності.[/dim]")

        is_build_context = force_rebuild or not loaded_from_disk
        if is_build_context:
            self.hard_block_nodes = get_or_compute_hard_block_nodes(self.graph)
            if self.hard_block_nodes:
                console.print(
                    f"[dim]Виявлено {len(self.hard_block_nodes)} вузлів (голі іони/атоми, "
                    f"куровані розчинники) -- вони ПОВНІСТЮ виключаються з проміжних ланок "
                    f"маршрутів (Hard Block), окрім випадку, коли користувач шукає шлях "
                    f"САМЕ до/з них.[/dim]"
                )
        else:
            self.hard_block_nodes, hb_status = load_hard_block_nodes_cached(self.graph)
            if hb_status == "fresh":
                console.print(f"[dim]стоп-вузли: {len(self.hard_block_nodes)} з кеша графа.[/dim]")
            elif hb_status == "stale":
                console.print(
                    "[yellow]Чорний список змінився. Виконайте "
                    "`python manage.py rebuild-graph` -- перебудувати ЛИШЕ граф.[/yellow]"
                )
            else:  # "missing" -- граф ще ніколи не проходив build-крок
                console.print(
                    "[yellow]Кеш стоп-вузлів відсутній (граф ще не проходив через build-крок). "
                    "Виконайте `python manage.py rebuild-graph`.[/yellow]"
                )
        self.element_counts = get_or_compute_element_counts(self.graph)

        if force_rebuild or not cache_was_complete:
            save_graph(self.graph, graph_cache)

    def ensure_embeddings(self, force_rebuild: bool = False):
        emb_cfg = self.cfg["embedding"]
        fp_path = self.cfg["paths"]["fingerprint_cache"]
        neural_path = self.cfg["paths"]["neural_embedding_cache"]
        checkpoint_path = Path(self.cfg["paths"]["processed_dir"]) / "autoencoder_checkpoint.pt"

        if not force_rebuild:
            self.embedding_index = load_index(
                fp_path, neural_path, blend_weight=emb_cfg["neural"]["blend_weight"]
            )
        if self.embedding_index is None or force_rebuild:
            console.print("[cyan]Обчислюю ембединги молекул (фінгерпринти + реакційно-обізнаний "
                           "автоенкодер) -- прогрес друкується нижче, з періодичним "
                           "чекпойнтом на випадок переривання...[/cyan]")
            self.embedding_index = build_embedding_index(
                self.repo,
                radius=emb_cfg["fingerprint"]["radius"],
                n_bits=emb_cfg["fingerprint"]["n_bits"],
                train_neural=True,
                hidden_dim=emb_cfg["neural"]["hidden_dim"],
                latent_dim=emb_cfg["neural"]["latent_dim"],
                epochs=emb_cfg["neural"]["epochs"],
                batch_size=emb_cfg["neural"]["batch_size"],
                learning_rate=emb_cfg["neural"]["learning_rate"],
                blend_weight=emb_cfg["neural"]["blend_weight"],
                use_physchem_descriptors=emb_cfg["neural"].get("use_physchem_descriptors", True),
                reaction_aware=emb_cfg["neural"].get("reaction_aware", True),
                contrastive_weight=emb_cfg["neural"].get("contrastive_weight", 0.5),
                contrastive_margin=emb_cfg["neural"].get("contrastive_margin", 0.3),
                checkpoint_path=checkpoint_path,
                checkpoint_every=emb_cfg["neural"].get("checkpoint_every", 5),
                max_reaction_pairs_per_epoch=emb_cfg["neural"].get("max_reaction_pairs_per_epoch", 200_000),
            )
            save_index(self.embedding_index, fp_path, neural_path)
        console.print(f"[green]Ембединги готові[/green] для {len(self.embedding_index.ids)} молекул.")

    # ------------------------------------------------------------------
    def resolve_molecule(self, query: str):
        query = query.strip()
        mol = self.repo.get_molecule_by_smiles(query)
        if mol is not None:
            return mol

        if "." in query:
            parts = [p for p in query.split(".") if p.strip()]
            console.print(
                f"[red]'{query}' виглядає як {len(parts)} окремі речовини "
                f"(розділені крапкою), а не одна, і як єдина сполука в базі не знайдена.[/red]\n"
                f"[yellow]ChemPath шукає маршрут МІЖ ДВОМА окремими речовинами -- "
                f"введіть їх по одній (наприклад, спочатку '{parts[0]}' як вихідну, "
                f"а іншу окремо як цільову), а не одним рядком через крапку.[/yellow]"
            )
            return None

        candidates = self.repo.search_molecules_by_name(query, limit=5)
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            console.print(f"[yellow]Знайдено кілька речовин за запитом '{query}':[/yellow]")
            for i, c in enumerate(candidates, 1):
                console.print(f"  {i}. {c.name or c.smiles}  ({c.smiles})")
            choice = IntPrompt.ask("Оберіть номер", default=1)
            if 1 <= choice <= len(candidates):
                return candidates[choice - 1]
        return None

    # ------------------------------------------------------------------
    def cmd_search(self):
        view.print_header("Пошук маршруту синтезу")
        start_query = Prompt.ask("Вихідна речовина (SMILES або назва)")
        end_query = Prompt.ask("Цільова речовина (SMILES або назва)")

        start_mol = self.resolve_molecule(start_query)
        end_mol = self.resolve_molecule(end_query)

        if start_mol is None:
            console.print(f"[red]Речовину '{start_query}' не знайдено в базі.[/red]")
            console.print(
                "[yellow]Підказка: спробуйте канонічний SMILES (наприклад, той, що показує "
                "RDKit/PubChem), або перевірте написання назви -- пошук за назвою шукає лише "
                "точний і частковий збіг, без урахування синонімів/CAS-номера.[/yellow]"
            )
            return
        if end_mol is None:
            console.print(f"[red]Речовину '{end_query}' не знайдено в базі.[/red]")
            console.print(
                "[yellow]Підказка: спробуйте канонічний SMILES, або перевірте написання "
                "назви.[/yellow]"
            )
            return

        if start_mol.id == end_mol.id:
            console.print(
                f"[bold cyan]'{start_query}' і '{end_query}' -- це та сама речовина "
                f"({start_mol.smiles}, InChIKey={start_mol.inchikey}). Маршрут -- 0 кроків "
                f"(нічого синтезувати не потрібно).[/bold cyan]"
            )
            view.print_molecule_info(start_mol)
            return

        view.print_molecule_info(start_mol)
        view.print_molecule_info(end_mol)

        search_cfg = self.cfg["search"]
        t0 = time.time()

        query_hard_block = self.hard_block_nodes
        inorganic_block = inorganic_intermediate_block_nodes_for_query(
            self.graph, start_mol.id, end_mol.id,
        )
        if inorganic_block:
            query_hard_block = self.hard_block_nodes | inorganic_block
            console.print(
                f"[dim]Обидві речовини неорганічні (без вуглецю) -- {len(inorganic_block):,} "
                f"органічних вузлів графа виключено з проміжних ланок цього запиту "
                f"(A9).[/dim]".replace(",", " ")
            )

        _progress_columns = (
            TextColumn("[grey62]{task.description}[/grey62]"),
            BarColumn(bar_width=30, style="grey27", complete_style="grey58", finished_style="grey70"),
            TaskProgressColumn(text_format="[grey62]{task.percentage:>3.0f}%[/grey62]"),
        )

        with Progress(*_progress_columns, console=console, transient=True) as progress:
            task = progress.add_task("Перевіряю досяжність (двосторонній BFS)...", total=100)
            reachable, _ = bidirectional_reachable(
                self.graph, start_mol.id, end_mol.id, max_depth=search_cfg["max_path_length"],
                hard_block_nodes=query_hard_block,
                max_search_seconds=search_cfg.get("max_search_seconds", 180.0),
            )
            progress.update(task, completed=10)

        if not reachable:
            view.print_no_path_found()

        # conserved_elements/element_loss_nodes/target_analogs must be
        # computed before reconstruct_graph_gap is called: otherwise
        # ChemPredict's internal reachability check doesn't know about
        # target_analog_nodes and can report reachable=True via a path that
        # find_k_best_paths (below) immediately rejects.
        hub_cfg = self.cfg.get("hub_detection", {})
        conserved_elements = conserved_elements_for_query(
            self.graph, start_mol.id, end_mol.id, element_counts_all=self.element_counts,
        )
        element_loss_nodes = (
            compute_element_loss_nodes(self.element_counts, conserved_elements)
            if conserved_elements else set()
        )
        if conserved_elements:
            console.print(
                f"[dim]Запит зберігає рідкісні гетероатоми {sorted(conserved_elements)} -- "
                f"проміжні речовини без них отримають штраф.[/dim]"
            )

        # target_analogs is used in search/scoring below even though it is
        # no longer printed to the console.
        target_analogs = target_analog_nodes_for_query(self.embedding_index, end_mol.id)

        def _find_paths(k):
            return find_k_best_paths(
                self.graph, start_mol.id, end_mol.id,
                k=k, max_length=search_cfg["max_path_length"],
                hub_nodes=self.hub_nodes, hub_penalty=hub_cfg.get("hub_penalty", 5.0),
                hub_scores=self.hub_scores, hard_block_nodes=query_hard_block,
                element_loss_nodes=element_loss_nodes,
                target_analog_nodes=target_analogs,
                max_search_seconds=search_cfg.get("max_search_seconds", 180.0),
                max_yen_iterations=search_cfg.get("max_yen_iterations", 15000),
            )

        # should_run_predict() needs to know whether a reliable
        # (non-HYPOTHESIS) path already exists, not just the raw
        # "reachable" bool from bidirectional_reachable -- reachable=True
        # can also occur when the only connection is through a hypothesis
        # already persisted to the database from a previous run.
        # find_k_best_paths builds a weighted view of the whole graph
        # (O(E), ~12M edges), so a second call is not cheap -- it is called
        # once here, before ChemPredict: any path found before the graph is
        # modified by hypotheses is already the right answer to "is there a
        # reliable path", and if ChemPredict turns out not to be needed,
        # this same result is reused as final, without a second pass over
        # the whole graph.
        paths = []
        has_reliable_path = False
        predict_cfg = self.cfg["predict"]
        run_predict = False
        n_hypotheses = 0
        predict_reachable = False

        # Друга частина прогрес-бару (10%..85%): пошук k-найкращих шляхів,
        # за потреби ChemPredict (зі своїм справжнім відсотком через
        # progress_callback -- логіка/таймаути пошуку НЕ змінено), і, якщо
        # ChemPredict відновив прохідність, повторний пошук шляхів по
        # оновленому графу. Закривається ДО view.print_hypotheses_summary
        # (окремий Console у chemviewer -- див. коментар вище).
        with Progress(*_progress_columns, console=console, transient=True) as progress:
            task = progress.add_task("Шукаю k найкращих маршрутів...", total=100, completed=10)
            if reachable:
                paths = _find_paths(search_cfg["max_paths_returned"])
            progress.update(task, completed=35)

            has_reliable_path = bool(paths) and path_is_reliable(paths[0])
            run_predict = should_run_predict(
                has_reliable_path, force_always=predict_cfg.get("force_always_generate", False),
            )

            if run_predict:
                progress.update(task, description="ChemPredict: добудовую граф гіпотезами...")

                def _predict_progress(done, total):
                    pct = 35 + int(35 * done / total) if total else 35
                    progress.update(
                        task, completed=min(pct, 70),
                        description=f"ChemPredict: добудовую граф гіпотезами... (стадія {done}/{total})",
                    )

                result = reconstruct_graph_gap(
                    self.repo, self.graph, self.embedding_index,
                    start_mol.id, end_mol.id,
                    top_k_neighbors=predict_cfg["top_k_neighbors"],
                    min_similarity=predict_cfg["min_similarity"],
                    max_hypotheses_per_gap=predict_cfg["max_hypotheses_per_gap"],
                    max_hypothesis_hops=predict_cfg["max_hypothesis_hops"],
                    max_depth=search_cfg["max_path_length"],
                    persist_to_db=False,
                    hub_nodes=self.hub_nodes,
                    min_structural_overlap=predict_cfg.get("min_structural_overlap", 0.25),
                    hard_block_nodes=query_hard_block,
                    target_analog_nodes=target_analogs,
                    force_generate=True,  # сюди дійшли лише тому, що run_predict вже True
                    max_search_seconds=search_cfg.get("max_hypothesis_search_seconds", 120.0),
                    progress_callback=_predict_progress,
                )
                n_hypotheses = len(result.used_hypotheses)
                predict_reachable = result.reachable
                reachable = reachable or predict_reachable
                progress.update(task, completed=70)
                # A second full _find_paths pass here (find_k_best_paths ->
                # _weight_view, an O(E) pass over the whole graph) only runs
                # when no reliable path existed before ChemPredict
                # (has_reliable_path is False, computed above) -- that's the
                # only case where the graph could actually have gained a
                # path that didn't exist before. The invariant in
                # chemrank/scoring.py::rank_paths guarantees that no
                # HYPOTHESIS route can outrank an already-reliable one, so
                # when a reliable path was already found, a repeat pass
                # would not change the top result -- skipping it saves a
                # full O(E) pass over the graph (~12M edges) on every
                # search. The tradeoff: in interactive search the user does
                # not see lower-ranked HYPOTHESIS alternatives added after
                # an already-reliable top result (holdout evaluation always
                # does both passes -- see
                # chemvalidate/holdout_eval.py::_evaluate_one_sample --
                # where completeness matters more than latency).
                if reachable and not has_reliable_path:
                    progress.update(task, description="Шукаю k найкращих маршрутів (з гіпотезами)...")
                    paths = _find_paths(search_cfg["max_paths_returned"])
                progress.update(task, completed=85)
            else:
                progress.update(task, completed=85)

        # The banner only prints when ChemPredict actually ran (run_predict)
        # -- otherwise "n_hypotheses=0, a real path already existed" is
        # simply not shown, rather than shown as "0 hypotheses"
        # (view.print_hypotheses_summary decides the wording itself based
        # on the ran=run_predict flag).
        view.print_hypotheses_summary(
            n_hypotheses, predict_reachable, real_path_already_existed=has_reliable_path, ran=run_predict,
        )

        if not reachable or not paths:
            # format_no_path_reason is called identically from cli.py and
            # api.py -- distinct, honest reasons instead of one generic
            # message or a blanket suggestion to raise max_hypothesis_hops
            # in config.yaml. reachable_without_blacklist is only computed
            # here (not on the fast/successful path) -- a second,
            # without-blacklist BFS pass just to distinguish "a path exists
            # but only through blocked nodes" from "no path exists at all".
            reachable_without_blacklist = None
            if not reachable and start_mol.id in self.graph and end_mol.id in self.graph:
                reachable_without_blacklist, _ = bidirectional_reachable(
                    self.graph, start_mol.id, end_mol.id, max_depth=search_cfg["max_path_length"],
                    hard_block_nodes=set(),
                    max_search_seconds=search_cfg.get("max_search_seconds", 180.0),
                )
            reason = format_no_path_reason(
                start_id=start_mol.id, end_id=end_mol.id,
                graph_has_start=start_mol.id in self.graph, graph_has_end=end_mol.id in self.graph,
                reachable_with_blacklist=reachable,
                reachable_without_blacklist=reachable_without_blacklist,
                inorganic_block=inorganic_block,
                run_predict=run_predict, n_hypotheses=n_hypotheses, predict_reachable=predict_reachable,
                start_smiles=start_mol.smiles, end_smiles=end_mol.smiles,
            )
            view.print_search_summary(0, time.time() - t0, no_path_reason=reason)
            return

        with Progress(*_progress_columns, console=console, transient=True) as progress:
            task = progress.add_task("Ранжую маршрути (ChemRank)...", total=100, completed=85)
            scored = rank_paths(paths, self.embedding_index, self.cfg["scoring"],
                                 max_path_length=search_cfg["max_path_length"],
                                 hard_block_nodes=query_hard_block, repo=self.repo)
            progress.update(task, completed=100)

        # chemvalidate.oracles: a hard filter, independent of the numeric
        # Score, before the user ever sees a route. "rejected" (a blocked
        # intermediate/dead cycle/target on the wrong side) is never
        # shown, even if ChemRank happened to give it a decent Score -- a
        # safety net for a stale on-disk hard_block_nodes cache, not a
        # replacement for find_k_best_paths(hard_block_nodes=...).
        triaged = [
            (path, score, triage_route(
                path, self.repo, start_mol.id, end_mol.id,
                source_smiles=start_mol.smiles, target_smiles=end_mol.smiles,
            ))
            for path, score in scored
        ]
        n_rejected = sum(1 for _, _, verdict in triaged if verdict == REJECTED)
        routes = [(p, s) for p, s, v in triaged if v != REJECTED]

        elapsed = time.time() - t0
        view.print_search_summary(len(routes), elapsed)
        if n_rejected:
            rejected_word = view._uk_plural(n_rejected, "маршрут", "маршрути", "маршрутів")
            console.print(
                f"[dim](ще {n_rejected} {rejected_word} додатково відхилено oracle-перевіркою "
                f"-- заблокований проміжний вузол, мертвий цикл або ціль з неправильного боку "
                f"ланцюга, попри прийнятний ChemRank Score.)[/dim]"
            )

        # Instead of showing all found routes (up to max_paths_returned,
        # default 10), an adaptive selection (_select_routes_to_show above)
        # shows at least min_paths_shown (default 3), then further routes
        # until their Score, normalized against the best route, drops below
        # route_score_ratio_threshold (default 0.6). Both parameters live in
        # config.yaml under search: -- this only affects what is displayed,
        # not the ChemRank Score itself.
        shown = _select_routes_to_show(
            routes,
            min_shown=search_cfg.get("min_paths_shown", 3),
            ratio_threshold=search_cfg.get("route_score_ratio_threshold", 0.6),
        )
        for i, (path, score) in enumerate(shown, start=1):
            view.print_path(self.repo, path, score, index=i)

        n_hidden_by_threshold = len(routes) - len(shown)
        if n_hidden_by_threshold:
            hidden_route_word = view._uk_plural(n_hidden_by_threshold, "маршрут", "маршрути", "маршрутів")
            console.print(
                f"[dim](ще {n_hidden_by_threshold} {hidden_route_word} не показано -- "
                f"Score суттєво нижчий за найкращий, поріг "
                f"{search_cfg.get('route_score_ratio_threshold', 0.6):.0%}.)[/dim]"
            )

    def cmd_molecule_info(self):
        view.print_header("Інформація про речовину")
        query = Prompt.ask("SMILES або назва речовини")
        mol = self.resolve_molecule(query)
        if mol is None:
            console.print(f"[red]Речовину '{query}' не знайдено.[/red]")
            return
        view.print_molecule_info(mol)
        n_out = len(self.repo.reactions_consuming(mol.id))
        n_in = len(self.repo.reactions_producing(mol.id))
        console.print(f"Реакцій, де ця речовина -- реагент: {n_out}")
        console.print(f"Реакцій, де ця речовина -- продукт: {n_in}")

        # 2D structure rendering (RDKit) is best-effort: any failure
        # (Pillow not installed, SMILES doesn't parse) just prints a short
        # explanation and never interrupts the rest of the command.
        images_dir = Path(self.cfg["paths"].get("product_dir", self.cfg["paths"].get("processed_dir", "."))) / "mol_images"
        img_path = view.render_structure_image(mol, images_dir)
        if img_path is not None:
            console.print(f"[dim]Структура (2D, RDKit): {img_path}[/dim]")
            self._try_open_file(img_path)
        else:
            console.print(
                "[dim]Не вдалося намалювати 2D-структуру (можливо, не встановлено Pillow: "
                "pip install Pillow) -- пропускаю, решта інформації не постраждала.[/dim]"
            )

    def _try_open_file(self, path) -> None:
        """Best-effort: opens a just-generated file (e.g. a structure
        image) in the OS's default application. The path is already
        printed above, so a silent failure here hides nothing from the
        user -- they can always open the file themselves."""
        try:
            if sys.platform == "win32":
                os.startfile(str(path))  # noqa: тільки локальний файл, який ми самі щойно створили
            elif sys.platform == "darwin":
                subprocess.run(["open", str(path)], check=False)
            else:
                subprocess.run(["xdg-open", str(path)], check=False)
        except Exception:
            pass

    def cmd_stats(self):
        view.print_header("Статистика")
        console.print(f"Молекул у базі: {self.repo.count_molecules()}")
        console.print(f"Реакцій у базі: {self.repo.count_reactions()}")
        if self.graph is not None:
            view.print_stats(graph_stats(self.graph))

        # Uses the same load_hard_block_nodes_cached as ensure_graph on a
        # normal startup -- not a separate copy of the signature check,
        # just reads and prints what it returns.
        console.print("\n[bold]Стоп-вузли (hard block):[/bold]")
        if self.graph is None:
            console.print("  [yellow]граф ще не завантажено.[/yellow]")
        else:
            nodes, status = load_hard_block_nodes_cached(self.graph)
            cache = self.graph.graph.get("_hard_block_nodes") or {}
            console.print(f"  вузлів у блоці: {len(nodes):,}".replace(",", " "))
            console.print(f"  підпис (n_nodes, min_heavy_atoms, len(blacklist)): {cache.get('sig')}")
            console.print(f"  зібрано: {cache.get('built_at', '?')}")
            status_label = {
                "fresh": "[green]актуальний[/green]",
                "stale": "[yellow]застарілий -- виконайте `python manage.py rebuild-graph`[/yellow]",
                "missing": "[yellow]кешу нема -- виконайте `python manage.py rebuild-graph`[/yellow]",
            }[status]
            console.print(f"  {status_label}")

    # Build/admin actions (rebuild-graph/rebuild-embeddings/rebuild-all) are
    # not part of this interactive menu -- see manage.py, which delegates to
    # build_pipeline.py --skip-import.

    # Holdout evaluation is not part of this menu -- run
    # `python manage.py holdout [--mode full|hypothesis|redundancy] [--n N]`
    # (scripts/run_holdout.py) instead.

    # Integrity audits are not part of this menu -- run
    # `python manage.py audit` (scripts/audit_integrity.py) instead.

    # ------------------------------------------------------------------
    def run(self):
        if self.repo.count_molecules() == 0:
            console.print(
                "[yellow]База даних порожня.[/yellow] Файли даних (chempath.sqlite3, "
                "graph.gpickle, fingerprints.npz, neural_embeddings.npz) відсутні в "
                "data/product/ -- завантажте їх окремо (див. розділ \"Data\" у README.md) "
                "і покладіть у цю папку перед запуском."
            )
            return

        self.ensure_graph()
        self.ensure_embeddings()

        # Printed after ensure_graph() because it needs the graph's actual
        # n_molecules/n_reaction_edges, not a 0/0 placeholder.
        view.print_startup_banner(graph_stats(self.graph))

        # Build/admin actions (rebuild-graph/rebuild-embeddings/rebuild-all,
        # integrity audit) and holdout evaluation are not part of this menu
        # -- see manage.py (rebuild-*, audit, holdout) and
        # scripts/run_holdout.py. This menu only covers search/info/stats.
        menu = {
            "1": ("Пошук маршруту синтезу", self.cmd_search),
            "2": ("Інформація про речовину", self.cmd_molecule_info),
            "3": ("Статистика бази/графа", self.cmd_stats),
            "0": ("Вихід", None),
        }

        while True:
            console.print("\n[bold]Меню:[/bold]")
            for key, (label, _) in menu.items():
                console.print(f"  {key}. {label}")
            choice = Prompt.ask("Ваш вибір", choices=list(menu.keys()), default="1")
            if choice == "0":
                console.print("До зустрічі!")
                break
            _, handler = menu[choice]
            try:
                handler()
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                console.print(f"[red]Помилка: {exc}[/red]")


def main():
    app = ChemPathApp()
    try:
        app.run()
    except KeyboardInterrupt:
        console.print("\nПерервано користувачем.")
        sys.exit(0)


if __name__ == "__main__":
    main()
