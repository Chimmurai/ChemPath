"""chempath.cli: the console interface.

    python main.py                  menu: 1 search, 2 molecule info, 3 statistics, 4 help (about the demo)
    python main.py <A> <B>          one search A -> B and exit (A and B: SMILES)
"""
from __future__ import annotations

import sys
import time
from typing import Optional

from rich.prompt import Prompt

from chempath.config import ConfigError, config_warnings, load_config
from chempath.chemembedding.embedding_store import EmbeddingFileError
from chempath.chemgraph.graph import GraphFileError
from chempath.chemstorage.files import DataFilesError
from chempath.chemstorage.repository import StoredMolecule
from chempath.chemviewer import console as view
from chempath.chemviewer.console import console
from chempath.session import ChemPathSession, StartupError, routes_to_show

STARTUP_ERRORS = (ConfigError, DataFilesError, GraphFileError, EmbeddingFileError, StartupError)


class ChemPathApp:
    """The interactive menu on top of a loaded ChemPathSession."""

    def __init__(self, session: ChemPathSession):
        self.session = session

    def resolve(self, smiles: str) -> Optional[StoredMolecule]:
        """Finds the molecule for a SMILES string; prints the error and returns None if it is not found."""
        found = self.session.resolve_molecule(smiles)
        if found.molecule is None:
            console.print(f"[red]{found.error}[/red]")
        return found.molecule

    def cmd_search(self, start_query: Optional[str] = None, end_query: Optional[str] = None) -> None:
        """Menu item 1: asks for two SMILES (unless given), searches and prints the routes that routes_to_show selects."""
        view.print_header("Пошук маршруту синтезу")
        start_query = start_query or Prompt.ask("Вихідна речовина (SMILES)")
        end_query = end_query or Prompt.ask("Цільова речовина (SMILES)")
        start_mol = self.resolve(start_query)
        end_mol = self.resolve(end_query) if start_mol is not None else None
        if start_mol is None or end_mol is None:
            console.print("[yellow]Підказка: речовини вводяться як SMILES (назв речовин у базі немає); "
                          "наприклад, фенол -- Oc1ccccc1, оцтова кислота -- CC(=O)O.[/yellow]")
            return

        if start_mol.id == end_mol.id:
            console.print(f"[bold cyan]'{start_query}' і '{end_query}' -- це та сама речовина "
                          f"({start_mol.smiles}). Маршрут -- 0 кроків.[/bold cyan]")
            view.print_molecule_info(start_mol)
            return

        view.print_molecule_info(start_mol)
        view.print_molecule_info(end_mol)

        with console.status("Шукаю маршрут...") as status:
            result = self.session.search(start_mol, end_mol, progress=lambda text: status.update(text))
        for note in result.notes:
            console.print(f"[dim]{note}[/dim]")
        view.print_hypotheses_summary(result.n_hypotheses, result.reachable, result.had_real_path)

        if result.no_path_reason is not None:
            view.print_search_summary(0, 0, result.elapsed_seconds, no_path_reason=result.no_path_reason)
            return

        search_cfg = self.session.cfg["search"]
        shown_base, shown_hypothesis, n_hidden = routes_to_show(result, search_cfg)
        n_base = sum(1 for r in result.routes if not r.is_hypothesis)
        view.print_search_summary(n_base, len(result.routes) - n_base, result.elapsed_seconds)

        index = 0
        if shown_base:
            console.print("\n[bold green]Маршрути з реакцій бази[/bold green]")
            for route in shown_base:
                index += 1
                view.print_path(self.session.repo, route.path, route.score, index=index)
        if shown_hypothesis:
            console.print("\n[bold yellow]Маршрути з гіпотезами (ChemPredict)[/bold yellow]")
            for route in shown_hypothesis:
                index += 1
                view.print_path(self.session.repo, route.path, route.score, index=index)
        if n_hidden:
            ratio = search_cfg["route_score_ratio_threshold"]
            console.print(
                f"[dim](ще {n_hidden} {view.uk_plural(n_hidden, 'маршрут', 'маршрути', 'маршрутів')} не показано -- "
                f"Score суттєво нижчий за найкращий, поріг {ratio:.0%}.)[/dim]"
            )

    def cmd_molecule_info(self) -> None:
        """Menu item 2: a molecule's properties and the number of reactions it takes part in."""
        view.print_header("Інформація про речовину")
        query = Prompt.ask("SMILES речовини")
        mol = self.resolve(query)
        if mol is None:
            return
        view.print_molecule_info(mol)
        console.print(f"Реакцій, де ця речовина -- реагент: {self.session.repo.count_reactions_consuming(mol.id)}")
        console.print(f"Реакцій, де ця речовина -- продукт: {self.session.repo.count_reactions_producing(mol.id)}")

    def cmd_stats(self) -> None:
        """Menu item 3: counts of molecules, reactions, graph nodes and edges, hubs and stop nodes."""
        view.print_header("Статистика")
        view.print_stats(self.session.stats())

    def cmd_about(self) -> None:
        """Menu item 4: the help screen about this demo version."""
        view.print_about()

    def run(self) -> None:
        """The menu loop; returns when the user chooses 0."""
        menu = {
            "1": ("Пошук маршруту синтезу", self.cmd_search),
            "2": ("Інформація про речовину", self.cmd_molecule_info),
            "3": ("Статистика бази/графа", self.cmd_stats),
            "4": ("Довідка (про демо-версію)", self.cmd_about),
            "0": ("Вихід", None),
        }
        while True:
            console.print("\n[bold]Меню:[/bold]")
            for key, (label, _) in menu.items():
                console.print(f"  {key}. {label}")
            choice = Prompt.ask("Ваш вибір", choices=list(menu.keys()), default="1")
            if choice == "0":
                console.print("До зустрічі!")
                return
            menu[choice][1]()


def main(argv=None) -> int:
    """Entry point. Returns the exit code: 0 normal, 2 usage error or the program could not start
    (missing or wrong data files, not enough memory), 130 interrupted with Ctrl+C."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in (0, 2):
        console.print("Використання:  python main.py            (меню)\n"
                      "               python main.py <A> <B>    (один пошук A -> B)")
        return 2
    try:
        cfg = load_config()
        for warning in config_warnings(cfg):
            console.print(f"[yellow][config][/yellow] {warning}")
        session = ChemPathSession(cfg)
        t0 = time.time()
        session.load(progress=lambda text: console.print(f"[dim]{text}[/dim]"))
        console.print(f"[bold cyan]ChemPath[/bold cyan] (демо-версія) · граф {session.graph.number_of_nodes():,} речовин / "
                      f"{session.graph.number_of_edges():,} ребер · завантажено за {time.time() - t0:.0f} с"
                      .replace(",", " "))
        app = ChemPathApp(session)
        if args:
            app.cmd_search(args[0], args[1])
        else:
            app.run()
    except STARTUP_ERRORS as exc:
        console.print(f"[red]{exc}[/red]")
        return 2
    except MemoryError:
        console.print("[red]Не вистачає оперативної пам'яті для завантаження графа (див. розділ Memory у README.md).[/red]")
        return 2
    except KeyboardInterrupt:
        console.print("\nПерервано користувачем.")
        return 130
    return 0
