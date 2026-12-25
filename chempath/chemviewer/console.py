"""chemviewer.console: printing of molecules, routes and results (rich). Only printing; no scoring logic."""
from __future__ import annotations

from typing import List, Optional

from rdkit import Chem
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from chempath.chemrank.scoring import ScoreBreakdown
from chempath.chemsearch.pathfinder import ReactionPath
from chempath.chemstorage.repository import ChemRepository

console = Console()

# colour of a 0..1 score: dark red (0) -> yellow (0.5) -> green (1)
_GRADIENT_STOPS = ((139, 0, 0), (219, 172, 8), (0, 153, 51))

# a reaction agent containing one of these elements is shown as a catalyst
_CATALYST_METAL_TOKENS = (
    "Pd", "Ni", "Cu", "Pt", "Rh", "Ru", "Fe", "Co", "Mn", "Cr", "Zn",
    "Ag", "Au", "Ir", "Os", "Mo", "W", "Ti", "Pb", "Sn", "V", "Ce", "Zr",
)
_INTERNAL_CONDITION_KEYS = frozenset({"generated_by", "analog_reaction_id"})


def score_to_color(value: float) -> str:
    """rich colour string for a score: dark red at 0, yellow at 0.5, green at 1 (values are clipped to [0, 1])."""
    v = max(0.0, min(1.0, value))
    low, mid, high = _GRADIENT_STOPS
    if v <= 0.5:
        a, b, t = low, mid, v / 0.5
    else:
        a, b, t = mid, high, (v - 0.5) / 0.5
    r, g, b_ = (round(a[i] + (b[i] - a[i]) * t) for i in range(3))
    return f"rgb({r},{g},{b_})"


def colorize_score(value: float, fmt: str = "{:.3f}") -> str:
    """The number formatted with fmt and wrapped in a rich colour tag."""
    color = score_to_color(value)
    return f"[{color}]{fmt.format(value)}[/{color}]"


def uk_plural(n: int, one: str, few: str, many: str) -> str:
    """Ukrainian plural form: 1 маршрут, 2 маршрути, 5 маршрутів."""
    n_abs = abs(n) % 100
    n1 = n_abs % 10
    if 11 <= n_abs <= 14:
        return many
    if n1 == 1:
        return one
    if 2 <= n1 <= 4:
        return few
    return many


def _canonical_agent_smiles(raw_smiles: str) -> str:
    """Canonical SMILES of a reaction agent; the input is returned unchanged if RDKit cannot parse it."""
    raw_smiles = (raw_smiles or "").strip()
    if not raw_smiles:
        return raw_smiles
    try:
        mol = Chem.MolFromSmiles(raw_smiles)
        return raw_smiles if mol is None else Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return raw_smiles


def _is_catalyst_like(canonical_smiles: str) -> bool:
    """True if the agent contains a transition or heavy metal from the list above (only affects the label)."""
    return any(f"[{token}" in canonical_smiles or canonical_smiles.startswith(token)
               for token in _CATALYST_METAL_TOKENS)


def _format_conditions(reaction) -> str:
    """Catalysts and agents/solvents of a database reaction, then any other recorded conditions."""
    if not reaction.conditions:
        return ""
    pieces: List[str] = []

    agents = reaction.conditions.get("agents_raw_smiles")
    if agents:
        seen = set()
        catalysts: List[str] = []
        plain_agents: List[str] = []
        for raw in agents:
            canon = _canonical_agent_smiles(raw)
            if not canon or canon in seen:
                continue
            seen.add(canon)
            (catalysts if _is_catalyst_like(canon) else plain_agents).append(canon)
        if catalysts:
            pieces.append(f"[bold magenta]каталізатор: {', '.join(catalysts)}[/bold magenta]")
        if plain_agents:
            pieces.append(f"[cyan]агент/розчинник: {', '.join(plain_agents)}[/cyan]")

    for key, value in reaction.conditions.items():
        if key == "agents_raw_smiles" or key in _INTERNAL_CONDITION_KEYS:
            continue
        if value in (None, "", []):
            continue
        pieces.append(f"[dim]{key}={value}[/dim]")

    return "  [" + ", ".join(pieces) + "]" if pieces else ""


def print_header(title: str) -> None:
    """A horizontal rule with a title."""
    console.rule(f"[bold cyan]{title}[/bold cyan]")


def print_molecule_info(mol) -> None:
    """A panel with SMILES, formula, molar mass and InChIKey of a molecule (name only if the database has one)."""
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_row("SMILES", mol.smiles)
    table.add_row("Формула", mol.formula or "—")
    table.add_row("Маса", f"{mol.mol_weight:.2f} г/моль" if mol.mol_weight else "—")
    table.add_row("InChIKey", mol.inchikey)
    if mol.name:
        table.add_row("Назва", mol.name)
    console.print(Panel(table, title=mol.name or mol.smiles, border_style="green"))


def _format_full_equation(repo: ChemRepository, step) -> str:
    """'reactants -> products [conditions]' of one step; the molecules the route passes through are highlighted."""
    from_mol = repo.get_molecule_by_id(step.from_molecule_id)
    to_mol = repo.get_molecule_by_id(step.to_molecule_id)
    from_smiles = from_mol.smiles if from_mol else "?"
    to_smiles = to_mol.smiles if to_mol else "?"

    if step.is_hypothesis:
        conf = f" довіра={step.hypothesis_confidence:.2f}" if step.hypothesis_confidence else ""
        expl = step.explanation or "аналогія за структурною/векторною подібністю"
        return f"[bold]{from_smiles} → {to_smiles}[/bold]  [ГІПОТЕЗА,{conf} {expl}]"

    reaction = repo.get_reaction(step.reaction_id)
    if reaction is None:
        return f"[bold]{from_smiles} → {to_smiles}[/bold]"

    def _mark(mol, is_connecting):
        """SMILES of a molecule, highlighted if it is the one the route passes through."""
        smi = mol.smiles if mol is not None else "?"
        return f"[bold cyan]{smi}[/bold cyan]" if is_connecting else smi

    reactant_mols = [repo.get_molecule_by_id(mid) for mid in reaction.reactant_ids]
    product_mols = [repo.get_molecule_by_id(mid) for mid in reaction.product_ids]
    lhs = " + ".join(_mark(m, m is not None and m.id == step.from_molecule_id) for m in reactant_mols) or "?"
    rhs = " + ".join(_mark(m, m is not None and m.id == step.to_molecule_id) for m in product_mols) or "?"
    return f"{lhs} → {rhs}{_format_conditions(reaction)}"


def print_path(repo: ChemRepository, path: ReactionPath, score: Optional[ScoreBreakdown] = None,
               index: int = 1) -> None:
    """Prints one route: a title with its length and score, a table of steps, and (if given) the score breakdown."""
    mols = [repo.get_molecule_by_id(mid) for mid in path.molecule_ids]
    names = [m.name or m.smiles for m in mols if m is not None]
    title = f"Маршрут №{index}  ({path.length} {uk_plural(path.length, 'крок', 'кроки', 'кроків')})"
    if path.has_hypothesis_steps:
        title += "  [bold yellow]містить гіпотезу[/bold yellow]"
    if score is not None:
        title += f"   Score = {score.total:.3f}"
        if score.severity_score < 0.999:
            title += f"  [{score_to_color(score.severity_score)}]● важкість {score.severity_score:.2f}[/]"
    console.print(Panel.fit(Text(" → ".join(names), style="bold"), title=Text.from_markup(title),
                            border_style="magenta"))

    table = Table(title=None, show_lines=True)
    table.add_column("№", justify="right")
    table.add_column("Реакція (реагенти + умови → продукти)")
    table.add_column("Тип")
    table.add_column("Джерело")
    for i, step in enumerate(path.steps, start=1):
        if step.is_hypothesis:
            source_label = Text(
                f"ГІПОТЕЗА (довіра {step.hypothesis_confidence:.2f})" if step.hypothesis_confidence else "ГІПОТЕЗА",
                style="bold yellow",
            )
        else:
            source_label = Text(f"реакція №{step.reaction_id}", style="green")
        table.add_row(str(i), _format_full_equation(repo, step), step.reaction_type, source_label)
    console.print(table)
    if score is not None:
        print_score_breakdown(score)


def print_score_breakdown(score: ScoreBreakdown) -> None:
    """Prints every ChemRank criterion of a route, the applied direct-path bonus and the final score."""
    table = Table(title="Розбір оцінки (ChemRank Score)", show_header=True, box=None)
    table.add_column("Складова")
    table.add_column("Значення", justify="right")
    table.add_row("EmbeddingSimilarity", colorize_score(score.embedding_similarity))
    table.add_row("StructuralSimilarity", colorize_score(score.structural_similarity))
    table.add_row("ReactionSimilarity", colorize_score(score.reaction_similarity))
    table.add_row("PathLength (норм.)", colorize_score(score.path_length_score))
    table.add_row("ChemicalConstraints", colorize_score(score.chemical_constraints_score))
    severity_note = "" if score.severity_score >= 0.999 else "  [dim](виявлено проблему з плаузибельністю кроку)[/dim]"
    table.add_row("SeverityScore (важкість)", colorize_score(score.severity_score) + severity_note)
    if score.direct_path_bonus:
        table.add_row("DirectPathBonus",
                      f"[green]+{score.direct_path_bonus * 100:.0f}%[/green] (прямий однокроковий маршрут)")
    table.add_row("[bold]ПІДСУМКОВИЙ SCORE[/bold]", f"[bold]{colorize_score(score.total)}[/bold]")
    console.print(table)


def print_hypotheses_summary(n_hypotheses: int, reachable: bool, real_path_already_existed: bool) -> None:
    """One panel about what ChemPredict did (it runs on every query)."""
    if real_path_already_existed and n_hypotheses == 0:
        console.print(Panel("Реальний шлях у базі вже є; ChemPredict не знайшов гіпотез для порівняння.",
                            style="bold cyan"))
    elif real_path_already_existed:
        console.print(Panel(f"Реальний шлях у базі вже є. Додатково для порівняння ChemPredict "
                            f"згенерував {n_hypotheses} гіпотетичних реакцій.", style="bold cyan"))
    elif reachable:
        console.print(Panel(f"Граф добудовано: додано {n_hypotheses} гіпотетичних реакцій, "
                            f"після чого шлях знайдено.", style="bold green"))
    else:
        console.print(Panel(
            f"Навіть після додавання {n_hypotheses} гіпотетичних реакцій шлях знайти не вдалося. "
            f"Найімовірніше, вихідна й цільова речовини не споріднені жодним правдоподібним ланцюгом "
            f"реакцій у межах цієї бази, або єдиний місток проходить через заборонений проміжний вузол "
            f"(голий іон чи розчинник-пастка). Перевірте правильність самого запиту.",
            style="bold red"))


def print_search_summary(n_base: int, n_hypothesis: int, elapsed: float, no_path_reason: Optional[str] = None) -> None:
    """One line: how many routes from the database and with hypotheses were found and how long it took
    (or the reason why there is no route)."""
    if no_path_reason is not None:
        console.print(f"[red]Маршрут не знайдено.[/red] {no_path_reason}")
        return
    parts = []
    if n_base:
        parts.append(f"[bold green]{n_base} {uk_plural(n_base, 'маршрут', 'маршрути', 'маршрутів')} "
                     f"з бази[/bold green]")
    if n_hypothesis:
        parts.append(f"[bold yellow]{n_hypothesis} {uk_plural(n_hypothesis, 'маршрут', 'маршрути', 'маршрутів')} "
                     f"з гіпотезами[/bold yellow]")
    console.print("  ·  ".join(parts) + f"  ·  {elapsed:.1f} с")


def print_about() -> None:
    """The help screen: what this demo version is, how to use it and what it does not do."""
    text = (
        "[bold]Це демо-версія продукту ChemPath[/bold] -- системи пошуку маршрутів хімічного синтезу.\n\n"
        "[bold]Що вона робить.[/bold] Шукає маршрут між двома речовинами в графі реакцій із відкритих баз. "
        "Якщо в базі бракує ланки, пропонує гіпотезу за аналогією зі схожою речовиною й позначає її "
        "як гіпотезу, а не факт.\n\n"
        "[bold]Як користуватись.[/bold] Речовини вводяться як SMILES (назв у базі немає): "
        "фенол -- Oc1ccccc1, оцтова кислота -- CC(=O)O. Пункт 1 шукає маршрут, пункт 2 показує дані про "
        "речовину, пункт 3 -- статистику бази. Один пошук без меню: python main.py <A> <B>.\n\n"
        "[bold]Обмеження демо-версії.[/bold] Лише консоль, без графічного інтерфейсу й пошуку за назвою "
        "(вони є в повній версії продукту). Гіпотези -- це структурні аналогії, а не підтверджена хімія; "
        "умови, вихід і селективність реакцій не оцінюються."
    )
    console.print(Panel(text, title="Довідка · ChemPath (демо-версія)", border_style="cyan"))


def print_stats(stats: dict) -> None:
    """Prints a label -> value table (integers with spaces between thousands)."""
    table = Table(title="Статистика бази і графа ChemPath", show_header=False)
    for label, value in stats.items():
        table.add_row(label, f"{value:,}".replace(",", " ") if isinstance(value, int) else str(value))
    console.print(table)
