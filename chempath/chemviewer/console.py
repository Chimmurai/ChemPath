"""
chemviewer.console
---------------------
Console rendering of search results -- reaction equations, conditions,
warnings, route scores. Uses rich for clean output.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from rdkit import Chem
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from chempath.chemrank.scoring import ScoreBreakdown
from chempath.chemsearch.pathfinder import ReactionPath
from chempath.chemstorage.repository import ChemRepository

console = Console()


# --- Color gradient for 0..1 scores ---------------------------------------
# Color-codes any 0..1 score in the ChemRank report (SeverityScore and the
# other score components alike) -- dark red (0.0, worst) -> yellow (0.5)
# -> green (1.0, best), linearly interpolated in RGB. rich supports
# truecolor markup "[rgb(r,g,b)]...[/]" directly, no external color
# library needed.
_SEVERITY_GRADIENT_STOPS = ((139, 0, 0), (219, 172, 8), (0, 153, 51))  # dark red, yellow, green


def _lerp_channel(a: int, b: int, t: float) -> int:
    return round(a + (b - a) * t)


def score_to_color(value: float) -> str:
    """Maps a 0..1 score (clamped if out of range) to a rich truecolor
    string "rgb(r,g,b)" along the three-stop gradient above."""
    v = max(0.0, min(1.0, value))
    low, mid, high = _SEVERITY_GRADIENT_STOPS
    if v <= 0.5:
        t = v / 0.5
        r, g, b = (_lerp_channel(low[i], mid[i], t) for i in range(3))
    else:
        t = (v - 0.5) / 0.5
        r, g, b = (_lerp_channel(mid[i], high[i], t) for i in range(3))
    return f"rgb({r},{g},{b})"


def _uk_plural(n: int, one: str, few: str, many: str) -> str:
    """Ukrainian "number + noun" agreement (1 маршрут / 2 маршрути / 5
    маршрутів) -- needed in several summary lines, so it's a shared
    utility instead of being duplicated."""
    n_abs = abs(n) % 100
    n1 = n_abs % 10
    if 11 <= n_abs <= 14:
        return many
    if n1 == 1:
        return one
    if 2 <= n1 <= 4:
        return few
    return many


def colorize_score(value: float, fmt: str = "{:.3f}") -> str:
    """Ready-to-print rich-markup text for a single 0..1 score, e.g.
    colorize_score(0.83) -> '[rgb(64,142,25)]0.830[/rgb(64,142,25)]'."""
    color = score_to_color(value)
    return f"[{color}]{fmt.format(value)}[/{color}]"

# Elements whose presence in an agent's SMILES almost always means "this
# is a metal catalyst", rather than a solvent or plain auxiliary medium
# (H2O, EtOH, DMF, etc.) -- a narrow but practical list of transition (and
# a few other catalytically typical) metals that actually show up in
# USPTO/ORD reaction conditions (Pd/Cu/Ni complexes and similar). This is
# not a full chemical classification of catalysts (that would need a
# dedicated reference) -- just the simplest reliable heuristic signal
# that covers the large majority of real cases.
_CATALYST_METAL_TOKENS = (
    "Pd", "Ni", "Cu", "Pt", "Rh", "Ru", "Fe", "Co", "Mn", "Cr", "Zn",
    "Ag", "Au", "Ir", "Os", "Mo", "W", "Ti", "Pb", "Sn", "V", "Ce", "Zr",
)

# Keys in Reaction.conditions that are INTERNAL ChemPredict bookkeeping
# (tracing a hypothesis back to its source in the database), not actual
# reaction conditions -- they shouldn't clutter the equation in the
# console (for hypotheses, this data is already shown via the separate
# "[HYPOTHESIS, ...]" branch above in _format_full_equation).
_INTERNAL_CONDITION_KEYS = frozenset({"generated_by", "analog_reaction_id"})


def _canonical_agent_smiles(raw_smiles: str) -> str:
    """Canonicalizes a single "raw" agent/catalyst SMILES from
    agents_raw_smiles (conditions, chemdata/reaction.py
    parse_reaction_smiles), the same way it's done for reactants/products
    (chemdata/molecule.py normalize_smiles). Without this, reaction
    conditions are shown literally as they appear in the raw data, e.g.
    agents_raw_smiles=['C1C=CC=CC=1'] instead of the canonical 'c1ccccc1'
    (benzene), which looks unrecognizable both visually and chemically.
    If RDKit can't parse the string, it's returned as-is -- bad data
    isn't hidden, just honestly shown as the original."""
    raw_smiles = (raw_smiles or "").strip()
    if not raw_smiles:
        return raw_smiles
    try:
        mol = Chem.MolFromSmiles(raw_smiles)
        if mol is None:
            return raw_smiles
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return raw_smiles


def _is_catalyst_like(canonical_smiles: str) -> bool:
    """A very simple heuristic for "this is likely a metal catalyst":
    looks for the symbol of a transition (or other catalytically typical)
    metal among the SMILES atoms. Deliberately conservative (would rather
    miss a real catalyst with no explicit metal than mislabel an ordinary
    solvent) -- a full reference of known catalytic systems would be a
    much larger undertaking."""
    for token in _CATALYST_METAL_TOKENS:
        if f"[{token}" in canonical_smiles or canonical_smiles.startswith(token):
            return True
    return False


def _format_conditions(reaction) -> str:
    """Builds a clean, colorized reaction-conditions string from
    reaction.conditions, instead of a raw "{k}={v}" dump of the dict
    (which for agents_raw_smiles=['C1C=CC=CC=1'] would read as an
    unrecognizable mess).

    Catalysts/agents (agents_raw_smiles) are CANONICALIZED (via
    _canonical_agent_smiles) and color-highlighted for EVERY reaction
    that has conditions, consistently rather than only sometimes. Likely
    metal catalysts (per _is_catalyst_like) get a separate, brighter
    "catalyst" label; other agents get a more neutral "agent/solvent"
    label, so as not to overstate confidence where it might just be an
    ordinary solvent."""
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
            # Canonical SMILES itself is the label -- no hardcoded
            # name dictionary; a substances DB will provide readable
            # names for agents/catalysts in a later version.
            label = canon
            if _is_catalyst_like(canon):
                catalysts.append(label)
            else:
                plain_agents.append(label)
        if catalysts:
            joined = ", ".join(catalysts)
            pieces.append(f"[bold magenta]каталізатор: {joined}[/bold magenta]")
        if plain_agents:
            joined = ", ".join(plain_agents)
            pieces.append(f"[cyan]агент/розчинник: {joined}[/cyan]")

    for key, value in reaction.conditions.items():
        if key == "agents_raw_smiles" or key in _INTERNAL_CONDITION_KEYS:
            continue
        if value in (None, "", []):
            continue
        pieces.append(f"[dim]{key}={value}[/dim]")

    if not pieces:
        return ""
    return "  [" + ", ".join(pieces) + "]"


def print_header(title: str) -> None:
    console.rule(f"[bold cyan]{title}[/bold cyan]")


def print_molecule_info(mol) -> None:
    """Full substance card: SMILES, formula, mass, InChIKey, and a common
    name if one is stored in the database (mol.name). A substance with no
    stored name shows only its formula/SMILES -- names come from the
    database only, never invented or guessed here."""
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_row("SMILES", mol.smiles)
    table.add_row("Формула", mol.formula or "—")
    table.add_row("Маса", f"{mol.mol_weight:.2f} г/моль" if mol.mol_weight else "—")
    table.add_row("InChIKey", mol.inchikey)
    if mol.name:
        table.add_row("Назва", mol.name)
    console.print(Panel(table, title=mol.name or mol.smiles, border_style="green"))


def render_structure_image(mol, images_dir: str | Path) -> Optional[Path]:
    """Renders the molecule's 2D structure (RDKit Chem.Draw) to a PNG file
    in images_dir, named by InChIKey -- stable and filesystem-safe, and
    shared across repeated lookups of the same substance instead of
    accumulating duplicate files.

    Best-effort by design (called from cli.py's cmd_molecule_info, which
    treats a None return as "skip the image, the rest of the command is
    unaffected"): returns None, rather than raising, if Pillow isn't
    installed (RDKit's Draw module needs it), the SMILES doesn't parse, or
    the file can't be written."""
    try:
        from rdkit.Chem import Draw
    except ImportError:
        return None

    mol_obj = Chem.MolFromSmiles(mol.smiles)
    if mol_obj is None:
        return None

    images_dir = Path(images_dir)
    img_path = images_dir / f"{mol.inchikey}.png"
    try:
        images_dir.mkdir(parents=True, exist_ok=True)
        Draw.MolToFile(mol_obj, str(img_path), size=(500, 500))
    except Exception:
        return None
    return img_path


def _format_full_equation(repo: ChemRepository, step) -> str:
    """"Reaction Resolver": instead of a bare "from_smiles -> to_smiles",
    pulls the FULL reaction composition from the database (all reactants/
    products, including catalysts/solvents from the conditions), and
    shows the "net" transformation -- what was actually added or split
    off (e.g. "+ H2O" for a hydrolysis) rather than just the pair of
    nodes on the graph edge.

    The reactant/product that IS the graph edge's own node
    (from_molecule_id/to_molecule_id) -- i.e. the substantive
    transformation of this step -- is visually highlighted (bold), while
    the accompanying co-reactants/solvents from the same multi-component
    reaction stay as plain text. This avoids the reader losing track of
    which product of one step is the reactant of the next: the product of
    step 1 is guaranteed by the graph to be a reactant of step 2, but it
    can be easy to miss among the other co-reactants of that same
    reaction without the highlight.

    For hypotheses (not yet a real reaction in the database), shows the
    actual SMILES equation for this transition (from -> to) plus a
    concise explanation of the analogy, rather than a long free-text
    description with no concrete equation."""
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

    reactant_mols = [repo.get_molecule_by_id(mid) for mid in reaction.reactant_ids]
    product_mols = [repo.get_molecule_by_id(mid) for mid in reaction.product_ids]

    def _mark(mol, is_connecting):
        smi = mol.smiles if mol is not None else "?"
        return f"[bold cyan]{smi}[/bold cyan]" if is_connecting else smi

    reactant_parts = [_mark(m, m is not None and m.id == step.from_molecule_id) for m in reactant_mols]
    product_parts = [_mark(m, m is not None and m.id == step.to_molecule_id) for m in product_mols]

    lhs = " + ".join(reactant_parts) if reactant_parts else "?"
    rhs = " + ".join(product_parts) if product_parts else "?"

    conditions_txt = _format_conditions(reaction)

    return f"{lhs} → {rhs}{conditions_txt}"


def print_path(
    repo: ChemRepository, path: ReactionPath, score: Optional[ScoreBreakdown] = None,
    index: int = 1,
) -> None:
    """Full route view: a titled panel with the molecule chain, then a
    table with every step's full equation, type, source and frequency,
    then the full ChemRank score breakdown (print_score_breakdown)."""
    mols = [repo.get_molecule_by_id(mid) for mid in path.molecule_ids]
    names = [m.name or m.smiles for m in mols if m is not None]

    step_word = _uk_plural(path.length, "крок", "кроки", "кроків")
    title = f"Маршрут №{index}  ({path.length} {step_word})"
    if score is not None:
        title += f"   Score = {score.total:.3f}"
        severity = getattr(score, "severity_score", 1.0)
        if severity < 0.999:
            title += f"  [{score_to_color(severity)}]● важкість {severity:.2f}[/{score_to_color(severity)}]"
    title_renderable = Text.from_markup(title) if score is not None else title
    console.print(Panel.fit(Text(" → ".join(names), style="bold"), title=title_renderable, border_style="magenta"))

    table = Table(title=None, show_lines=True)
    table.add_column("№", justify="right")
    table.add_column("Повне рівняння реакції (реагенти + умови → продукти)")
    table.add_column("Тип")
    table.add_column("Джерело")
    table.add_column("Частота", justify="right")

    for i, step in enumerate(path.steps, start=1):
        equation = _format_full_equation(repo, step)
        if step.is_hypothesis:
            source_label = Text(
                f"ГІПОТЕЗА (довіра {step.hypothesis_confidence:.2f})" if step.hypothesis_confidence else "ГІПОТЕЗА",
                style="bold yellow",
            )
        else:
            source_label = Text(f"реакція №{step.reaction_id}", style="green")
        table.add_row(str(i), equation, step.reaction_type, source_label, str(step.frequency))

    console.print(table)

    if score is not None:
        print_score_breakdown(score)


def print_score_breakdown(score: ScoreBreakdown) -> None:
    """Each 0..1 score gets a color indicator (dark red -> yellow ->
    green, score_to_color above) -- clearer than bare numbers, especially
    for SeverityScore: a route with a problem shows HOW it was affected,
    rather than just the total dropping to the floor with no
    explanation."""
    table = Table(title="Розбір оцінки (ChemRank Score)", show_header=True, box=None)
    table.add_column("Складова")
    table.add_column("Значення", justify="right")
    table.add_row("EmbeddingSimilarity", colorize_score(score.embedding_similarity))
    table.add_row("StructuralSimilarity", colorize_score(score.structural_similarity))
    table.add_row("ReactionSimilarity", colorize_score(score.reaction_similarity))
    table.add_row("PathLength (норм.)", colorize_score(score.path_length_score))
    table.add_row("ReactionFrequency", colorize_score(score.reaction_frequency_score))
    table.add_row("ChemicalConstraints", colorize_score(score.chemical_constraints_score))
    severity = getattr(score, "severity_score", 1.0)
    severity_note = "" if severity >= 0.999 else "  [dim](виявлено проблему з плаузибельністю кроку)[/dim]"
    table.add_row("SeverityScore (важкість)", colorize_score(severity) + severity_note)
    if getattr(score, "direct_path_bonus", 0.0):
        table.add_row(
            "DirectPathBonus",
            f"[green]+{score.direct_path_bonus * 100:.0f}%[/green] (прямий однокроковий маршрут)",
        )
    table.add_row("[bold]ПІДСУМКОВИЙ SCORE[/bold]", f"[bold]{colorize_score(score.total)}[/bold]")
    console.print(table)


def print_no_path_found() -> None:
    console.print(Panel(
        "Прямого шляху в базі не знайдено. Запускаю модуль ChemPredict, "
        "щоб спробувати добудувати граф гіпотезами...",
        style="yellow",
    ))


def print_hypotheses_summary(
    n_hypotheses: int, reachable: bool, real_path_already_existed: bool = False, ran: bool = True,
) -> None:
    # If ChemPredict was never invoked at all (should_run_predict
    # returned False because a reliable FACT/TEMPLATE path was already
    # found before ChemPredict would run -- see cli.py cmd_search / api.py
    # search), no hypothesis banner should appear on screen at all --
    # neither "0 hypotheses" nor "ChemPredict didn't run". Staying silent
    # here is deliberate: a banner in this case would just be noise.
    if not ran:
        return
    # should_run_predict (chempredict/hypothesis.py) does not run
    # ChemPredict when a real FACT/TEMPLATE path already exists (the
    # default case) -- n_hypotheses==0 in that situation is not an
    # exception but the normal, expected result; the message states this
    # directly rather than treating "0 hypothetical reactions" as just
    # another generic case.
    if real_path_already_existed and n_hypotheses == 0:
        console.print(Panel(
            "Реальний шлях у базі вже є, тому ChemPredict не запускався -- "
            "гіпотези тут не потрібні. Щоб однаково генерувати їх для "
            "порівняння, увімкніть predict.force_always_generate: true в "
            "config.yaml.",
            style="bold cyan",
        ))
    elif real_path_already_existed:
        console.print(Panel(
            f"Реальний шлях у базі вже є. Додатково для порівняння ChemPredict "
            f"згенерував {n_hypotheses} гіпотетичних реакцій.",
            style="bold cyan",
        ))
    elif reachable:
        console.print(Panel(
            f"Граф добудовано: додано {n_hypotheses} гіпотетичних реакцій, "
            f"після чого шлях знайдено.",
            style="bold green",
        ))
    else:
        # Deliberately avoids advice like "try increasing
        # max_hypothesis_hops in config.yaml": that's not actionable for
        # the user mid-session (config.yaml is a launch parameter, not
        # something to "try" interactively), and more importantly it's
        # false -- if there's no chemical connection between the
        # substances, no increase to a technical search limit will
        # create one. The message honestly states the two real possible
        # causes instead of one misleading "tip".
        console.print(Panel(
            f"Навіть після додавання {n_hypotheses} гіпотетичних реакцій шлях "
            f"знайти не вдалося. Найімовірніші причини: (1) вихідна й цільова "
            f"речовини хімічно не споріднені жодним правдоподібним ланцюгом "
            f"реакцій у межах кроків пошуку, доступних цій базі; (2) єдиний "
            f"можливий місток проходить через заборонений проміжний вузол "
            f"(голий іон або розчинник-пастка). Збільшення технічних лімітів "
            f"пошуку тут НЕ допоможе, якщо реального хімічного зв'язку між "
            f"речовинами просто немає -- перевірте правильність самого запиту.",
            style="bold red",
        ))


def print_search_summary(
    n_routes: int, elapsed: float, no_path_reason: Optional[str] = None,
) -> None:
    """One summary line after a search -- either the route count with
    elapsed time, "no routes found", or the corresponding NO_PATH message
    (chemvalidate.no_path_reason.format_no_path_reason)."""
    if no_path_reason is not None:
        console.print(f"[red]Маршрут не знайдено.[/red] {no_path_reason}")
        return

    if n_routes > 0:
        route_word = _uk_plural(n_routes, "маршрут", "маршрути", "маршрутів")
        console.print(f"[bold green]{n_routes} {route_word} знайдено за {elapsed:.1f} с[/bold green]")
    else:
        console.print("[yellow]Маршрутів не знайдено.[/yellow]")


def print_startup_banner(stats: dict) -> None:
    """Startup screen -- one info line before the menu:
        ChemPath · граф 1 580 000 речовин / 11 900 000 ребер
    The menu itself is printed by run() right after -- this function only
    renders the banner above it, it does not add menu items."""
    n_mol = stats.get("n_molecules")
    n_edges = stats.get("n_reaction_edges")
    n_mol_txt = f"{n_mol:,}".replace(",", " ") if isinstance(n_mol, int) else "?"
    n_edges_txt = f"{n_edges:,}".replace(",", " ") if isinstance(n_edges, int) else "?"
    console.print(f"[bold cyan]ChemPath[/bold cyan] · граф {n_mol_txt} речовин / {n_edges_txt} ребер")


def print_stats(stats: dict) -> None:
    table = Table(title="Статистика графа ChemPath", show_header=False)
    table.add_row("Молекул (вузлів)", str(stats.get("n_molecules")))
    table.add_row("Реакцій (ребер)", str(stats.get("n_reaction_edges")))
    table.add_row("з них гіпотез", str(stats.get("n_hypothesis_edges")))
    table.add_row("Компонент зв'язності", str(stats.get("n_weakly_connected_components")))
    console.print(table)
