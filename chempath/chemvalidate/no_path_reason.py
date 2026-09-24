"""
chemvalidate.no_path_reason
-------------------------------
format_no_path_reason() honestly explains to the user WHY a route was not
found, instead of a single generic message -- and in particular, instead
of advice like "try increasing max_hypothesis_hops in config.yaml", which
is not actionable mid-session and is simply false when there is no
chemical connection between the substances at all (see
chemviewer.console.print_hypotheses_summary).

This lives in chemvalidate rather than chemviewer (chemviewer only does
printing; api.py has no dependency on rich/console -- see
tests/test_api_facade.py test_api_module_does_not_import_rich_or_console_ui)
and rather than chemsearch (which knows nothing about repo/triage) --
chemvalidate is already the "second, honest line of explanations" next to
oracles.py (triage_route), so it's the natural home for this kind of
explanation too.

Called identically from both ends of the engine:
  - chempath.cli.ChemPathApp.cmd_search -- prints the result via console.print
  - chempath.api.ChemPathSession.search -- puts the result into
    result.warnings/result.no_path_reason (no printing)

Four honest branches, covering every case:
  (a) a node (start or end) is missing from the graph entirely -- the
      worst case: the problem isn't chemistry, it's that the substance
      simply isn't in the database as a node (isolated, no reaction at
      all).
  (b) both nodes ARE in the graph, and without the blacklist filter a path
      EXISTS, but with it none does: the only possible bridge went through
      blocked "stop nodes" (trap solvents, bare ions, CO2/NMP/... --
      chemgraph.structure_constraints.SOLVENT_BLACKLIST_SMILES) and was
      rejected.
  (c) inorganic-mode filtering: both query substances are inorganic (no
      carbon), organic intermediates are rejected by the inorganic filter
      (inorganic_intermediate_block_nodes_for_query), and there is no
      direct reaction between them in the database -- this is the branch
      that covers cases like Fe -> [O]=[Fe][O][Fe]=[O].
  (d) none of (a)/(b)/(c) applied -- ChemPredict either wasn't run for
      this query, or ran and couldn't bridge the gap -- honestly states
      which of the two, without mentioning yaml/hops parameters.
"""
from __future__ import annotations

import re
from typing import Optional, Set

# Small, deliberately limited dictionary -- only so that branch (c) reads
# as natural Ukrainian ("oxidation of iron") for the most common metals,
# rather than a latinized element symbol. Any metal not in the list falls
# back to a neutral, equally honest phrasing with no element name at all --
# the name is never guessed.
_METAL_GENITIVE = {
    "Fe": "заліза", "Cu": "міді", "Zn": "цинку", "Al": "алюмінію",
    "Ni": "нікелю", "Cr": "хрому", "Mn": "мангану", "Ag": "срібла",
    "Au": "золота", "Pb": "свинцю", "Sn": "олова", "Mg": "магнію",
    "Ca": "кальцію", "Na": "натрію", "K": "калію", "Ti": "титану",
}

_BARE_METAL_ATOM_RE = re.compile(r"^\[([A-Z][a-z]?)\]$")


def _bare_metal_symbol(smiles: Optional[str]) -> Optional[str]:
    """"[Fe]" -> "Fe"; anything more complex (a molecule with several
    atoms, a charge, an isotope, etc.) -> None -- deliberately
    conservative, to avoid guessing "metal" where there isn't one."""
    if not smiles:
        return None
    m = _BARE_METAL_ATOM_RE.match(smiles.strip())
    return m.group(1) if m else None


def format_no_path_reason(
    *,
    start_id: int,
    end_id: int,
    graph_has_start: bool,
    graph_has_end: bool,
    reachable_with_blacklist: bool,
    reachable_without_blacklist: Optional[bool] = None,
    inorganic_block: Optional[Set[int]] = None,
    run_predict: bool = False,
    n_hypotheses: int = 0,
    predict_reachable: bool = False,
    start_smiles: Optional[str] = None,
    end_smiles: Optional[str] = None,
) -> str:
    """Returns ONE honest sentence (no Rich markup -- the caller decides
    how to display/color it). Only meaningful to call when no route was
    found (reachable_with_blacklist, or the result of find_k_best_paths,
    is False)."""

    # (a) -- node missing from the graph entirely.
    if not graph_has_start or not graph_has_end:
        missing = []
        if not graph_has_start:
            missing.append("вихідна речовина")
        if not graph_has_end:
            missing.append("цільова речовина")
        return (
            f"{' і '.join(missing)} відсутня в графі бази (1.58М речовин) як вузол -- "
            f"жодної реакції з нею в базі немає взагалі, тому побудувати маршрут "
            f"неможливо в принципі."
        )

    # (c) -- inorganic-mode filtering, checked BEFORE (b): for an
    # inorganic query, "a path exists only through blacklisted nodes" is
    # almost always a junk organic bridge that this filter would have
    # rejected anyway, not a meaningful reason on its own.
    if inorganic_block:
        fe_start = _bare_metal_symbol(start_smiles)
        fe_end = _bare_metal_symbol(end_smiles)
        metal_symbol = fe_start or fe_end
        if metal_symbol and metal_symbol in _METAL_GENITIVE:
            reaction_clause = f"У базі немає реакції окиснення {_METAL_GENITIVE[metal_symbol]}."
        else:
            reaction_clause = "У базі немає прямої реакції між цими речовинами."
        return f"Обидві речовини неорганічні. Органічні проміжні відхилено. {reaction_clause}"

    # (b) -- a path exists only through blocked stop nodes.
    if reachable_without_blacklist and not reachable_with_blacklist:
        return (
            "Маршрут існує лише через заблоковані проміжні вузли (розчинники-пастки, "
            "голі іони чи CO2/NMP-подібні стоп-вузли з чорного списку) -- усі такі "
            "кандидати відхилено як хімічно недостовірні, тому надійного маршруту "
            "не залишилось."
        )

    # (d) -- ChemPredict either wasn't run for this query, or ran and
    # couldn't bridge the gap. Deliberately makes no mention of
    # config.yaml/max_hypothesis_hops -- that's a technical launch
    # parameter, not actionable advice mid-session.
    if not run_predict:
        return (
            "Гіпотези (ChemPredict) для цього запиту не запускались. Вихідна й цільова "
            "речовини, найімовірніше, хімічно не споріднені жодним правдоподібним "
            "ланцюгом реакцій у межах кроків пошуку, доступних цій базі."
        )
    if n_hypotheses == 0:
        return (
            "ChemPredict не знайшов жодної структурно правдоподібної гіпотези-містка "
            "між цими речовинами."
        )
    return (
        f"ChemPredict додав {n_hypotheses} гіпотетичних реакцій, але жодна комбінація "
        f"не з'єднала повний ланцюг до цільової речовини."
    )
