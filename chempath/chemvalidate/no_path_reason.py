"""chemvalidate.no_path_reason: when no route is found, say why (one of four honest reasons)."""
from __future__ import annotations

import re
from typing import Optional, Set

# genitive case of the metal name for the message "no oxidation of <metal> in the database"
_METAL_GENITIVE = {
    "Fe": "заліза", "Cu": "міді", "Zn": "цинку", "Al": "алюмінію",
    "Ni": "нікелю", "Cr": "хрому", "Mn": "мангану", "Ag": "срібла",
    "Au": "золота", "Pb": "свинцю", "Sn": "олова", "Mg": "магнію",
    "Ca": "кальцію", "Na": "натрію", "K": "калію", "Ti": "титану",
}
_BARE_METAL_ATOM_RE = re.compile(r"^\[([A-Z][a-z]?)\]$")


def _bare_metal_symbol(smiles: Optional[str]) -> Optional[str]:
    """Element symbol if the SMILES is a single bare atom such as "[Fe]", otherwise None."""
    if not smiles:
        return None
    m = _BARE_METAL_ATOM_RE.match(smiles.strip())
    return m.group(1) if m else None


def format_no_path_reason(
    *, graph_has_start: bool, graph_has_end: bool, reachable_without_blacklist: Optional[bool],
    inorganic_block: Optional[Set[int]], n_hypotheses: int, start_smiles: str, end_smiles: str,
) -> str:
    """Why there is no route. reachable_without_blacklist: would a route exist if the stop nodes were
    allowed (None when it was not checked). Called after ChemPredict has already run."""
    if not graph_has_start or not graph_has_end:
        missing = []
        if not graph_has_start:
            missing.append("вихідна речовина")
        if not graph_has_end:
            missing.append("цільова речовина")
        return (
            f"{' і '.join(missing)} відсутня в графі бази як вузол -- жодної реакції з нею в базі "
            f"немає взагалі, тому побудувати маршрут неможливо в принципі."
        )

    if inorganic_block:
        metal_symbol = _bare_metal_symbol(start_smiles) or _bare_metal_symbol(end_smiles)
        if metal_symbol and metal_symbol in _METAL_GENITIVE:
            reaction_clause = f"У базі немає реакції окиснення {_METAL_GENITIVE[metal_symbol]}."
        else:
            reaction_clause = "У базі немає прямої реакції між цими речовинами."
        return f"Обидві речовини неорганічні. Органічні проміжні відхилено. {reaction_clause}"

    if reachable_without_blacklist:
        return (
            "Маршрут існує лише через заблоковані проміжні вузли (розчинники-пастки, голі іони чи "
            "CO2/NMP-подібні стоп-вузли з чорного списку) -- усі такі кандидати відхилено як хімічно "
            "недостовірні, тому надійного маршруту не залишилось."
        )

    if n_hypotheses == 0:
        return "ChemPredict не знайшов жодної структурно правдоподібної гіпотези-містка між цими речовинами."
    return (
        f"ChemPredict додав {n_hypotheses} гіпотетичних реакцій, але жодна комбінація "
        f"не з'єднала повний ланцюг до цільової речовини."
    )
