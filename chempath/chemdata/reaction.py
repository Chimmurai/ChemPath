"""chemdata.reaction: the reaction record used by hypotheses and its mass-balance score."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from chempath.chemdata.molecule import Molecule

# reaction_type stored in the database for combustion / pyrolysis (see scoring: a red flag inside a longer route)
COMBUSTION_REACTION_TYPE = "згоряння/піроліз"


@dataclass(slots=True)
class Reaction:
    """One reaction step: reactant and product molecules plus the reaction_type label from the database."""

    reactants: List[Molecule]
    products: List[Molecule]
    reaction_type: str


def mass_balance_score(reaction: Reaction) -> float:
    """Mass-balance score in [0, 1]: 1.0 for equal masses, 0.7 at a 20 % mismatch, falling towards 0 beyond it."""
    if not reaction.reactants or not reaction.products:
        return 0.0
    react_mass = sum(m.mol_weight for m in reaction.reactants)
    prod_mass = sum(m.mol_weight for m in reaction.products)
    if react_mass <= 0:
        return 0.0
    diff = abs(react_mass - prod_mass)
    tolerance = 0.20 * react_mass
    if diff <= tolerance:
        return 1.0 - (diff / tolerance) * 0.3
    overflow = (diff - tolerance) / react_mass
    return max(0.0, 0.7 * (1.0 / (1.0 + overflow * 5)))
