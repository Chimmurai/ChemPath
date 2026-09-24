"""
chemdata.functional_groups
-------------------------------
Lightweight SMARTS-based detector for common functional groups. Used to:

  - flag a hypothesis step where too many functional groups appear or
    disappear at once -- a real one-step transformation almost always
    changes only 1-2 functional groups, not many simultaneously;
  - check that a step introducing a new nitrogen atom is backed by a
    known nitrogen-donor reagent (NH2OH, HNO3, NH3, N2H4, etc.) rather
    than the nitrogen simply appearing "from nowhere".

Not intended to be a complete or rigorous classifier of organic
chemistry (that would be a much larger undertaking) -- just enough to
catch the most obvious cases."""
from __future__ import annotations

from typing import Dict, Optional

from rdkit import Chem

# Intentionally not exhaustive -- covers the functional groups that come up
# most often in route validation (amides, esters, oximes, nitro/hydrazine
# derivatives, etc.), not all of organic chemistry.
FUNCTIONAL_GROUP_SMARTS: Dict[str, str] = {
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "amide": "[CX3](=[OX1])[NX3]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "alcohol": "[OX2H][CX4]",
    "phenol": "[OX2H][c]",
    "ether": "[OD2;!$([OX2][CX3]=[OX1]);!$([OX2][CX3]=[NX1,NX2,NX3])]([#6])[#6]",
    "primary_amine": "[NX3;H2][#6]",
    "secondary_amine": "[NX3;H1]([#6])[#6]",
    "tertiary_amine": "[NX3]([#6])([#6])[#6]",
    "nitro": "[NX3](=O)=O",
    "nitrile": "[NX1]#[CX2]",
    "halide": "[F,Cl,Br,I]",
    "sulfonic_acid": "[SX4](=O)(=O)[OX2H]",
    "hydrazine": "[NX3][NX3]",
    "hydroxylamine": "[NX3][OX2H]",
    "oxime": "[CX3]=[NX2][OX2H]",
    "nitrate_ester": "[OX2][NX3](=O)=O",
    "carbamate": "[NX3][CX3](=O)[OX2]",
}

_COMPILED = {name: Chem.MolFromSmarts(smarts) for name, smarts in FUNCTIONAL_GROUP_SMARTS.items()}

# Protecting groups add well-documented, predictable mass (Boc ~+100 g/mol,
# Cbz ~+134, Fmoc ~+222, Ac ~+42) and shouldn't be penalized as harshly as an
# arbitrary mass/carbon jump -- protection/deprotection of an amine or
# alcohol is one of the most common single-step reactions in preparative
# chemistry. The patterns look for each group's characteristic tail (t-Bu
# carbamate/carbonate, benzyl carbamate, fluorenyl carbamate, acetyl
# ester/amide) rather than trying to be an exhaustive classifier of every
# possible protecting group.
PROTECTING_GROUP_SMARTS: Dict[str, str] = {
    "boc": "[NX3,OX2][CX3](=O)[OX2]C(C)(C)C",
    "cbz": "[NX3,OX2][CX3](=O)[OX2]Cc1ccccc1",
    "fmoc": "[NX3,OX2][CX3](=O)[OX2]CC1c2ccccc2-c2ccccc21",
    "acetyl": "[NX3,OX2][CX3](=O)[CH3]",
}
_PROTECTING_GROUP_COMPILED = {
    name: Chem.MolFromSmarts(smarts) for name, smarts in PROTECTING_GROUP_SMARTS.items()
}
# Орієнтовна маса, яку типово додає/забирає кожна захисна група (г/моль) --
# використовується лише як груба оцінка "чи пояснює захисна група цей
# стрибок маси", не для точного балансу.
PROTECTING_GROUP_APPROX_MASS = {
    "boc": 100.0,
    "cbz": 134.0,
    "fmoc": 222.0,
    "acetyl": 42.0,
}

# Reagents that are known sources of halogen reduction/removal -- if a
# hypothesis step removes a halogen from a molecule without any of these
# among the accompanying reagents/products, the halogen most likely was not
# chemically removed at all; the product was probably just copied from an
# analogous reaction by mistake.
DEHALOGENATION_SOURCE_SMARTS = [
    "[Pd]",                # гідрогеноліз (H2/Pd-C)
    "[Zn]",                # цинк (напр. Zn/AcOH)
    "[Mg]",                # магній (напр. Гриньяр з подальшим протонуванням)
    "[Ni]",                # Ренєй-нікель
    "[BH4-]",               # NaBH4/LiBH4
    "[AlH4-]",              # LiAlH4
    "[Sn]",                 # олово (радикальне дегалогенування)
]
_DEHALOGENATION_SOURCE_COMPILED = [Chem.MolFromSmarts(s) for s in DEHALOGENATION_SOURCE_SMARTS]


def protecting_group_counts(smiles: Optional[str]) -> Dict[str, int]:
    """Кількість збігів кожного патерну захисної групи (0, якщо немає або
    SMILES невалідний)."""
    counts = {name: 0 for name in PROTECTING_GROUP_SMARTS}
    if not smiles:
        return counts
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return counts
    for name, pattern in _PROTECTING_GROUP_COMPILED.items():
        if pattern is not None:
            counts[name] = len(mol.GetSubstructMatches(pattern))
    return counts


def has_dehalogenation_source(smiles: Optional[str]) -> bool:
    """Чи відповідає молекула одному з відомих реагентів-джерел
    відновлення/зняття галогену (Pd, Zn, Mg, Ni, гідридні відновники)."""
    if not smiles:
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return any(
        pattern is not None and mol.HasSubstructMatch(pattern)
        for pattern in _DEHALOGENATION_SOURCE_COMPILED
    )

# Nitrogen-donor reagents -- if a step introduces a new nitrogen atom into
# the scaffold, one of the co-reagents should match one of these patterns;
# otherwise the nitrogen appeared "from nowhere" (a typical sign of a
# product mistakenly copied from an analogous reaction).
NITROGEN_SOURCE_SMARTS = [
    "[NX3;H2,H3]",   # аміак (NH3) / первинний амін-подібний донор
    "[NX3][NX3]",    # гідразин (N2H4 і похідні)
    "[NX3][OX2H]",   # гідроксиламін (NH2OH)
    "[NX3+](=O)[O-]",  # нітратна/нітритна кислота (джерело NO2/NO3)
    "[NX1]#[CX2]",   # ціанід/нітрил як джерело азоту (напр. синтез Штрекера)
]
_NITROGEN_SOURCE_COMPILED = [Chem.MolFromSmarts(s) for s in NITROGEN_SOURCE_SMARTS]


def functional_group_counts(smiles: Optional[str]) -> Dict[str, int]:
    """Кількість збігів кожного паттерну у молекулі (0, якщо немає або
    SMILES невалідний)."""
    counts = {name: 0 for name in FUNCTIONAL_GROUP_SMARTS}
    if not smiles:
        return counts
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return counts
    for name, pattern in _COMPILED.items():
        if pattern is not None:
            counts[name] = len(mol.GetSubstructMatches(pattern))
    return counts


def functional_group_delta(smiles_a: Optional[str], smiles_b: Optional[str]) -> int:
    """Сумарна кількість функціональних груп, чия кількість ЗМІНИЛАСЬ між
    молекулою A і молекулою B (сума модулів різниць по всіх патернах) --
    проксі для "скільки функціональних груп змінилось за цей крок".
    Якщо ця сума > 2, крок підозріло змінює забагато відразу для
    однієї реалістичної реакції."""
    ca = functional_group_counts(smiles_a)
    cb = functional_group_counts(smiles_b)
    return sum(abs(ca[name] - cb.get(name, 0)) for name in ca)


def has_nitrogen_source(smiles: Optional[str]) -> bool:
    """Чи відповідає молекула одному з відомих азотодонорних
    реагентів (NH3-подібний амін, гідразин, гідроксиламін, нітрат/
    нітрит, нітрил-як-джерело-азоту)."""
    if not smiles:
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return any(
        pattern is not None and mol.HasSubstructMatch(pattern)
        for pattern in _NITROGEN_SOURCE_COMPILED
    )
