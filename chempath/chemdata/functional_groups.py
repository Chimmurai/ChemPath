"""chemdata.functional_groups: SMARTS-based counts of functional groups.

Used by ChemPredict (how many groups change in a hypothetical step, is there a
nitrogen donor or a reducing agent) and by ChemRank (what changes in a step,
protecting groups).
"""
from __future__ import annotations

from typing import Dict, Optional

from rdkit import Chem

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

PROTECTING_GROUP_SMARTS: Dict[str, str] = {
    "boc": "[NX3,OX2][CX3](=O)[OX2]C(C)(C)C",
    "cbz": "[NX3,OX2][CX3](=O)[OX2]Cc1ccccc1",
    "fmoc": "[NX3,OX2][CX3](=O)[OX2]CC1c2ccccc2-c2ccccc21",
    "acetyl": "[NX3,OX2][CX3](=O)[CH3]",
}
_PROTECTING_GROUP_COMPILED = {
    name: Chem.MolFromSmarts(smarts) for name, smarts in PROTECTING_GROUP_SMARTS.items()
}

# A metal or hydride that can remove a halogen; without one a "lost" halogen is suspicious.
DEHALOGENATION_SOURCE_SMARTS = ["[Pd]", "[Zn]", "[Mg]", "[Ni]", "[BH4-]", "[AlH4-]", "[Sn]"]
_DEHALOGENATION_SOURCE_COMPILED = [Chem.MolFromSmarts(s) for s in DEHALOGENATION_SOURCE_SMARTS]

# A known nitrogen donor (ammonia-like amine, hydrazine, hydroxylamine, nitrate, nitrile).
NITROGEN_SOURCE_SMARTS = [
    "[NX3;H2,H3]",
    "[NX3][NX3]",
    "[NX3][OX2H]",
    "[NX3+](=O)[O-]",
    "[NX1]#[CX2]",
]
_NITROGEN_SOURCE_COMPILED = [Chem.MolFromSmarts(s) for s in NITROGEN_SOURCE_SMARTS]


def _count_matches(smiles: Optional[str], patterns: Dict[str, "Chem.Mol"]) -> Dict[str, int]:
    """Number of substructure matches per named pattern; all zeros for empty or unparsable SMILES."""
    counts = {name: 0 for name in patterns}
    if not smiles:
        return counts
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return counts
    for name, pattern in patterns.items():
        if pattern is not None:
            counts[name] = len(mol.GetSubstructMatches(pattern))
    return counts


def _matches_any(smiles: Optional[str], patterns: list) -> bool:
    """True if the molecule contains at least one of the compiled patterns."""
    if not smiles:
        return False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return any(pattern is not None and mol.HasSubstructMatch(pattern) for pattern in patterns)


def functional_group_counts(smiles: Optional[str]) -> Dict[str, int]:
    """Count of each functional group (keys of FUNCTIONAL_GROUP_SMARTS) in a molecule."""
    return _count_matches(smiles, _COMPILED)


def protecting_group_counts(smiles: Optional[str]) -> Dict[str, int]:
    """Count of each protecting group (Boc, Cbz, Fmoc, acetyl) in a molecule."""
    return _count_matches(smiles, _PROTECTING_GROUP_COMPILED)


def functional_group_delta(smiles_a: Optional[str], smiles_b: Optional[str]) -> int:
    """Total change in group counts between two molecules (one group swapped for another counts 2)."""
    ca = functional_group_counts(smiles_a)
    cb = functional_group_counts(smiles_b)
    return sum(abs(ca[name] - cb.get(name, 0)) for name in ca)


def has_nitrogen_source(smiles: Optional[str]) -> bool:
    """True if the molecule can donate nitrogen (NH2/NH3, hydrazine, hydroxylamine, nitrate, nitrile)."""
    return _matches_any(smiles, _NITROGEN_SOURCE_COMPILED)


def has_dehalogenation_source(smiles: Optional[str]) -> bool:
    """True if the molecule is a metal or hydride that can remove a halogen (Pd, Zn, Mg, Ni, Sn, BH4, AlH4)."""
    return _matches_any(smiles, _DEHALOGENATION_SOURCE_COMPILED)
