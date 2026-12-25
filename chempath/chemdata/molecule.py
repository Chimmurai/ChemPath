"""chemdata.molecule: a molecule record and the InChIKey of a SMILES string.

The InChIKey is the identity of a molecule in the database, so a user query
(SMILES) is first turned into a key and then looked up.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


@dataclass(slots=True)
class Molecule:
    """A molecule as stored in the database: canonical SMILES, InChIKey, formula and molar mass.

    `name` is always empty in the current database, so molecules are looked up by SMILES only.
    """

    smiles: str
    inchikey: str
    formula: str
    mol_weight: float
    name: Optional[str] = None


def _strip_atom_map(smiles: str) -> str:
    """Canonical SMILES without atom-map numbers; used when the plain parse fails."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            raise ValueError(f"Не вдалося розпарсити SMILES: {smiles!r}")
    for atom in mol.GetAtoms():
        if atom.HasProp("molAtomMapNumber"):
            atom.ClearProp("molAtomMapNumber")
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    return Chem.MolToSmiles(mol, canonical=True)


def inchikey_from_smiles(raw_smiles: str) -> Optional[str]:
    """InChIKey of a SMILES string, or None if RDKit cannot parse it."""
    raw_smiles = raw_smiles.strip()
    if not raw_smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(raw_smiles)
        if mol is None:
            mol = Chem.MolFromSmiles(_strip_atom_map(raw_smiles))
            if mol is None:
                return None
        else:
            for atom in mol.GetAtoms():
                if atom.HasProp("molAtomMapNumber"):
                    atom.ClearProp("molAtomMapNumber")
        if mol.GetNumAtoms() == 0:
            return None
        inchi = Chem.MolToInchi(mol, logLevel=None)
        return (Chem.InchiToInchiKey(inchi) if inchi else None) or None
    except Exception:
        return None
