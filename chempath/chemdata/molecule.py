"""
chemdata.molecule
------------------
Єдина точка нормалізації речовин у ChemPath.

Будь-яка речовина, що потрапляє в систему (з ORD, USPTO, ручного вводу
користувача), проходить через normalize_smiles(), щоб різні написання
одного й того ж SMILES (наприклад, "CCO" і "OCC") гарантовано отримали
той самий канонічний ідентифікатор.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


class InvalidMoleculeError(ValueError):
    """Піднімається, коли SMILES не вдалося розпарсити RDKit-ом."""


@dataclass(slots=True)
class Molecule:
    """slots=True instead of a plain dataclass: a plain dataclass keeps
    its attributes in each instance's __dict__, which costs extra memory
    per object; __slots__ removes that __dict__ entirely, storing each
    field in a fixed-size slot instead. This matters here because the
    database-building tools (not part of this repository -- see
    requirements.txt) construct Molecule objects by the millions during
    import, even if each one is short-lived. Purely a memory/speed
    optimization, with no behavioral change: no code in this repository
    relies on dynamically adding attributes to Molecule beyond the
    declared fields (the "extra" dict exists specifically for arbitrary
    additional properties)."""
    smiles: str                 # канонічний SMILES (без atom-map)
    inchikey: str                # унікальний ідентифікатор (InChIKey)
    formula: str                  # брутто-формула, напр. C2H6O
    mol_weight: float             # молекулярна маса
    name: Optional[str] = None    # людська назва, якщо відома
    source: Optional[str] = None  # звідки взята речовина (uspto/ord/manual)
    extra: dict = field(default_factory=dict)  # довільні додаткові властивості


def strip_atom_map(smiles: str) -> str:
    """Прибирає atom-mapping числа виду [CH3:1] -> [CH3], які часто зустрічаються
    в USPTO-стилі даних, і повертає канонічний SMILES без них."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Спробуємо явно прибрати мапінг регулярним підходом через RDKit API
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            raise InvalidMoleculeError(f"Не вдалося розпарсити SMILES: {smiles!r}")
    for atom in mol.GetAtoms():
        if atom.HasProp("molAtomMapNumber"):
            atom.ClearProp("molAtomMapNumber")
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    return Chem.MolToSmiles(mol, canonical=True)


def normalize_smiles(raw_smiles: str, name: Optional[str] = None,
                      source: Optional[str] = None) -> Molecule:
    """Головна функція нормалізації. Приймає "сирий" SMILES (можливо з
    atom-map, різними написаннями) і повертає структурований об'єкт Molecule
    з канонічним SMILES, InChIKey, формулою та масою.
    """
    raw_smiles = raw_smiles.strip()
    if not raw_smiles:
        raise InvalidMoleculeError("Порожній SMILES")

    mol = Chem.MolFromSmiles(raw_smiles)
    if mol is None:
        # можливо, це atom-mapped SMILES з нестандартним записом -> пробуємо очистити
        canonical = strip_atom_map(raw_smiles)
        mol = Chem.MolFromSmiles(canonical)
        if mol is None:
            raise InvalidMoleculeError(f"Не вдалося розпарсити SMILES: {raw_smiles!r}")
    else:
        # прибираємо atom-map, якщо він є, навіть якщо парситься одразу
        has_map = any(atom.HasProp("molAtomMapNumber") for atom in mol.GetAtoms())
        if has_map:
            for atom in mol.GetAtoms():
                if atom.HasProp("molAtomMapNumber"):
                    atom.ClearProp("molAtomMapNumber")

    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    inchikey = None
    if mol.GetNumAtoms() > 0:
        try:
            inchi = Chem.MolToInchi(mol, logLevel=None)
            if inchi:
                inchikey = Chem.InchiToInchiKey(inchi)
        except Exception:
            inchikey = None

    if not inchikey:
        # RDKit іноді не може побудувати InChI (складні органометалічні
        # каталізатори -- Pd/Cu/Ni-комплекси, незвичайна валентність,
        # роз'єднані фрагменти з зарядами тощо -- усе це реально трапляється
        # у промислових патентних даних, напр. Lowe USPTO). Не даємо такій
        # молекулі "тихо" потрапити в базу з порожнім/None InChIKey (це
        # порушує NOT NULL UNIQUE і рано чи пізно валить весь імпорт на
        # мільйонах рядків) -- явно позначаємо її невалідною, весь виклик
        # try_normalize_smiles() коректно пропустить таку молекулу/реакцію.
        raise InvalidMoleculeError(
            f"RDKit не зміг побудувати InChIKey для {raw_smiles!r} "
            f"(канонічний SMILES: {canonical_smiles!r})"
        )

    formula = rdMolDescriptors.CalcMolFormula(mol)
    mol_weight = float(Descriptors.MolWt(mol))

    return Molecule(
        smiles=canonical_smiles,
        inchikey=inchikey,
        formula=formula,
        mol_weight=mol_weight,
        name=name,
        source=source,
    )


def try_normalize_smiles(raw_smiles: str, name: Optional[str] = None,
                          source: Optional[str] = None) -> Optional[Molecule]:
    """Те саме, що normalize_smiles, але не кидає виняток -- повертає None
    для "поганих" молекул. Зручно для масового імпорту, де частина записів
    завідомо буде битою."""
    try:
        return normalize_smiles(raw_smiles, name=name, source=source)
    except InvalidMoleculeError:
        return None
    except Exception:
        return None
