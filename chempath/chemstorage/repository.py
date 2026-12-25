"""chemstorage.repository: read-only access to the SQLite database of molecules and reactions.

The database is opened read-only and "immutable": this version never writes to it, and SQLite does
not create any side files (-wal, -shm) next to it, so the data folder may even be write-protected.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from chempath.chemdata.molecule import inchikey_from_smiles

# Tables and columns the code reads (checked by check_install.py and at start-up).
REQUIRED_SCHEMA = {
    "molecules": ("id", "smiles", "inchikey", "formula", "mol_weight", "name"),
    "reactions": (
        "id", "source", "source_id", "reaction_type", "conditions_json", "mass_balance_score",
        "is_hypothesis", "hypothesis_confidence", "frequency",
    ),
    "reaction_reactants": ("reaction_id", "molecule_id", "position"),
    "reaction_products": ("reaction_id", "molecule_id", "position"),
}

_MOLECULE_COLUMNS = ", ".join(REQUIRED_SCHEMA["molecules"])
_REACTION_COLUMNS = ", ".join(REQUIRED_SCHEMA["reactions"])
_REACTION_COLUMNS_R = ", ".join("r." + c for c in REQUIRED_SCHEMA["reactions"])


def open_database(db_path: str | Path) -> sqlite3.Connection:
    """Opens the database read-only; a missing file is an error, never an empty database."""
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"Файл бази не знайдено: {db_path}")
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def schema_problems(conn: sqlite3.Connection) -> List[str]:
    """Names of the required tables/columns that are absent from the database."""
    problems = []
    for table, columns in REQUIRED_SCHEMA.items():
        present = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        if not present:
            problems.append(f"немає таблиці {table}")
            continue
        absent = [c for c in columns if c not in present]
        if absent:
            problems.append(f"у таблиці {table} немає стовпців: {', '.join(absent)}")
    return problems


@dataclass(slots=True)
class StoredMolecule:
    """A row of the `molecules` table."""

    id: int
    smiles: str
    inchikey: str
    formula: str
    mol_weight: float
    name: Optional[str]


@dataclass(slots=True)
class StoredReaction:
    """A row of the `reactions` table with the ids of its reactants and products (in database order)."""

    id: int
    source: Optional[str]
    source_id: Optional[str]
    reaction_type: str
    conditions: dict
    mass_balance_score: Optional[float]
    is_hypothesis: bool
    hypothesis_confidence: Optional[float]
    frequency: int
    reactant_ids: List[int]
    product_ids: List[int]


class ChemRepository:
    """Read-only queries over an open database connection (see open_database)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    # --- molecules ---------------------------------------------------------
    def get_molecule_by_smiles(self, smiles: str) -> Optional[StoredMolecule]:
        """Finds a molecule through the InChIKey of the given SMILES; None if unparsable or not in the database."""
        key = inchikey_from_smiles(smiles)
        if key is None:
            return None
        row = self.conn.execute(
            f"SELECT {_MOLECULE_COLUMNS} FROM molecules WHERE inchikey = ?", (key,)
        ).fetchone()
        return self._molecule(row) if row else None

    def get_molecule_by_id(self, molecule_id: int) -> Optional[StoredMolecule]:
        """The molecule with this database id, or None."""
        row = self.conn.execute(
            f"SELECT {_MOLECULE_COLUMNS} FROM molecules WHERE id = ?", (molecule_id,)
        ).fetchone()
        return self._molecule(row) if row else None

    def count_molecules(self) -> int:
        """Number of rows in `molecules`."""
        return self.conn.execute("SELECT COUNT(*) AS c FROM molecules").fetchone()["c"]

    @staticmethod
    def _molecule(row: sqlite3.Row) -> StoredMolecule:
        """`molecules` row -> StoredMolecule."""
        return StoredMolecule(
            id=row["id"], smiles=row["smiles"], inchikey=row["inchikey"], formula=row["formula"],
            mol_weight=row["mol_weight"], name=row["name"],
        )

    # --- reactions ---------------------------------------------------------
    def get_reaction(self, reaction_id: int) -> Optional[StoredReaction]:
        """The reaction with this database id, or None."""
        row = self.conn.execute(
            f"SELECT {_REACTION_COLUMNS} FROM reactions WHERE id = ?", (reaction_id,)
        ).fetchone()
        return self._reaction(row) if row else None

    def reactions_producing(self, molecule_id: int) -> List[StoredReaction]:
        """All reactions that have this molecule among their products."""
        rows = self.conn.execute(
            f"""SELECT {_REACTION_COLUMNS_R} FROM reactions r
                JOIN reaction_products rp ON rp.reaction_id = r.id
                WHERE rp.molecule_id = ?""",
            (molecule_id,),
        ).fetchall()
        return [self._reaction(r) for r in rows]

    def reactions_consuming(self, molecule_id: int) -> List[StoredReaction]:
        """All reactions that have this molecule among their reactants."""
        rows = self.conn.execute(
            f"""SELECT {_REACTION_COLUMNS_R} FROM reactions r
                JOIN reaction_reactants rr ON rr.reaction_id = r.id
                WHERE rr.molecule_id = ?""",
            (molecule_id,),
        ).fetchall()
        return [self._reaction(r) for r in rows]

    def count_reactions_consuming(self, molecule_id: int) -> int:
        """In how many reactions the molecule is a reactant (used by the "info" menu item)."""
        return self.conn.execute(
            "SELECT COUNT(*) AS c FROM reaction_reactants WHERE molecule_id = ?", (molecule_id,)).fetchone()["c"]

    def count_reactions_producing(self, molecule_id: int) -> int:
        """In how many reactions the molecule is a product (used by the "info" menu item)."""
        return self.conn.execute(
            "SELECT COUNT(*) AS c FROM reaction_products WHERE molecule_id = ?", (molecule_id,)).fetchone()["c"]

    def count_reactions(self) -> int:
        """Number of rows in `reactions`."""
        return self.conn.execute("SELECT COUNT(*) AS c FROM reactions").fetchone()["c"]

    def _reaction(self, row: sqlite3.Row) -> StoredReaction:
        """Builds a StoredReaction from a `reactions` row, reading its reactant and product ids ordered by position."""
        def members(table: str) -> List[int]:
            return [
                r["molecule_id"] for r in self.conn.execute(
                    f"SELECT molecule_id FROM {table} WHERE reaction_id = ? ORDER BY position", (row["id"],)
                ).fetchall()
            ]

        return StoredReaction(
            id=row["id"], source=row["source"], source_id=row["source_id"],
            reaction_type=row["reaction_type"], conditions=json.loads(row["conditions_json"] or "{}"),
            mass_balance_score=row["mass_balance_score"], is_hypothesis=bool(row["is_hypothesis"]),
            hypothesis_confidence=row["hypothesis_confidence"], frequency=row["frequency"],
            reactant_ids=members("reaction_reactants"), product_ids=members("reaction_products"),
        )
