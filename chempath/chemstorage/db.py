"""
chemstorage.db
----------------
Initializes the single ChemPath SQLite database.

Schema:
    molecules(id, smiles, inchikey UNIQUE, formula, mol_weight, name, source,
              pubchem_cid, cas_number, iupac_name, ghs_hazards, enriched_at)
    reactions(id, source, source_id, reaction_type, raw_smiles, conditions_json,
              mass_balance_score, is_hypothesis, hypothesis_confidence)
    reaction_reactants(reaction_id, molecule_id, position)
    reaction_products(reaction_id, molecule_id, position)

reaction_reactants / reaction_products are many-to-many link tables, since a
reaction can have several reactants and several products.

The pubchem_cid/cas_number/iupac_name/ghs_hazards columns hold optional
reference data (PubChem CID, CAS number, IUPAC name, GHS hazard codes) --
this repository's search app doesn't fetch or display them, so the
columns are simply left NULL; they only exist so a database file built
with the fuller tooling this repo doesn't ship still loads correctly.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS molecules (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    smiles        TEXT NOT NULL,
    inchikey      TEXT NOT NULL UNIQUE,
    formula       TEXT,
    mol_weight    REAL,
    name          TEXT,
    source        TEXT
);
CREATE INDEX IF NOT EXISTS idx_molecules_inchikey ON molecules(inchikey);
CREATE INDEX IF NOT EXISTS idx_molecules_smiles ON molecules(smiles);

CREATE TABLE IF NOT EXISTS reactions (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    source                 TEXT,
    source_id              TEXT,
    reaction_type          TEXT,
    raw_smiles             TEXT,
    conditions_json        TEXT,
    mass_balance_score     REAL,
    is_hypothesis          INTEGER NOT NULL DEFAULT 0,
    hypothesis_confidence  REAL,
    frequency              INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_reactions_type ON reactions(reaction_type);

CREATE TABLE IF NOT EXISTS reaction_reactants (
    reaction_id  INTEGER NOT NULL REFERENCES reactions(id) ON DELETE CASCADE,
    molecule_id  INTEGER NOT NULL REFERENCES molecules(id) ON DELETE CASCADE,
    position     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (reaction_id, molecule_id, position)
);
CREATE INDEX IF NOT EXISTS idx_rr_molecule ON reaction_reactants(molecule_id);
CREATE INDEX IF NOT EXISTS idx_rr_reaction ON reaction_reactants(reaction_id);

CREATE TABLE IF NOT EXISTS reaction_products (
    reaction_id  INTEGER NOT NULL REFERENCES reactions(id) ON DELETE CASCADE,
    molecule_id  INTEGER NOT NULL REFERENCES molecules(id) ON DELETE CASCADE,
    position     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (reaction_id, molecule_id, position)
);
CREATE INDEX IF NOT EXISTS idx_rp_molecule ON reaction_products(molecule_id);
CREATE INDEX IF NOT EXISTS idx_rp_reaction ON reaction_products(reaction_id);
"""

# Columns added via ALTER TABLE (so databases built by older versions of
# ChemPath keep working). SQLite has no "ADD COLUMN IF NOT EXISTS", so
# existence is checked manually in _migrate().
MOLECULE_ENRICHMENT_COLUMNS = {
    "pubchem_cid": "INTEGER",
    "cas_number": "TEXT",
    "iupac_name": "TEXT",
    "ghs_hazards": "TEXT",
    "enriched_at": "TEXT",
}


def _migrate(conn: sqlite3.Connection) -> None:
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(molecules)").fetchall()}
    for col, col_type in MOLECULE_ENRICHMENT_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE molecules ADD COLUMN {col} {col_type}")
    conn.commit()


def get_connection(db_path: str | Path, fast_bulk_mode: bool = False) -> sqlite3.Connection:
    """fast_bulk_mode=True enables settings that give a large speedup on
    bulk imports (hundreds of thousands to millions of INSERTs):
      * WAL -- readers don't block the writer, fewer fsyncs
      * synchronous=NORMAL -- fsync only at WAL checkpoints, not on every commit
      * temp_store=MEMORY, large page cache -- less disk I/O
    This weakens durability guarantees somewhat in the event of a power/OS
    failure (not a crash of the program itself) -- an acceptable trade-off
    for a one-time build of the database from raw files, which can always
    be regenerated."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    if fast_bulk_mode:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -262144;")  # ~256 MB page cache
        conn.execute("PRAGMA mmap_size = 4294967296;")  # up to 4 GB mmap, if the OS allows
    return conn


def init_db(db_path: str | Path, fast_bulk_mode: bool = False) -> sqlite3.Connection:
    conn = get_connection(db_path, fast_bulk_mode=fast_bulk_mode)
    conn.executescript(SCHEMA)
    conn.commit()
    _migrate(conn)
    return conn


def reset_db(db_path: str | Path, fast_bulk_mode: bool = False) -> sqlite3.Connection:
    """Completely wipes the database (useful for tests and rebuilding from scratch)."""
    db_path = Path(db_path)
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        side_file = Path(str(db_path) + suffix)
        if side_file.exists():
            side_file.unlink()
    return init_db(db_path, fast_bulk_mode=fast_bulk_mode)
