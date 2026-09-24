"""
chemstorage.repository
------------------------
Data access layer: all of ChemPath's SQL queries live here, so other
modules (chemgraph, chemsearch, ...) never write raw SQL themselves.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from chempath.chemdata.molecule import Molecule
from chempath.chemdata.reaction import Reaction


@dataclass(slots=True)
class StoredMolecule:
    """slots=True is a memory optimization: graph_builder.build_graph
    (via repo.all_molecules()/all_reactions()) materializes ALL
    StoredMolecule/StoredReaction rows into a single Python list at once
    (on a full dataset, millions of molecules and edges) before building
    the graph. __slots__ removes the per-instance __dict__, storing each
    field in a fixed-size slot instead -- less memory per object than a
    plain dataclass with the same fields, with no change in behavior
    (attribute access is a direct slot lookup rather than a dict lookup,
    if anything slightly faster). No code in the repository relies on
    dynamically assigning attributes outside the declared fields."""
    id: int
    smiles: str
    inchikey: str
    formula: str
    mol_weight: float
    name: Optional[str]
    source: Optional[str]
    pubchem_cid: Optional[int] = None
    cas_number: Optional[str] = None
    iupac_name: Optional[str] = None
    ghs_hazards: Optional[str] = None
    enriched_at: Optional[str] = None


@dataclass(slots=True)
class StoredReaction:
    """slots=True -- see the StoredMolecule docstring above."""
    id: int
    source: Optional[str]
    source_id: Optional[str]
    reaction_type: str
    raw_smiles: Optional[str]
    conditions: dict
    mass_balance_score: Optional[float]
    is_hypothesis: bool
    hypothesis_confidence: Optional[float]
    frequency: int
    reactant_ids: List[int]
    product_ids: List[int]


class ChemRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        # Optional in-memory caches for bulk import. Without them,
        # upsert_molecule and _find_duplicate_reaction each issue a SQL
        # query (a SELECT with a GROUP BY/HAVING subquery for dedup
        # checks) PER molecule/reaction -- on millions of rows the
        # bottleneck isn't disk (WAL+synchronous=NORMAL are already on)
        # but the Python <-> SQLite round-trip overhead across hundreds
        # of millions of individual queries. warm_bulk_caches() turns on
        # these caches (an O(1) dict lookup instead of a SQL query);
        # ordinary interactive work (persist_to_db=True for a single
        # hypothesis) doesn't need them and keeps working as before.
        self._mol_cache: Optional[Dict[str, int]] = None
        self._reaction_sig_cache: Optional[Dict[Tuple[FrozenSet[int], FrozenSet[int]], int]] = None

    def warm_bulk_caches(self) -> None:
        """Populates the in-memory caches from the current state of the
        database -- call ONCE before a long bulk_import (this function
        itself is one heavier but single pass over the database, instead
        of millions of small queries)."""
        self._mol_cache = {
            row["inchikey"]: row["id"]
            for row in self.conn.execute("SELECT inchikey, id FROM molecules")
        }

        sig_cache: Dict[Tuple[FrozenSet[int], FrozenSet[int]], int] = {}
        reactants_by_rxn: Dict[int, set] = {}
        for row in self.conn.execute("SELECT reaction_id, molecule_id FROM reaction_reactants"):
            reactants_by_rxn.setdefault(row["reaction_id"], set()).add(row["molecule_id"])
        products_by_rxn: Dict[int, set] = {}
        for row in self.conn.execute("SELECT reaction_id, molecule_id FROM reaction_products"):
            products_by_rxn.setdefault(row["reaction_id"], set()).add(row["molecule_id"])
        for rxn_id, r_ids in reactants_by_rxn.items():
            p_ids = products_by_rxn.get(rxn_id)
            if p_ids:
                sig_cache[(frozenset(r_ids), frozenset(p_ids))] = rxn_id
        self._reaction_sig_cache = sig_cache

    def drop_bulk_caches(self) -> None:
        """Frees the memory used by the caches (several hundred MB on
        millions of molecules/reactions) -- call after bulk_import
        finishes."""
        self._mol_cache = None
        self._reaction_sig_cache = None

    # ------------------------------------------------------------------
    # Molecules
    # ------------------------------------------------------------------
    def upsert_molecule(self, mol: Molecule) -> int:
        """Inserts the molecule if it doesn't already exist (by InChIKey),
        otherwise returns the id of the existing row. This is the
        database-level "normalization" step -- InChIKey ensures the same
        substance from different sources isn't duplicated.

        If warm_bulk_caches() has been called, the "does this molecule
        already exist" check is an O(1) in-memory dict lookup instead of
        a SQL SELECT."""
        if self._mol_cache is not None:
            existing_id = self._mol_cache.get(mol.inchikey)
            if existing_id is not None:
                return existing_id
            cur = self.conn.execute(
                """INSERT INTO molecules (smiles, inchikey, formula, mol_weight, name, source)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (mol.smiles, mol.inchikey, mol.formula, mol.mol_weight, mol.name, mol.source),
            )
            new_id = cur.lastrowid
            self._mol_cache[mol.inchikey] = new_id
            return new_id

        cur = self.conn.execute(
            "SELECT id FROM molecules WHERE inchikey = ?", (mol.inchikey,)
        )
        row = cur.fetchone()
        if row is not None:
            return row["id"]

        cur = self.conn.execute(
            """INSERT INTO molecules (smiles, inchikey, formula, mol_weight, name, source)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (mol.smiles, mol.inchikey, mol.formula, mol.mol_weight, mol.name, mol.source),
        )
        return cur.lastrowid

    def get_molecule_by_smiles(self, smiles: str) -> Optional[StoredMolecule]:
        from chempath.chemdata.molecule import try_normalize_smiles

        norm = try_normalize_smiles(smiles)
        if norm is None:
            return None
        cur = self.conn.execute(
            "SELECT * FROM molecules WHERE inchikey = ?", (norm.inchikey,)
        )
        row = cur.fetchone()
        return self._row_to_molecule(row) if row else None

    def get_molecule_by_id(self, molecule_id: int) -> Optional[StoredMolecule]:
        cur = self.conn.execute("SELECT * FROM molecules WHERE id = ?", (molecule_id,))
        row = cur.fetchone()
        return self._row_to_molecule(row) if row else None

    def search_molecules_by_name(self, query: str, limit: int = 20) -> List[StoredMolecule]:
        cur = self.conn.execute(
            "SELECT * FROM molecules WHERE name LIKE ? LIMIT ?",
            (f"%{query}%", limit),
        )
        return [self._row_to_molecule(r) for r in cur.fetchall()]

    def all_molecules(self) -> List[StoredMolecule]:
        cur = self.conn.execute("SELECT * FROM molecules")
        return [self._row_to_molecule(r) for r in cur.fetchall()]

    def all_molecule_ids(self) -> List[int]:
        """Lighter than all_molecules() -- loads only ids, without
        pulling SMILES/formulas/weights into memory. For auditing/
        sampling over millions of rows (chemdata.integrity_audit) there's
        no reason to hold every StoredMolecule at once when only ids are
        needed for random sampling."""
        cur = self.conn.execute("SELECT id FROM molecules")
        return [row["id"] for row in cur.fetchall()]

    def count_molecules(self) -> int:
        return self.conn.execute("SELECT COUNT(*) AS c FROM molecules").fetchone()["c"]

    @staticmethod
    def _row_to_molecule(row: sqlite3.Row) -> StoredMolecule:
        keys = row.keys()
        return StoredMolecule(
            id=row["id"], smiles=row["smiles"], inchikey=row["inchikey"],
            formula=row["formula"], mol_weight=row["mol_weight"],
            name=row["name"], source=row["source"],
            pubchem_cid=row["pubchem_cid"] if "pubchem_cid" in keys else None,
            cas_number=row["cas_number"] if "cas_number" in keys else None,
            iupac_name=row["iupac_name"] if "iupac_name" in keys else None,
            ghs_hazards=row["ghs_hazards"] if "ghs_hazards" in keys else None,
            enriched_at=row["enriched_at"] if "enriched_at" in keys else None,
        )

    # ------------------------------------------------------------------
    # Reactions
    # ------------------------------------------------------------------
    def add_reaction(self, reaction: Reaction, is_hypothesis: bool = False,
                      hypothesis_confidence: Optional[float] = None) -> int:
        from chempath.chemdata.reaction import mass_balance_score

        reactant_ids = [self.upsert_molecule(m) for m in reaction.reactants]
        product_ids = [self.upsert_molecule(m) for m in reaction.products]

        # Avoid exact reaction duplicates (the same set of reactants+products).
        existing_id = self._find_duplicate_reaction(reactant_ids, product_ids)
        if existing_id is not None:
            self.conn.execute(
                "UPDATE reactions SET frequency = frequency + 1 WHERE id = ?",
                (existing_id,),
            )
            return existing_id

        score = mass_balance_score(reaction)
        cur = self.conn.execute(
            """INSERT INTO reactions
               (source, source_id, reaction_type, raw_smiles, conditions_json,
                mass_balance_score, is_hypothesis, hypothesis_confidence, frequency)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)""",
            (
                reaction.source, reaction.source_id, reaction.reaction_type,
                reaction.raw_smiles, json.dumps(reaction.conditions, ensure_ascii=False),
                score, int(is_hypothesis), hypothesis_confidence,
            ),
        )
        reaction_id = cur.lastrowid

        for pos, mid in enumerate(reactant_ids):
            self.conn.execute(
                "INSERT OR IGNORE INTO reaction_reactants (reaction_id, molecule_id, position) VALUES (?, ?, ?)",
                (reaction_id, mid, pos),
            )
        for pos, mid in enumerate(product_ids):
            self.conn.execute(
                "INSERT OR IGNORE INTO reaction_products (reaction_id, molecule_id, position) VALUES (?, ?, ?)",
                (reaction_id, mid, pos),
            )

        if self._reaction_sig_cache is not None:
            self._reaction_sig_cache[(frozenset(reactant_ids), frozenset(product_ids))] = reaction_id

        return reaction_id

    def _find_duplicate_reaction(self, reactant_ids: List[int], product_ids: List[int]) -> Optional[int]:
        if not reactant_ids or not product_ids:
            return None

        if self._reaction_sig_cache is not None:
            # O(1) dict lookup instead of a SQL query with a GROUP BY/HAVING
            # subquery per reaction -- this is what makes bulk import fast.
            return self._reaction_sig_cache.get((frozenset(reactant_ids), frozenset(product_ids)))

        # HAVING COUNT(DISTINCT ...) is compared against
        # len(reactant_ids)/len(product_ids) -- the LIST LENGTH, not the
        # count of UNIQUE ids. For a reaction with the exact same reactant
        # twice (e.g. "2x benzaldehyde -> benzoin", named_reactions.py --
        # benzoin_condensation), COUNT(DISTINCT) can be at most 1, so
        # `1 == 2` never matches -- such a reaction would never find
        # itself as a duplicate on re-import. The cached path above
        # (frozenset) doesn't have this problem -- frozenset([X, X])
        # already collapses the duplicate on its own -- so this fallback
        # compares against the same len(set(...)) to keep both paths
        # (cached and SQL fallback) agreeing on what counts as a
        # duplicate: the same set-based definition documented in
        # add_reaction's docstring ("the same SET of reactants+products").
        distinct_reactants = set(reactant_ids)
        distinct_products = set(product_ids)
        r_placeholders = ",".join("?" * len(reactant_ids))
        p_placeholders = ",".join("?" * len(product_ids))
        query = f"""
            SELECT rr.reaction_id
            FROM reaction_reactants rr
            WHERE rr.reaction_id IN (
                SELECT reaction_id FROM reaction_products
                WHERE molecule_id IN ({p_placeholders})
                GROUP BY reaction_id
                HAVING COUNT(DISTINCT molecule_id) = ?
            )
            AND rr.molecule_id IN ({r_placeholders})
            GROUP BY rr.reaction_id
            HAVING COUNT(DISTINCT rr.molecule_id) = ?
        """
        params = (*product_ids, len(distinct_products), *reactant_ids, len(distinct_reactants))
        row = self.conn.execute(query, params).fetchone()
        return row["reaction_id"] if row else None

    # ------------------------------------------------------------------
    # Reaction deduplication -- manage.py dedup-reactions
    # ------------------------------------------------------------------
    # Why this is needed on top of add_reaction() already deduping AT
    # INSERT TIME (_find_duplicate_reaction above, on the same principle
    # -- frozenset of reactant/product ids): (1) data loaded before that
    # insert-time check existed never passed through it retroactively;
    # (2) each separate bulk_import/warm_bulk_caches run only sees the
    # database state at its own start -- if one process has already
    # inserted a row and another (parallel, or simply later, from a
    # different source) hasn't refreshed its own cache yet, a duplicate
    # can still slip through. find_reaction_duplicate_groups() is a
    # one-time full pass over the existing database that catches both
    # cases after the fact.
    #
    # The identity key is exactly the same principle already used at
    # insert time (frozenset(reactant_ids), frozenset(product_ids)),
    # rather than a separate count of InChIKey strings: molecule_id and
    # inchikey are a bijection by construction (upsert_molecule looks up
    # or creates a molecule by InChIKey specifically), so a set of ids is
    # equivalent to a set of InChIKeys as a key -- comparing ids is
    # simpler and avoids an extra SELECT per molecule. Agents/catalysts/
    # solvents don't affect this key, since they never end up in
    # reactant_ids/product_ids to begin with -- they're stored separately,
    # in conditions_json (chemdata/reaction.py:
    # `conditions["agents_raw_smiles"]`), which is what makes these
    # "duplicates of the same transformation regardless of agents/
    # conditions".
    def find_reaction_duplicate_groups(self) -> Dict[Tuple[FrozenSet[int], FrozenSet[int]], List[int]]:
        """Groups ALL reaction_id values in the database by
        (frozenset(reactant_ids), frozenset(product_ids)) in a single
        pass (2 SELECTs over the link tables plus a Python dict, no N+1
        queries) -- returns ONLY groups of size >= 2 (actual duplicates).
        Does not modify the database (safe for --dry-run)."""
        reactants_by_rxn: Dict[int, set] = {}
        for row in self.conn.execute("SELECT reaction_id, molecule_id FROM reaction_reactants"):
            reactants_by_rxn.setdefault(row["reaction_id"], set()).add(row["molecule_id"])
        products_by_rxn: Dict[int, set] = {}
        for row in self.conn.execute("SELECT reaction_id, molecule_id FROM reaction_products"):
            products_by_rxn.setdefault(row["reaction_id"], set()).add(row["molecule_id"])

        groups: Dict[Tuple[FrozenSet[int], FrozenSet[int]], List[int]] = {}
        for rxn_id, r_ids in reactants_by_rxn.items():
            p_ids = products_by_rxn.get(rxn_id)
            if not p_ids:
                continue
            key = (frozenset(r_ids), frozenset(p_ids))
            groups.setdefault(key, []).append(rxn_id)
        return {key: ids for key, ids in groups.items() if len(ids) >= 2}

    def merge_duplicate_reactions(
        self, groups: Optional[Dict[Tuple[FrozenSet[int], FrozenSet[int]], List[int]]] = None,
    ) -> Dict[str, object]:
        """--apply: for EACH duplicate group, keeps ONE canonical
        reaction_id (the highest frequency; ties broken by the lowest id,
        for a deterministic result), sets frequency_new to the sum of all
        duplicates in the group, and deletes the remaining `reactions`
        rows -- `reaction_reactants`/`reaction_products` rows for the
        deleted ids are removed AUTOMATICALLY (the schema uses `ON DELETE
        CASCADE`, and `PRAGMA foreign_keys = ON` is already enabled in
        chemstorage.db.get_connection), so no separate DELETE on them is
        needed. There's no "merged_into_id" field in the schema (db.py)
        -- deliberately not adding a column just for this bookkeeping;
        which rows merged into which is visible from the --apply (and
        dry-run) call's output, not from the database.

        A single transaction (BEGIN/COMMIT, rollback on exception) -- so
        either every group in this call is applied, or none is. Does not
        touch the on-disk graph (graph.gpickle) -- see `manage.py
        compact-graph-edges`."""
        if groups is None:
            groups = self.find_reaction_duplicate_groups()

        stats: Dict[str, object] = {
            "n_groups": len(groups), "n_rows_removed": 0,
            "n_frequency_merged": 0, "removed_ids": [],
        }
        if not groups:
            return stats

        self.conn.execute("BEGIN")
        try:
            for ids in groups.values():
                rows = [
                    self.conn.execute(
                        "SELECT id, frequency FROM reactions WHERE id = ?", (rid,),
                    ).fetchone()
                    for rid in ids
                ]
                rows = [r for r in rows if r is not None]
                if len(rows) < 2:
                    continue  # row was already removed by an earlier group in this pass -- shouldn't happen
                rows.sort(key=lambda r: (-r["frequency"], r["id"]))
                canonical = rows[0]
                dupes = rows[1:]
                total_freq = sum(r["frequency"] for r in rows)

                self.conn.execute(
                    "UPDATE reactions SET frequency = ? WHERE id = ?", (total_freq, canonical["id"]),
                )
                for d in dupes:
                    self.conn.execute("DELETE FROM reactions WHERE id = ?", (d["id"],))
                    stats["n_rows_removed"] += 1
                    stats["removed_ids"].append(d["id"])
                stats["n_frequency_merged"] += total_freq - canonical["frequency"]
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return stats

    def get_reaction(self, reaction_id: int) -> Optional[StoredReaction]:
        row = self.conn.execute("SELECT * FROM reactions WHERE id = ?", (reaction_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_reaction(row)

    def reactions_producing(self, molecule_id: int) -> List[StoredReaction]:
        """All reactions where this substance is a PRODUCT (for backward search)."""
        rows = self.conn.execute(
            """SELECT r.* FROM reactions r
               JOIN reaction_products rp ON rp.reaction_id = r.id
               WHERE rp.molecule_id = ?""",
            (molecule_id,),
        ).fetchall()
        return [self._row_to_reaction(r) for r in rows]

    def reactions_consuming(self, molecule_id: int) -> List[StoredReaction]:
        """All reactions where this substance is a REACTANT (for forward search)."""
        rows = self.conn.execute(
            """SELECT r.* FROM reactions r
               JOIN reaction_reactants rr ON rr.reaction_id = r.id
               WHERE rr.molecule_id = ?""",
            (molecule_id,),
        ).fetchall()
        return [self._row_to_reaction(r) for r in rows]

    def all_reactions(self) -> List[StoredReaction]:
        rows = self.conn.execute("SELECT * FROM reactions").fetchall()
        return [self._row_to_reaction(r) for r in rows]

    def count_reactions(self) -> int:
        return self.conn.execute("SELECT COUNT(*) AS c FROM reactions").fetchone()["c"]

    def reaction_source_breakdown(self) -> List[Tuple[Optional[str], int]]:
        """How many reactions came from each source (Reaction.source --
        e.g. "uspto15k", "school_chemistry", "hf_dataset:...") -- sorted
        by count descending. Used by scripts/dataset_admin.py to show
        which datasets are actually integrated into the database (as
        opposed to data_sources: in config.yaml, which only lists what
        the system is capable of downloading)."""
        rows = self.conn.execute(
            "SELECT source, COUNT(*) AS c FROM reactions GROUP BY source ORDER BY c DESC"
        ).fetchall()
        return [(r["source"], r["c"]) for r in rows]

    def reaction_type_breakdown(self) -> List[Tuple[str, int]]:
        """How many reactions of each type (classify_reaction/Schneider
        labels) are in the database -- sorted by count descending."""
        rows = self.conn.execute(
            "SELECT reaction_type, COUNT(*) AS c FROM reactions GROUP BY reaction_type ORDER BY c DESC"
        ).fetchall()
        return [(r["reaction_type"], r["c"]) for r in rows]

    def _row_to_reaction(self, row: sqlite3.Row) -> StoredReaction:
        reactant_ids = [
            r["molecule_id"] for r in self.conn.execute(
                "SELECT molecule_id FROM reaction_reactants WHERE reaction_id = ? ORDER BY position",
                (row["id"],),
            ).fetchall()
        ]
        product_ids = [
            r["molecule_id"] for r in self.conn.execute(
                "SELECT molecule_id FROM reaction_products WHERE reaction_id = ? ORDER BY position",
                (row["id"],),
            ).fetchall()
        ]
        return StoredReaction(
            id=row["id"], source=row["source"], source_id=row["source_id"],
            reaction_type=row["reaction_type"], raw_smiles=row["raw_smiles"],
            conditions=json.loads(row["conditions_json"] or "{}"),
            mass_balance_score=row["mass_balance_score"],
            is_hypothesis=bool(row["is_hypothesis"]),
            hypothesis_confidence=row["hypothesis_confidence"],
            frequency=row["frequency"],
            reactant_ids=reactant_ids, product_ids=product_ids,
        )

    def commit(self):
        self.conn.commit()


def bulk_import(repo: ChemRepository, reactions: Iterable[Reaction],
                 commit_every: int = 5000, progress_every: Optional[int] = 50000,
                 use_cache: bool = True) -> int:
    """Bulk-adds reactions to the database, committing the transaction in
    batches (much faster than committing each reaction individually).
    commit_every defaults to 5000 -- with fast_bulk_mode enabled (WAL +
    synchronous=NORMAL), less frequent commits give a noticeable speedup
    with no risk to data integrity across processes (only in the event of
    an OS crash mid-write, which is acceptable for a one-time build).

    use_cache=True (the default) turns on the in-memory caches
    (ChemRepository.warm_bulk_caches): without them, upsert_molecule and
    the reaction-duplicate check each issue a separate SQL query per
    molecule/reaction. With the cache, those checks are an O(1) in-memory
    dict lookup. The cache is released (drop_bulk_caches) immediately
    after the import finishes.

    Each reaction is processed in a try/except: one "bad" reaction (rare
    structures that trip up RDKit/InChI -- statistically inevitable on
    millions of rows of industrial data) doesn't fail the entire
    multi-hour import, it's simply skipped and counted."""
    if use_cache:
        repo.warm_bulk_caches()

    count = 0
    n_errors = 0
    try:
        for reaction in reactions:
            # SAVEPOINT allows rolling back just THIS reaction, not the
            # whole uncommitted batch -- a plain conn.rollback() rolls
            # back the ENTIRE current transaction, which would discard
            # every successful reaction waiting for the next commit_every
            # along with the bad one.
            repo.conn.execute("SAVEPOINT rxn_sp")
            try:
                repo.add_reaction(reaction)
                repo.conn.execute("RELEASE SAVEPOINT rxn_sp")
                count += 1
            except Exception as e:
                repo.conn.execute("ROLLBACK TO SAVEPOINT rxn_sp")
                repo.conn.execute("RELEASE SAVEPOINT rxn_sp")
                n_errors += 1
                if n_errors <= 20 or n_errors % 1000 == 0:
                    print(f"    [!] пропущено реакцію через помилку (№{n_errors}): {e}")
                continue

            if count % commit_every == 0:
                repo.commit()
            if progress_every and count % progress_every == 0:
                print(f"    ... імпортовано {count:,} реакцій".replace(",", " "))

        repo.commit()
    finally:
        if use_cache:
            repo.drop_bulk_caches()

    if n_errors:
        print(f"    усього пропущено через помилки: {n_errors}")
    return count
