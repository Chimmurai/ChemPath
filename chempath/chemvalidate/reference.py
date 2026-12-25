"""chemvalidate.reference: run stored queries and compare the routes with a reference file.

tests/reference_routes.json holds, for a set of queries, the routes and scores that the
development version of ChemPath produced on the same data. check_install.py --reference
runs the same queries here and reports how many results are identical.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from chempath.session import ChemPathSession, routes_to_show

REFERENCE_PATH = Path(__file__).resolve().parents[2] / "tests" / "reference_routes.json"

SCORE_FIELDS = (
    "embedding_similarity", "structural_similarity", "reaction_similarity", "path_length_score",
    "chemical_constraints_score", "total", "direct_path_bonus", "severity_score",
)
STEP_FIELDS = (
    "reaction_id", "reaction_type", "is_hypothesis", "hypothesis_confidence", "frequency",
    "mass_balance_score", "pair_mass_ratio", "pair_carbon_ratio", "is_peripheral",
)


def load_reference(path: Path = REFERENCE_PATH) -> dict:
    """Reads the reference file (JSON) into a dict."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _first_resolved(session: ChemPathSession, candidates):
    """The first of several alternative SMILES that exists in the database."""
    if isinstance(candidates, str):
        candidates = [candidates]
    for query in candidates:
        mol = session.resolve_molecule(query).molecule
        if mol is not None:
            return mol
    return None


def _route_record(route, molecules: Dict[int, str]) -> dict:
    """One ranked route as plain data: SMILES of its molecules, its steps and its score criteria."""
    return dict(
        is_hypothesis=bool(route.path.has_hypothesis_steps),
        smiles=[molecules.get(m) for m in route.path.molecule_ids],
        steps=[{f: getattr(s, f) for f in STEP_FIELDS} for s in route.path.steps],
        score={f: getattr(route.score, f) for f in SCORE_FIELDS},
    )


def query_record(session: ChemPathSession, query: dict) -> dict:
    """Runs one query of the reference file and returns its result in the format of the reference file."""
    record: dict = {"label": query["label"]}
    start, end = _first_resolved(session, query["source"]), _first_resolved(session, query["target"])
    record["start"] = start.smiles if start else None
    record["end"] = end.smiles if end else None
    if start is None or end is None:
        record["resolve_failed"] = True
        return record

    result = session.search(start, end)
    molecules = {mid: m.smiles for mid, m in result.molecules.items()}
    record.update(
        error=result.error, same_molecule=result.same_molecule, reachable=result.reachable,
        n_hypotheses=result.n_hypotheses, no_path_reason=result.no_path_reason,
        routes=[_route_record(r, molecules) for r in result.routes],
    )
    if result.routes:
        shown_base, shown_hyp, _ = routes_to_show(result, session.cfg["search"])
        position = {id(r): i for i, r in enumerate(result.routes)}
        record["shown"] = [position[id(r)] for r in shown_base + shown_hyp]
    else:
        record["shown"] = []
    return record


def _same_number(a, b, tol: float) -> bool:
    """Equal within tol; None equals only None."""
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def compare_records(expected: dict, actual: dict, tol: float = 1e-9) -> List[str]:
    """Differences between two query records (empty list = identical within tol)."""
    diffs: List[str] = []
    for key in ("start", "end", "resolve_failed", "error", "same_molecule", "reachable", "n_hypotheses"):
        if expected.get(key) != actual.get(key):
            diffs.append(f"{key}: очікувалось {expected.get(key)!r}, отримано {actual.get(key)!r}")
    # the wording of the "no route" explanation may be refined; only its presence is compared
    if bool(expected.get("no_path_reason")) != bool(actual.get("no_path_reason")):
        diffs.append("no_path_reason: наявність причини відсутності маршруту відрізняється")

    exp_routes, act_routes = expected.get("routes", []), actual.get("routes", [])
    if len(exp_routes) != len(act_routes):
        diffs.append(f"кількість маршрутів: очікувалось {len(exp_routes)}, отримано {len(act_routes)}")
    for i, (e, a) in enumerate(zip(exp_routes, act_routes), start=1):
        if e["smiles"] != a["smiles"]:
            diffs.append(f"маршрут {i}: інший ланцюг речовин")
            continue
        if e["is_hypothesis"] != a["is_hypothesis"]:
            diffs.append(f"маршрут {i}: інший шар (факт/гіпотеза)")
        for j, (se, sa) in enumerate(zip(e["steps"], a["steps"]), start=1):
            for field in STEP_FIELDS:
                ok = (_same_number(se[field], sa[field], tol)
                      if isinstance(se[field], float) or isinstance(sa[field], float) else se[field] == sa[field])
                if not ok:
                    diffs.append(f"маршрут {i}, крок {j}: {field} {se[field]!r} != {sa[field]!r}")
        for field in SCORE_FIELDS:
            if not _same_number(e["score"][field], a["score"][field], tol):
                diffs.append(f"маршрут {i}: {field} {e['score'][field]!r} != {a['score'][field]!r}")
    if expected.get("shown") != actual.get("shown"):
        diffs.append(f"показані маршрути: {expected.get('shown')} != {actual.get('shown')}")
    return diffs


def run_reference(session: ChemPathSession, reference: Optional[dict] = None, limit: Optional[int] = None,
                  report=print) -> int:
    """Runs the reference queries; returns how many results differ from the reference."""
    reference = reference or load_reference()
    entries = reference["queries"][:limit]
    n_different = 0
    for entry in entries:
        diffs = compare_records(entry["expected"], query_record(session, entry["query"]))
        if diffs:
            # ChemPredict has a 1-second limit on each substructure search (MCS); on a busy machine a hypothesis
            # at the acceptance threshold may appear or not, so a differing query is run once more
            diffs = compare_records(entry["expected"], query_record(session, entry["query"]))
        status = "ОК " if not diffs else "РІЗНО"
        report(f"[{status}] {entry['query']['label']}")
        for line in diffs[:5]:
            report(f"        {line}")
        n_different += bool(diffs)
    report(f"Ідентичних результатів: {len(entries) - n_different} з {len(entries)}")
    return n_different
