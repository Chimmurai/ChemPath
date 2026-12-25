"""Fast checks of the public version (a few seconds, no data files needed).

    python -m unittest discover -s tests -v

The checks that need the real data are in check_install.py (--smoke, --reference).
"""
import ast
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chempath.config import CONFIG_PATH, REQUIRED_KEYS, ConfigError, config_warnings, load_config  # noqa: E402
from chempath.chemdata.functional_groups import functional_group_counts, functional_group_delta  # noqa: E402
from chempath.chemdata.molecule import Molecule, inchikey_from_smiles  # noqa: E402
from chempath.chemdata.reaction import Reaction, mass_balance_score  # noqa: E402
from chempath.chemembedding import embedding_store as emb  # noqa: E402
from chempath.chemrank.scoring import rank_paths  # noqa: E402
from chempath.chemsearch.pathfinder import (  # noqa: E402
    ReactionPath, ReactionStep, _edge_cost, bidirectional_reachable, find_k_best_paths,
)
from chempath.chemstorage.files import DATA_FILES, DataFilesError, check_data_files, require_data_files  # noqa: E402
from chempath.chemstorage.repository import StoredMolecule, open_database, schema_problems  # noqa: E402
from chempath.chemvalidate.no_path_reason import format_no_path_reason  # noqa: E402
from chempath.chempredict.hypothesis import _structural_overlap_ratio  # noqa: E402
from chempath.session import RankedRoute, SearchResult, routes_to_show  # noqa: E402


def toy_graph() -> nx.MultiDiGraph:
    """1 -> 2 -> 4 and 1 -> 3 -> 4; node 2 is a hub."""
    g = nx.MultiDiGraph()
    g.add_nodes_from([1, 2, 3, 4])
    for u, v, rid in ((1, 2, 10), (2, 4, 11), (1, 3, 12), (3, 4, 13)):
        g.add_edge(u, v, key=f"rxn_{rid}", reaction_id=rid, reaction_type="сполучення", frequency=1,
                   is_hypothesis=False, hypothesis_confidence=None, mass_balance_score=1.0)
    return g


class ConfigTests(unittest.TestCase):
    def test_config_loads_and_weights_sum_to_one(self):
        cfg = load_config()
        self.assertEqual(config_warnings(cfg), [])

    def test_required_keys_match_config_file(self):
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(set(raw), set(REQUIRED_KEYS), "розділи config.yaml і REQUIRED_KEYS розійшлись")
        for section, keys in REQUIRED_KEYS.items():
            self.assertEqual(set(raw[section]), set(keys), f"ключі розділу {section} розійшлись")

    def test_every_config_key_is_read_by_the_code(self):
        sources = "".join(path.read_text(encoding="utf-8") for path in (ROOT / "chempath").rglob("*.py")
                          if path.name != "config.py")
        unused = [f"{section}.{key}" for section, keys in REQUIRED_KEYS.items() for key in keys
                  if f'"{key}"' not in sources]
        self.assertEqual(unused, [], "ключі config.yaml, яких код не читає")

    def test_missing_key_is_reported(self):
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        del raw["search"]["max_path_length"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "search.max_path_length"):
                load_config(path)


class DataFileTests(unittest.TestCase):
    def test_missing_files_are_refused_with_explanation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"paths": {spec.key: str(Path(tmp) / spec.name) for spec in DATA_FILES}}
            self.assertEqual(len(check_data_files(cfg)), len(DATA_FILES))
            with self.assertRaises(DataFilesError) as ctx:
                require_data_files(cfg)
            self.assertIn("huggingface.co/datasets/Chimmurai/ChemPath-Data", str(ctx.exception))

    def test_wrong_size_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"paths": {spec.key: str(Path(tmp) / spec.name) for spec in DATA_FILES}}
            Path(cfg["paths"]["db_file"]).write_bytes(b"SQLite format 3\x00" + b"\x00" * 100)
            problems = check_data_files(cfg)
            self.assertTrue(any("chempath.sqlite3" in p and "розмір" in p for p in problems))


class RepositoryTests(unittest.TestCase):
    def test_database_is_read_only_and_schema_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "empty.sqlite3"
            setup = sqlite3.connect(db)
            setup.execute("CREATE TABLE molecules (id INTEGER)")
            setup.commit()
            setup.close()
            conn = open_database(db)
            self.assertTrue(any("molecules" in p for p in schema_problems(conn)))
            self.assertTrue(any("reactions" in p for p in schema_problems(conn)))
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("INSERT INTO molecules (id) VALUES (1)")
            conn.close()

    def test_missing_database_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            open_database(Path(tempfile.gettempdir()) / "no_such_chempath.sqlite3")


class ChemistryHelperTests(unittest.TestCase):
    def test_inchikey_is_the_identity_of_a_molecule(self):
        self.assertEqual(inchikey_from_smiles("CCO"), "LFQSCWFLJHTTHZ-UHFFFAOYSA-N")
        self.assertEqual(inchikey_from_smiles("OCC"), inchikey_from_smiles("CCO"))
        self.assertIsNone(inchikey_from_smiles("це не SMILES((("))
        self.assertIsNone(inchikey_from_smiles(""))

    def test_functional_groups(self):
        self.assertEqual(functional_group_counts("CC(=O)O")["carboxylic_acid"], 1)
        self.assertEqual(functional_group_delta("CCO", "CC(=O)O"), 2)   # alcohol lost, acid gained
        self.assertEqual(functional_group_delta("CCO", "CCO"), 0)

    def test_mass_balance(self):
        mol = lambda mw: Molecule(smiles="C", inchikey="K", formula="CH4", mol_weight=mw)
        balanced = Reaction([mol(100.0)], [mol(100.0)], "обміну")
        unbalanced = Reaction([mol(100.0)], [mol(10.0)], "обміну")
        self.assertEqual(mass_balance_score(balanced), 1.0)
        self.assertLess(mass_balance_score(unbalanced), 0.7)

    def test_structural_overlap(self):
        self.assertEqual(_structural_overlap_ratio("CCO", "CCCO"), 1.0)   # the smaller molecule is inside the larger
        self.assertIsNone(_structural_overlap_ratio("CCO", "це не SMILES((("))


class FingerprintTests(unittest.TestCase):
    def test_packed_tanimoto_equals_plain_tanimoto(self):
        rng = np.random.default_rng(0)
        matrix = (rng.random((50, 2048)) < 0.05).astype(np.uint8)
        packed, sums = emb.pack_fingerprints(matrix)
        bulk = emb.bulk_tanimoto_packed(packed[0], int(sums[0]), packed, sums)
        for j in range(50):
            a, b = matrix[0].astype(bool), matrix[j].astype(bool)
            union = np.logical_or(a, b).sum()
            plain = float(np.logical_and(a, b).sum()) / float(union) if union else 0.0
            self.assertEqual(emb.tanimoto_packed(packed[0], int(sums[0]), packed[j], int(sums[j])), plain)
            self.assertEqual(float(bulk[j]), plain)


class PathfinderTests(unittest.TestCase):
    def search(self, graph, **overrides):
        args = dict(k=5, max_length=8, hub_nodes=set(), hub_penalty=5.0, hub_scores={}, hard_block_nodes=set(),
                    element_loss_nodes=set(), element_loss_penalty=8.0, target_analog_nodes=set(),
                    max_search_seconds=30, max_yen_iterations=1000)
        args.update(overrides)
        return find_k_best_paths(graph, 1, 4, **args)

    def test_both_routes_found(self):
        paths = self.search(toy_graph())
        self.assertEqual(sorted(p.molecule_ids for p in paths), [[1, 2, 4], [1, 3, 4]])

    def test_hub_is_avoided(self):
        paths = self.search(toy_graph(), hub_nodes={2})
        self.assertEqual(paths[0].molecule_ids, [1, 3, 4])

    def test_stop_node_is_removed(self):
        paths = self.search(toy_graph(), hard_block_nodes={3})
        self.assertEqual([p.molecule_ids for p in paths], [[1, 2, 4]])

    def test_reachability(self):
        g = toy_graph()
        self.assertTrue(bidirectional_reachable(g, 1, 4, 8, set(), 30)[0])
        self.assertFalse(bidirectional_reachable(g, 1, 4, 8, {2, 3}, 30)[0])
        self.assertFalse(bidirectional_reachable(g, 4, 1, 8, set(), 30)[0])    # edges are directed

    def test_edge_cost(self):
        plain = {"frequency": 1, "mass_balance_score": 1.0}
        self.assertEqual(_edge_cost(plain), 1.0)
        self.assertLess(_edge_cost({**plain, "frequency": 5}), _edge_cost(plain))
        self.assertGreater(_edge_cost({**plain, "is_hypothesis": True, "hypothesis_confidence": 0.5}), 1.0)
        self.assertEqual(_edge_cost({**plain, "is_peripheral": True}), 5.0)


class _StubIndex:
    def similarity(self, a, b):
        return 0.5

    def fingerprint_similarity(self, a, b):
        return 0.5


class _StubRepo:
    def get_molecule_by_id(self, mid):
        smiles = {1: "CCO", 2: "CC=O", 3: "CC(=O)O"}.get(mid)
        return None if smiles is None else StoredMolecule(mid, smiles, f"K{mid}", "C2", 46.0, None)

    def get_reaction(self, rid):
        return None


def _step(rid, hypothesis):
    return ReactionStep(1, 2, rid, "сполучення", hypothesis, 0.99 if hypothesis else None, 1, 1.0,
                        pair_mass_ratio=1.0, pair_carbon_ratio=1.0, is_peripheral=False)


class RankingTests(unittest.TestCase):
    def test_real_routes_always_precede_hypotheses(self):
        cfg = load_config()
        real = ReactionPath([1, 2, 3, 1], [_step(1, False)] * 3)     # long, so a lower score ...
        hypo = ReactionPath([1, 2], [_step(2, True)])               # ... than this short hypothesis
        ranked = rank_paths([hypo, real], _StubIndex(), cfg, set(), _StubRepo())
        self.assertFalse(ranked[0][0].has_hypothesis_steps)
        self.assertGreater(ranked[1][1].total, ranked[0][1].total)   # the hypothesis really scores higher
        self.assertTrue(ranked[1][0].has_hypothesis_steps)

    def test_stop_node_inside_a_route_triggers_severity(self):
        cfg = load_config()
        path = ReactionPath([1, 2, 3], [_step(1, False), _step(2, False)])
        clean = rank_paths([path], _StubIndex(), cfg, set(), _StubRepo())[0][1]
        blocked = rank_paths([path], _StubIndex(), cfg, {2}, _StubRepo())[0][1]
        self.assertEqual(clean.severity_score, 1.0)
        self.assertEqual(blocked.severity_score, cfg["severity"]["hard_block_severity"])
        self.assertLess(blocked.total, clean.total)


class DisplayTests(unittest.TestCase):
    def test_route_selection(self):
        cfg = load_config()["search"]
        def route(score, hyp=False, severity=1.0):
            from chempath.chemrank.scoring import ScoreBreakdown
            path = ReactionPath([1, 2], [_step(1, hyp)])
            return RankedRoute(path, ScoreBreakdown(0, 0, 0, 0, 0, score, severity_score=severity))
        result = SearchResult(routes=[route(0.9), route(0.8), route(0.7), route(0.65), route(0.2)])
        shown_base, shown_hyp, hidden = routes_to_show(result, cfg)
        self.assertEqual([r.score.total for r in shown_base], [0.9, 0.8, 0.7, 0.65])   # 0.2/0.9 < 0.6
        self.assertEqual((shown_hyp, hidden), ([], 1))

    def test_no_route_reason_for_missing_molecule(self):
        text = format_no_path_reason(graph_has_start=True, graph_has_end=False, reachable_without_blacklist=None,
                                     inorganic_block=None, n_hypotheses=0, start_smiles="C", end_smiles="CC")
        self.assertIn("цільова речовина відсутня", text)


class ConsoleTests(unittest.TestCase):
    def test_help_says_it_is_a_demo(self):
        from chempath.chemviewer import console as view
        with view.console.capture() as captured:
            view.print_about()
        self.assertIn("демо-версія", captured.get().lower())


class DependencyTests(unittest.TestCase):
    def test_no_network_code(self):
        """The application makes no network calls: no networking library is imported anywhere in the package."""
        forbidden = ("socket", "urllib", "http", "requests", "ftplib", "smtplib", "huggingface_hub", "subprocess")
        for path in (ROOT / "chempath").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                         else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                for name in names:
                    self.assertNotIn(name.split(".")[0], forbidden, f"{path.name} імпортує {name}")


    def test_training_libraries_are_not_needed(self):
        import chempath.session  # noqa: F401
        for name in ("torch", "pandas", "scipy", "sklearn", "PIL", "tqdm", "requests"):
            self.assertNotIn(name, sys.modules, f"{name} підтягнувся без потреби")


if __name__ == "__main__":
    unittest.main()
