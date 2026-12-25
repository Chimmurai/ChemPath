#!/usr/bin/env python3
"""Installation check for ChemPath.

    python check_install.py              fast: Python, libraries, config, data files (size, format), database structure
    python check_install.py --hash       also SHA-256 of the four data files (a few seconds per GB)
    python check_install.py --smoke      also loads everything and runs one query (phenol -> aspirin)
    python check_install.py --reference  also runs all reference queries and compares with tests/reference_routes.json

Exit code 0 = everything checked is fine, 1 = a problem was found. Nothing is downloaded or written.
"""
import argparse
import importlib
import importlib.metadata
import platform
import sys
import time
import zipfile
from pathlib import Path

MIN_PYTHON = (3, 10)
LIBRARIES = (("rdkit", "rdkit"), ("numpy", "numpy"), ("networkx", "networkx"), ("yaml", "PyYAML"), ("rich", "rich"))
MIN_FREE_RAM_GB = 24      # see README, section Memory
EXPECTED_NPZ_ARRAYS = {
    "fingerprint_cache": {"ids.npy", "fingerprints.npy"},
    "neural_embedding_cache": {"ids.npy", "embeddings.npy"},
}

problems = []


def ok(message):
    """Prints a passed check."""
    print(f"  [ OK ] {message}")


def fail(message):
    """Prints a failed check and remembers it for the final summary and the exit code."""
    problems.append(message)
    print(f"  [FAIL] {message}")


def free_ram_gb():
    """Available RAM in GB, or None if it cannot be determined on this system."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MemStatus(ctypes.Structure):
                """Layout of the Windows MEMORYSTATUSEX structure (only `avail` is used)."""
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ave", ctypes.c_ulonglong)]
            status = MemStatus()
            status.length = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.avail / 2**30
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except Exception:
        pass
    return None


def check_environment():
    """Step 1: Python version, the five libraries, and a warning if free RAM is below MIN_FREE_RAM_GB."""
    print("1. Python and libraries")
    version = sys.version_info[:3]
    (ok if version >= MIN_PYTHON else fail)(
        f"Python {'.'.join(map(str, version))} ({platform.system()}); потрібен {'.'.join(map(str, MIN_PYTHON))}+")
    for module, package in LIBRARIES:
        try:
            importlib.import_module(module)
            ok(f"{package} {importlib.metadata.version(package)}")
        except ImportError:
            fail(f"{package} не встановлено (pip install -r requirements.txt)")
    ram = free_ram_gb()
    if ram is None:
        print("  [ -- ] вільну пам'ять визначити не вдалося")
    elif ram < MIN_FREE_RAM_GB:
        print(f"  [WARN] вільно {ram:.0f} ГБ оперативної пам'яті; для повного запуску потрібно близько "
              f"{MIN_FREE_RAM_GB} ГБ (README, розділ Memory). Перевірки нижче без завантаження графа це не стосується.")
    else:
        ok(f"вільно {ram:.0f} ГБ оперативної пам'яті")


def check_files(with_hash):
    """Step 2: config.yaml and the four data files (size, format, optionally SHA-256, arrays inside the .npz).
    Returns the config, or None if the files are not usable."""
    print("2. Config and data files")
    from chempath.config import ConfigError, config_warnings, load_config
    from chempath.chemstorage.files import DATA_FILES, _problems_for, sha256_of

    try:
        cfg = load_config()
    except ConfigError as exc:
        fail(str(exc))
        return None
    ok("config.yaml прочитано, усі потрібні ключі є")
    for warning in config_warnings(cfg):
        print(f"  [WARN] {warning}")

    all_present = True
    for spec in DATA_FILES:
        path = Path(cfg["paths"][spec.key])
        found = _problems_for(spec, path)
        if found:
            all_present = False
            fail(found[0])
            continue
        if with_hash:
            started = time.time()
            if sha256_of(path) == spec.sha256:
                ok(f"{spec.name}: розмір, формат і SHA-256 збігаються ({time.time() - started:.0f} с)")
            else:
                all_present = False
                fail(f"{spec.name}: SHA-256 не збігається з очікуваним")
        else:
            ok(f"{spec.name}: розмір {spec.size / 2**20:.0f} МБ і формат збігаються")
    if not all_present:
        from chempath.chemstorage.files import DATASET_URL
        print(f"  Завантажте набір даних: {DATASET_URL} (README, розділ Data)")
        return None

    for key, names in EXPECTED_NPZ_ARRAYS.items():
        present = set(zipfile.ZipFile(cfg["paths"][key]).namelist())
        (ok if names <= present else fail)(f"{Path(cfg['paths'][key]).name}: масиви {', '.join(sorted(names))}")
    return cfg


def check_database(cfg):
    """Step 3: database structure, non-zero counts, and a lookup of phenol by SMILES (opened read-only)."""
    print("3. Database")
    from chempath.chemstorage.repository import ChemRepository, open_database, schema_problems
    conn = open_database(cfg["paths"]["db_file"])
    found = schema_problems(conn)
    if found:
        fail("структура бази: " + "; ".join(found))
        return
    ok("таблиці й стовпці на місці (база відкрита лише для читання)")
    repo = ChemRepository(conn)
    n_mol, n_rxn = repo.count_molecules(), repo.count_reactions()
    (ok if n_mol > 0 and n_rxn > 0 else fail)(f"речовин {n_mol:,}, реакцій {n_rxn:,}".replace(",", " "))
    phenol = repo.get_molecule_by_smiles("Oc1ccccc1")
    (ok if phenol is not None else fail)("тестова речовина (фенол) знайдена за SMILES")


def check_smoke(cfg):
    """Step 4: loads everything, searches phenol -> aspirin, and checks that the top route is made of database
    reactions, passes no stop node, and that the graph is unchanged afterwards. Returns the loaded session."""
    print("4. Smoke query: phenol -> aspirin (loads the graph, takes a minute)")
    from chempath.session import ChemPathSession
    session = ChemPathSession(cfg)
    started = time.time()
    session.load(progress=lambda text: print(f"       {text}"))
    ok(f"граф і вектори завантажено за {time.time() - started:.0f} с: "
       f"{session.graph.number_of_nodes():,} речовин, {session.graph.number_of_edges():,} ребер".replace(",", " "))
    nodes_before, edges_before = session.graph.number_of_nodes(), session.graph.number_of_edges()
    start = session.resolve_molecule("Oc1ccccc1").molecule
    end = session.resolve_molecule("CC(=O)Oc1ccccc1C(=O)O").molecule
    result = session.search(start, end)
    top = result.routes[0] if result.routes else None
    if top is None or top.is_hypothesis:
        fail("для фенолу -> аспірину не знайдено маршруту з реакцій бази")
    else:
        chain = " -> ".join(result.molecules[m].smiles for m in top.path.molecule_ids)
        ok(f"перший маршрут: {top.path.length} кроки(ів), Score {top.score.total:.3f}: {chain}")
    from chempath.chemgraph.structure_constraints import is_blocked_intermediate
    blocked = [m for route in result.routes for mid in route.path.molecule_ids[1:-1]
               if (m := result.molecules.get(mid)) is not None
               and is_blocked_intermediate(m.smiles, start.smiles, end.smiles)]
    (ok if not blocked else fail)("жоден маршрут не проходить через заборонену проміжну речовину (стоп-вузли)")
    unchanged = (session.graph.number_of_nodes(), session.graph.number_of_edges()) == (nodes_before, edges_before)
    (ok if unchanged else fail)("після пошуку граф такий самий, як до нього (тимчасові гіпотези прибрано)")
    return session


def check_reference(cfg, session=None):
    """Step 5: runs the queries of tests/reference_routes.json and reports how many differ (loads the data
    itself unless a session from step 4 is passed)."""
    print("5. Reference queries (tests/reference_routes.json)")
    from chempath.session import ChemPathSession
    from chempath.chemvalidate.reference import load_reference, run_reference
    if session is None:
        session = ChemPathSession(cfg)
        session.load(progress=lambda text: print(f"       {text}"))
    reference = load_reference()
    different = run_reference(session, reference, report=lambda line: print("  " + line))
    (ok if different == 0 else fail)(f"розбіжностей з еталоном: {different}")


def main():
    """Runs the steps requested on the command line; returns 0 if every check passed, otherwise 1."""
    parser = argparse.ArgumentParser(description="Перевірка встановлення ChemPath")
    parser.add_argument("--hash", action="store_true", help="перевірити SHA-256 файлів даних")
    parser.add_argument("--smoke", action="store_true", help="завантажити все й виконати один запит")
    parser.add_argument("--reference", action="store_true", help="виконати еталонні запити й порівняти")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    check_environment()
    if problems:
        print("\nЗупинено: спершу виправте проблеми з Python і бібліотеками.")
        return 1
    cfg = check_files(args.hash)
    if cfg is not None:
        check_database(cfg)
    if cfg is not None and not problems and (args.smoke or args.reference):
        session = check_smoke(cfg) if args.smoke else None
        if args.reference:
            check_reference(cfg, session)

    print()
    if problems:
        print(f"ПРОБЛЕМИ ({len(problems)}):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("Усе гаразд." if (args.smoke or args.reference) else
          "Швидка перевірка пройдена. Для повної: python check_install.py --smoke")
    return 0


if __name__ == "__main__":
    sys.exit(main())
