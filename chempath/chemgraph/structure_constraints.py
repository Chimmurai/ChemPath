"""
chemgraph.structure_constraints
-----------------------------------
"Hard" chemical constraints -- unlike pair_mass_ratio
(chemgraph.graph_builder) and hub_scores (chemgraph.hub_detection),
which SOFTLY penalize suspicious transitions, a node/step here is
COMPLETELY disqualified as an intermediate step in a route. These
checks rule out several classes of chemically meaningless
intermediates:

  - Bare ions/atoms (fewer than 2 heavy atoms), where a soft penalty
    alone is not enough to keep them out of a route -- they need a
    hard zero.
  - Solvents recorded as reactants/products due to data-extraction
    artifacts (e.g. THF) can otherwise dominate search results --
    hence an explicit blacklist of solvents that can never be an
    intermediate step.
  - A step that loses every atom of a rare heteroatom shared by the
    query's source and target (e.g. both nitrogens vanishing on the
    first step of a hydrazine-to-pyrazole route) is chemical nonsense;
    this is caught by checking conservation of rare heteroatoms (N, S,
    P) common to the source and target.

None of these checks apply when the "offender" is the source or
target molecule the user is explicitly searching for (the same
exemption principle used in hub_detection/pathfinder)."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Dict, Optional, Set

import networkx as nx
from rdkit import Chem

from chempath.chemdata.molecule import try_normalize_smiles

# Розчинники та реагенти, які у сирих датасетах реакцій регулярно
# потрапляють у поле реагентів/продуктів через артефакти екстракції даних,
# і майже ніколи не є змістовною проміжною ланкою вуглецевого синтетичного
# маршруту. Список свідомо редагований вручну (легко розширити).
SOLVENT_BLACKLIST_SMILES = [
    "C1CCOC1",      # ТГФ
    "CS(C)=O",      # ДМСО
    "ClCCl",        # дихлорометан
    "CCOCC",        # діетиловий ефір
    "CO",           # метанол
    "CC(=O)O",      # оцтова кислота (як розчинник/реагент, не як цільова речовина)
    "CC#N",         # ацетонітрил
    "CC(C)=O",      # ацетон
    "c1ccccc1",     # бензол (типовий розчинник у старих датасетах)
    "ClC(Cl)Cl",    # хлороформ
    "O=S(=O)(O)O",  # сірчана кислота (реагент/каталізатор, не проміжна речовина)
    # -- extended to cover reagents/solvents/protecting groups that
    #    ORD/USPTO reaction data commonly records in the reactant/
    #    product fields:
    "O=C(O)C(F)(F)F",       # трифтороцтова кислота (TFA) -- захисна група/реагент, не субстрат
    "CN(C)C=O",              # ДМФА (DMF)
    "CCN(CC)CC",             # триетиламін (Et3N)
    "CC(C)N(C(C)C)C(C)C",    # діізопропілетиламін (DIPEA/основа Хюніга)
    "c1ccncc1",              # піридин
    "C1COCCO1",              # 1,4-діоксан
    "Cc1ccccc1",             # толуол
    "CCCCCC",                # гексан
    "CCOC(C)=O",             # етилацетат (типовий розчинник для екстракції/хроматографії)
    "[O-][Cl+3]([O-])([O-])[O-]",  # артефакт розбору перхлорату -- зайвий шум
    "O=C(O)C(=O)O",          # щавлева кислота (типовий побічний реагент екстракції)
    "OS(=O)(=O)c1ccc(C)cc1", # п-толуолсульфонова кислота (TsOH, каталізатор)
    "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C",  # Boc-ангідрид (Boc2O) -- захисна група
    "c1ccc(P(c2ccccc2)c2ccccc2)cc1",  # трифенілфосфін (PPh3) -- реагент Аппеля/Мітсунобу
    "O=C([O-])[O-]",         # карбонат-іон (K2CO3/Cs2CO3/Na2CO3 як основа)
    "[OH-]",                 # гідроксид-іон (NaOH/KOH як основа)
    "O=S(=O)(Cl)Cl",         # сульфурилхлорид / хлорсульфонування -- реагент
    "CCOC(=O)Cl",            # етилхлорформіат -- реагент
    # -- coupling/condensation reagents that regularly end up in the
    #    graph as bridge nodes instead of staying tagged as reaction
    #    conditions:
    "CCN=C=NCCCN(C)C",       # EDC (1-етил-3-(3-диметиламінопропіл)карбодіімід)
    "C1CCC(CC1)N=C=NC1CCCCC1",  # DCC (дициклогексилкарбодіімід)
    "On1nnc2ccccc21",        # HOBt (1-гідроксибензотриазол)
    "O=C1CCC(=O)N1O",        # NHS (N-гідроксисукцинімід)
    "CCCCN(CCCC)CCCC",       # Bu3N (трибутиламін)
    "O=[N+]([O-])O",         # нітратна кислота (HNO3) -- реагент нітрування, не субстрат
    # -- small inorganic gases and a few more condensation/protecting-
    #    group reagents that would otherwise be allowed as an internal
    #    route node, even though no real preparative synthesis works
    #    that way:
    "O=C=O",                  # CO2
    "[C-]#[O+]",              # CO (canonical RDKit form)
    "C#[O+]",                 # CO (alternate form, same InChIKey after normalization)
    "O=O",                    # O2 -- 2 heavy atoms, not caught by heavy_atom_count(<2) below
    "O",                      # H2O explicitly (in addition to heavy_atom_count -- see compute_hard_block_nodes)
    "CN1CCCC1=O",             # NMP (N-methylpyrrolidone, condensation solvent)
    "O=C1CCCN1C",             # NMP -- alternate SMILES for the same entry in raw data
    "On1nnc2cccnc21",         # 6-Aza-HOBt (coupling reagent)
    "CC(C)N=C=NC(C)C",        # DIC (diisopropylcarbodiimide, coupling reagent)
    "CN1CCOCC1",              # N-methylmorpholine (NMM, coupling base)
]

# Рідкісні гетероатоми, чия наявність зазвичай діагностична для
# ідентичності скелета молекули (на відміну від O/H, які легко
# додаються/забираються майже в будь-якій реакції -- гідроліз, окиснення).
CONSERVABLE_ELEMENTS = ("N", "S", "P")


def _solvent_blacklist_inchikeys() -> Set[str]:
    keys = set()
    for smi in SOLVENT_BLACKLIST_SMILES:
        mol = try_normalize_smiles(smi)
        if mol is not None:
            keys.add(mol.inchikey)
    return keys


def heavy_atom_count(smiles: Optional[str]) -> Optional[int]:
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return mol.GetNumHeavyAtoms()


def carbon_count_from_formula(formula: Optional[str]) -> Optional[int]:
    """Кількість атомів вуглецю з рядка молекулярної формули (напр.
    "C4H7NO4" -> 4), а НЕ через RDKit-парсинг SMILES -- formula вже є
    готовим атрибутом кожного вузла графа (chemdata.molecule.normalize_smiles
    рахує і зберігає його при імпорті), тож pair_carbon_ratio (нижче,
    graph_builder.py) обчислюється практично безкоштовно для КОЖНОГО з
    мільйонів ребер під час побудови графа -- на відміну від
    heavy_atom_count/element_counts вище, які потребують окремого,
    кешованого RDKit-проходу.

    Обережно з формулами хлору/кальцію/міді тощо (Cl, Ca, Cr, Co, Cs, Cu)
    -- вони теж починаються з "C", але не є вуглецем: регулярний вираз
    вимагає, щоб після "C" НЕ йшла інша мала літера."""
    if not formula:
        return None
    m = re.search(r"C(?![a-z])(\d*)", formula)
    if not m:
        return 0
    return int(m.group(1)) if m.group(1) else 1


def element_counts(smiles: Optional[str], elements=CONSERVABLE_ELEMENTS) -> Dict[str, int]:
    """Кількість атомів кожного з elements у молекулі (0, якщо немає)."""
    counts = {e: 0 for e in elements}
    if not smiles:
        return counts
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return counts
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in counts:
            counts[sym] += 1
    return counts


def compute_hard_block_nodes(
    graph: nx.MultiDiGraph, min_heavy_atoms: int = 2, progress_every: Optional[int] = 200_000,
) -> Set[int]:
    """Thin wrapper around is_blocked_intermediate (below), which holds
    the single definition of "disqualified intermediate node" (a bare
    ion/atom with fewer than min_heavy_atoms heavy atoms, or a SMILES
    in SOLVENT_BLACKLIST_SMILES). This function only builds the set of
    graph nodes for which that is True.

    Source/target exemption is NOT applied here -- this function has no
    knowledge of a specific query, since the result is cached globally
    on the graph (get_or_compute_hard_block_nodes). Exemption happens
    at query time instead (`hard_block_nodes - {source, target}` in
    chemsearch/pathfinder.py).

    Reads the inchikey directly from the node's existing graph
    attribute (`data.get("inchikey")`, set by build_graph) to avoid
    recomputing InChI (more expensive than a plain MolFromSmiles) for
    every one of the graph's ~1.58M nodes -- see the `inchikey`
    parameter of is_blocked_intermediate.

    This is a ONE-TIME, HEAVY pass (RDKit parsing of every molecule in
    the graph -- takes real time at millions of nodes, hence
    progress_every). It must be cached (get_or_compute_hard_block_nodes)
    and persisted with the graph (cli.ensure_graph re-saves the graph
    after computing this cache) so this pass isn't repeated on every
    program run."""
    if graph.number_of_nodes() == 0:
        return set()

    blocked = set()
    n_nodes = graph.number_of_nodes()
    if progress_every:
        print(f"    [ChemGraph] Перевіряю {n_nodes:,} речовин на заборонені "
              f"іони/розчинники (Hard Block)...".replace(",", " "))
    for i, (node_id, data) in enumerate(graph.nodes(data=True), start=1):
        if is_blocked_intermediate(
            data.get("smiles"), min_heavy_atoms=min_heavy_atoms, inchikey=data.get("inchikey"),
        ):
            blocked.add(node_id)
        if progress_every and i % progress_every == 0:
            print(f"    ... перевірено: {i:,}/{n_nodes:,}".replace(",", " "))
    return blocked


def _blacklist_signature() -> int:
    """The hard-block node cache is stored on the graph itself
    (graph.graph["_hard_block_nodes"], persisted with graph.pkl --
    save_graph/load_graph, chemgraph/graph_builder.py) and keyed by
    n_nodes alone. Extending SOLVENT_BLACKLIST_SMILES adds or removes
    no graph nodes, so an n_nodes-only cache key would silently treat a
    stale cache as valid and keep returning the blocklist computed
    before the blacklist changed, even after the code was updated --
    until someone manually rebuilds the graph
    (`python manage.py rebuild-graph`). Including
    len(SOLVENT_BLACKLIST_SMILES) in the cache signature means any
    future change to the list automatically invalidates the old cache,
    without relying on remembering to rebuild the graph by hand."""
    return len(SOLVENT_BLACKLIST_SMILES)


def get_or_compute_hard_block_nodes(
    graph: nx.MultiDiGraph, min_heavy_atoms: int = 2, progress_every: Optional[int] = 200_000,
) -> Set[int]:
    # "n_nodes" залишається в кеш-словнику (НЕ лише всередині "sig") навмисно:
    # chempath.cli.ChemPathApp.ensure_graph має ВЛАСНУ, окрему перевірку
    # cache_was_complete = ... c.get("n_nodes") == n_nodes ... для ВСІХ
    # чотирьох кешів графа одразу (hub_nodes/hub_scores/hard_block_nodes/
    # element_counts) -- вона вирішує, чи друкувати "Обчислюю допоміжні
    # кеші" і чи пересохраняти граф. Якби тут лишився ЛИШЕ "sig", той
    # зовнішній `.get("n_nodes")` завжди повертав би None й ніколи не
    # збігався з n_nodes -- граф пересохранявся б (і повідомлення
    # друкувалось би) на КОЖЕН запуск програми назавжди, а не один раз
    # після оновлення blacklist.
    n_nodes = graph.number_of_nodes()
    sig = (n_nodes, min_heavy_atoms, _blacklist_signature())
    cache = graph.graph.get("_hard_block_nodes")
    if cache is not None and cache.get("sig") == sig:
        return cache["nodes"]
    nodes = compute_hard_block_nodes(graph, min_heavy_atoms=min_heavy_atoms, progress_every=progress_every)
    # built_at/n_edges are purely informational (they don't affect
    # sig/cache validity) -- the "Statistics" menu item displays them as
    # the stop-node cache's build date, so it's visible that the cache
    # comes from a specific build run rather than out of nowhere.
    graph.graph["_hard_block_nodes"] = {
        "n_nodes": n_nodes, "sig": sig, "nodes": nodes,
        "n_edges": graph.number_of_edges(),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return nodes


def load_hard_block_nodes_cached(
    graph: nx.MultiDiGraph, min_heavy_atoms: int = 2,
) -> "tuple[Set[int], str]":
    """Safe reader of the hard_block_nodes cache for a normal search
    startup -- UNLIKE get_or_compute_hard_block_nodes above, this
    function NEVER calls compute_hard_block_nodes (an RDKit pass over
    every node in the graph -- real minutes at ~1.58M nodes, which
    would print progress on every single run if the heavy function
    were called at normal startup). Recomputation happens ONLY through
    get_or_compute_hard_block_nodes/compute_hard_block_nodes, and is
    invoked only from a build context: chempath.cli.ChemPathApp.
    ensure_graph(force_rebuild=True) (a build/admin action, run via
    `python manage.py rebuild-graph`) on a freshly built graph (first
    run, no graph.pkl yet), or scripts/build_pipeline.py. A normal
    startup (ensure_graph(force_rebuild=False) on an already-saved
    graph) calls ONLY this function.

    Returns (nodes, status):
      "fresh"   -- the signature (n_nodes, min_heavy_atoms,
                   SOLVENT_BLACKLIST_SMILES) matches what was saved
                   with the graph at the last build -- the cache
                   matches the current code and the current database
                   exactly.
      "stale"   -- a cache exists, but the signature doesn't match (the
                   graph or SOLVENT_BLACKLIST_SMILES changed since the
                   last build) -- returns the OLD node set as-is (it
                   still blocks most of the same entries) instead of
                   silently doing a full rescan on startup -- the
                   caller should tell the user to rebuild the graph
                   (`python manage.py rebuild-graph`) rather than
                   recomputing on its own.
      "missing" -- no cache exists yet (the graph has never gone
                   through a build context) -- returns an empty set (it
                   does NOT compute on the fly; hard-block simply
                   doesn't apply until the user runs
                   `python manage.py rebuild-graph`)."""
    cache = graph.graph.get("_hard_block_nodes")
    if cache is None:
        return set(), "missing"
    sig = (graph.number_of_nodes(), min_heavy_atoms, _blacklist_signature())
    status = "fresh" if cache.get("sig") == sig else "stale"
    return cache.get("nodes", set()), status


def compute_element_counts_all(
    graph: nx.MultiDiGraph, elements=CONSERVABLE_ELEMENTS, progress_every: Optional[int] = 200_000,
) -> Dict[int, Dict[str, int]]:
    """Рахує element_counts ОДИН РАЗ для кожного вузла графа (а не
    заново при кожному пошуковому запиті -- на мільйонах молекул RDKit-
    парсинг усього графа на кожен запит неприйнятно повільний). Кешується
    на самому графі через get_or_compute_element_counts, аналогічно до
    hub_scores/hard_block_nodes -- і, як і вони, персистується разом із
    графом (див. save_graph у cli.ensure_graph), щоб не повторюватись
    щоразу при запуску програми."""
    n_nodes = graph.number_of_nodes()
    if progress_every:
        elements_str = "/".join(elements)
        print(f"    [ChemGraph] Рахую вміст гетероатомів ({elements_str}) для "
              f"{n_nodes:,} речовин...".replace(",", " "))
    counts = {}
    for i, (node_id, data) in enumerate(graph.nodes(data=True), start=1):
        counts[node_id] = element_counts(data.get("smiles"), elements=elements)
        if progress_every and i % progress_every == 0:
            print(f"    ... пораховано: {i:,}/{n_nodes:,}".replace(",", " "))
    return counts


def get_or_compute_element_counts(
    graph: nx.MultiDiGraph, elements=CONSERVABLE_ELEMENTS, progress_every: Optional[int] = 200_000,
) -> Dict[int, Dict[str, int]]:
    cache = graph.graph.get("_element_counts")
    if cache is not None and cache.get("n_nodes") == graph.number_of_nodes():
        return cache["counts"]
    counts = compute_element_counts_all(graph, elements=elements, progress_every=progress_every)
    graph.graph["_element_counts"] = {"n_nodes": graph.number_of_nodes(), "counts": counts}
    return counts


def conserved_elements_for_query(
    graph: nx.MultiDiGraph, source: int, target: int,
    element_counts_all: Optional[Dict[int, Dict[str, int]]] = None,
) -> Set[str]:
    """Які з CONSERVABLE_ELEMENTS присутні і в джерелі, і в цілі запиту --
    для НИХ (і лише них) проміжні вузли повинні зберігати принаймні
    1 атом. Якщо джерело чи ціль самі не містять азоту/сірки/фосфору,
    вимагати цього від проміжних речовин безглуздо (звичайне
    перетворення без цих елементів). Приймає ОПЦІЙНО вже порахований
    element_counts_all (get_or_compute_element_counts) -- якщо не
    передано, рахує лише для двох вузлів (дешево)."""
    if source not in graph.nodes or target not in graph.nodes:
        return set()
    if element_counts_all is not None:
        src_counts = element_counts_all.get(source, {})
        tgt_counts = element_counts_all.get(target, {})
    else:
        src_counts = element_counts(graph.nodes[source].get("smiles"))
        tgt_counts = element_counts(graph.nodes[target].get("smiles"))
    return {e for e in CONSERVABLE_ELEMENTS if src_counts.get(e, 0) > 0 and tgt_counts.get(e, 0) > 0}


def compute_element_loss_nodes(
    element_counts_all: Dict[int, Dict[str, int]], conserved_elements: Set[str],
) -> Set[int]:
    """Вузли, що ПОВНІСТЮ втрачають хоча б один з conserved_elements
    (0 атомів даного елемента) -- кандидати на штраф/блокування для
    ЦІЄЇ КОНКРЕТНОЇ пари запиту. Чиста робота зі словником (без жодного
    нового RDKit-парсингу -- element_counts_all вже пораховано й
    закешовано заздалегідь через get_or_compute_element_counts)."""
    if not conserved_elements:
        return set()
    return {
        node_id for node_id, counts in element_counts_all.items()
        if any(counts.get(e, 0) == 0 for e in conserved_elements)
    }


def inorganic_intermediate_block_nodes_for_query(
    graph: nx.MultiDiGraph, source: int, target: int, max_intermediate_carbons: int = 2,
) -> Set[int]:
    """For a purely inorganic query (e.g. iron -> iron oxide), search can
    otherwise wander through unrelated organic "detours" (alcohols,
    phosphites, etc.) that never occur in real inorganic synthesis. If
    both the source and target of the query are INORGANIC (formula has
    no carbon at all, carbon_count==0), returns the set of graph nodes
    with carbon_count > max_intermediate_carbons -- these cannot be an
    intermediate step for THIS QUERY (salts/oxides/hydroxides/simple
    acids with <=2 carbons, e.g. a carbonate ion, are still allowed --
    only genuinely organic molecules are excluded). For any query where
    the source or target contains carbon, returns an EMPTY set -- this
    constraint intentionally applies only to purely inorganic searches,
    not as a general rule.

    Computed live on the graph's nodes (just a regex over the existing
    "formula" attribute, no RDKit parsing -- like pair_carbon_ratio) --
    cheap enough even at millions of nodes, so it is NOT cached
    separately (unlike hard_block_nodes/hub_scores, which depend only
    on the graph as a whole, not on a specific query)."""
    if source not in graph.nodes or target not in graph.nodes:
        return set()
    c_source = carbon_count_from_formula(graph.nodes[source].get("formula"))
    c_target = carbon_count_from_formula(graph.nodes[target].get("formula"))
    if c_source != 0 or c_target != 0:
        return set()

    blocked = set()
    for node_id, data in graph.nodes(data=True):
        c = carbon_count_from_formula(data.get("formula"))
        if c is not None and c > max_intermediate_carbons:
            blocked.add(node_id)
    return blocked


def is_blocked_intermediate(
    smiles: Optional[str],
    source_smiles: Optional[str] = None,
    target_smiles: Optional[str] = None,
    min_heavy_atoms: int = 2,
    *,
    inchikey: Optional[str] = None,
) -> bool:
    """The single definition of "disqualified intermediate node" used
    throughout the codebase: a bare ion/atom (fewer than
    min_heavy_atoms heavy atoms), or presence in
    SOLVENT_BLACKLIST_SMILES. Called from (a) compute_hard_block_nodes,
    which just builds the set of graph nodes for which this is True;
    (b) chemvalidate/oracles.py (blacklisted_intermediate); (c)
    directly from unit tests, where it's convenient to check "would
    this SMILES be blocked" without building a graph.

    inchikey (optional): if the caller already has a computed InChIKey
    (e.g. from a graph node attribute), pass it directly instead of
    calling try_normalize_smiles(smiles) again, which additionally
    computes InChI (more expensive than a plain MolFromSmiles) --
    matters when this function is called on every one of the graph's
    ~1.58M nodes (compute_hard_block_nodes). The heavy-atom check below
    still goes through smiles directly -- no precomputed value for it
    is stored on the node.

    Same exemption principle used throughout this module: if smiles is
    itself the query's source or target molecule (matched by literal
    SMILES or by InChIKey after normalization, so different SMILES
    spellings of the same molecule don't slip past the exemption), the
    check does not apply -- the user may be explicitly searching for a
    route to/from that molecule (e.g. a query "something -> CO2" for a
    combustion reaction)."""
    if not smiles:
        return False
    if smiles == source_smiles or smiles == target_smiles:
        return False

    key = inchikey
    if key is None:
        mol = try_normalize_smiles(smiles)
        if mol is None:
            return False
        key = mol.inchikey

    if source_smiles:
        src = try_normalize_smiles(source_smiles)
        if src is not None and key == src.inchikey:
            return False
    if target_smiles:
        tgt = try_normalize_smiles(target_smiles)
        if tgt is not None and key == tgt.inchikey:
            return False

    if key in _solvent_blacklist_inchikeys():
        return True

    n_heavy = heavy_atom_count(smiles)
    if n_heavy is not None and n_heavy < min_heavy_atoms:
        return True

    return False


def target_analog_nodes_for_query(embedding_index, target_id: int, threshold: float = 0.6) -> Set[int]:
    """Nodes that are nearly structurally identical to the query's
    target molecule ("same scaffold ± a minor difference, e.g. a
    halogen"), excluding the target itself. Without this check, the
    target or a close analog of it can end up used as a REACTANT of an
    intermediate step, as if it had already been produced earlier in
    the very chain meant to lead to it.

    Uses EmbeddingIndex.structural_analogs (pure fingerprint Tanimoto
    similarity, with no neural component -- "structural scaffold"
    rather than "learned" closeness) -- one call per search query,
    about 0.4s on 1.58M molecules thanks to bitwise packing, so it's
    cheap enough to compute live for every query rather than precompute
    and cache (unlike hub detection/hard_block, which don't depend on
    the specific query)."""
    if embedding_index is None:
        return set()
    return embedding_index.structural_analogs(target_id, threshold=threshold)


# Detects the pattern "aldehyde + bare '[O]' -> ester". A route like
# "ethanol + benzaldehyde + [O] -> ester" can otherwise compete with
# (and sometimes outscore) the correct Fischer esterification route
# "ethanol + benzoic acid -> ester". "[O]" is NOT a real oxidant
# (KMnO4/CrO3-PCC/H2O2/NaOCl, etc.) -- it's an artifact of incomplete
# agent annotation in the raw ORD/USPTO data: a bare oxygen atom symbol
# with no actual reagent behind it. An "aldehyde -> ester" transformation
# attributed to this "agent" is chemically unsubstantiated and almost
# certainly a bad record.
#
# Intentionally narrow in scope: this is NOT a new global ChemRank
# weight, and NOT a general ban on DirectPathBonus for single-step
# esterifications -- ordinary direct esterifications without a "[O]"
# agent (e.g. ethanol + acetic acid -> ethyl acetate) are unaffected.
# The condition only fires on the exact pattern "product is an ester,
# one reactant is literally '[O]', the other reactant is an aldehyde"
# -- a narrow, targeted veto rather than a redefinition of the
# alpha..theta weights or eta_direct_path_bonus_min_constraints.
#
# Used by chemrank.scoring.score_path to suppress DirectPathBonus for
# this pattern. Lives here (chemgraph) rather than in chemrank so other
# modules can import it without importing chemrank.
_BARE_OXYGEN_AGENT_SMILES = "[O]"
_ALDEHYDE_SMARTS = "[CX3H1](=O)[#6]"
_FORMALDEHYDE_SMARTS = "[CX3H2]=O"
_ESTER_SMARTS = "[CX3](=O)[OX2H0][#6]"
_ANHYDRIDE_SMARTS = "[CX3](=O)[OX2][CX3](=O)"


def _smarts_matches_any(smiles_list, smarts: str) -> bool:
    pat = Chem.MolFromSmarts(smarts)
    if pat is None:
        return False
    for smi in smiles_list:
        if not smi:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is not None and m.HasSubstructMatch(pat):
            return True
    return False


def is_bare_oxidant_ester_from_aldehyde(reaction, repo) -> bool:
    """True лише для ТОЧНОГО патерну "альдегід + голий '[O]' -> естер"
    (див. докстрінг вище). reaction -- StoredReaction (chemstorage.
    repository), repo -- ChemRepository (для reactant_ids/product_ids ->
    SMILES). Гіпотези (is_hypothesis) НІКОЛИ не підпадають -- вони й так
    обмежені hypothesis_layer_cap/DirectPathBonus-гейтом на n_steps==1
    окремо; ця перевірка -- лише для РЕАЛЬНИХ (FACT/TEMPLATE) реакцій із
    сирих даних."""
    if reaction is None or reaction.is_hypothesis:
        return False

    reactant_smiles = []
    for mid in reaction.reactant_ids:
        mol = repo.get_molecule_by_id(mid)
        if mol is not None:
            reactant_smiles.append(mol.smiles)

    if _BARE_OXYGEN_AGENT_SMILES not in reactant_smiles:
        return False

    other_reactants = [s for s in reactant_smiles if s != _BARE_OXYGEN_AGENT_SMILES]
    has_aldehyde = (
        _smarts_matches_any(other_reactants, _ALDEHYDE_SMARTS)
        or _smarts_matches_any(other_reactants, _FORMALDEHYDE_SMARTS)
    )
    if not has_aldehyde:
        return False

    product_smiles = []
    for pid in reaction.product_ids:
        mol = repo.get_molecule_by_id(pid)
        if mol is not None:
            product_smiles.append(mol.smiles)

    return _smarts_matches_any(product_smiles, _ESTER_SMARTS) or _smarts_matches_any(
        product_smiles, _ANHYDRIDE_SMARTS
    )
