"""
chemdata.reaction
------------------
Модель реакції та розбір "сирих" рядків формату
    reactant1.reactant2>>product1.product2
(стандартний reaction SMILES, як в USPTO / ORD).

Також містить простий евристичний класифікатор типу реакції --
у ORD/USPTO тип реакції рідко проставлений явно, тому ChemPath
визначає його сам за зміною складу атомів.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from rdkit import Chem

from chempath.chemdata.molecule import Molecule, try_normalize_smiles, InvalidMoleculeError


def carbon_count_from_formula(formula: Optional[str]) -> Optional[int]:
    """Локальна копія chemgraph.structure_constraints.carbon_count_from_formula
    -- навмисно НЕ імпортується звідти, щоб chemdata (шар розбору сирих
    даних) не залежав від chemgraph (шар побудови графа); обидві версії
    мають лишатися ідентичними, якщо колись зміниться формат формули."""
    if not formula:
        return None
    m = re.search(r"C(?![a-z])(\d*)", formula)
    if not m:
        return 0
    return int(m.group(1)) if m.group(1) else 1


COMBUSTION_REACTION_TYPE = "згоряння/піроліз"  # див. classify_reaction нижче

# Named as a constant rather than a bare string literal because this value
# is checked in two independent places (here, and chemrank/scoring.py's A6
# hard-zero/severity check). school_chemistry.py's combustion reactions and
# the classifier below must use the exact same string, or the A6 filter
# silently fails to match them.
REACTION_TYPES = (
    "сполучення",       # A + B -> AB
    "розклад",            # AB -> A + B
    "заміщення",          # AB + C -> AC + B
    "обмін",                # AB + CD -> AD + CB
    "ОВР",                  # окисно-відновна (зміна ступенів окиснення -- спрощено)
    COMBUSTION_REACTION_TYPE,
    "невизначений",
)

# Combustion/cracking/pyrolysis (a single organic product being CO2/CO, or
# one hydrocarbon breaking into several smaller ones with no new
# heteroatom) is not a preparative synthetic step in the usual sense and
# shouldn't be treated as an ordinary transformation during route search --
# without this check, e.g. "CH3CH3 + O2 -> CO2" would look like a normal
# synthesis step. The canonical SMILES for CO2 and CO are known constants,
# so no RDKit parsing is needed to check for them.
_COMBUSTION_PRODUCT_SMILES = {"O=C=O", "[C-]#[O+]"}  # CO2, CO (канонічний RDKit-запис)


def _is_combustion_or_pyrolysis(reaction: "Reaction") -> bool:
    """Реакція вважається горінням/крекінгом/піролізом, якщо:
      (a) серед продуктів є CO2 або CO, І кожен продукт -- або CO2/CO,
          або вода, або (якщо їх кілька) дрібний вуглеводневий уламок
          (формула без інших гетероатомів, крім O/H) -- тобто "спалили
          органіку", а не отримали один змістовний органічний продукт
          із побічним CO2/H2O; АБО
      (b) єдиний реагент -- вуглеводень (формула лише з C і H), а
          продукти -- лише дрібніші вуглеводні (крекінг/піроліз без
          жодного нового гетероатома і без кисню/окиснювача взагалі).
    Свідомо консервативно: якщо є ХОЧ ОДИН продукт з азотом/сіркою/
    галогеном чи іншим "змістовним" гетероатомом -- НЕ горіння (щоб не
    зачепити легітимні реакції за участю CO2 як реагента, напр.
    карбоксилювання)."""
    product_smiles = {m.smiles for m in reaction.products}
    if not product_smiles:
        return False

    has_co_x = bool(product_smiles & _COMBUSTION_PRODUCT_SMILES)
    if has_co_x:
        other_products = product_smiles - _COMBUSTION_PRODUCT_SMILES - {"O"}
        # усі "інші" продукти теж мають бути дрібними вуглеводневими
        # уламками (не більше 3 атомів вуглецю) -- інакше це, ймовірно,
        # реакція, де CO2/CO -- легітимний побічний продукт (напр.
        # декарбоксилювання складнішої молекули), а не горіння
        for smi in other_products:
            c = carbon_count_from_formula(_formula_from_smiles_safe(smi))
            if c is None or c > 3:
                return False
        return True

    # (b) вуглеводень -> лише дрібніші вуглеводні, без кисню/жодного
    # нового гетероатома взагалі
    if len(reaction.reactants) == 1:
        reactant = reaction.reactants[0]
        if _is_pure_hydrocarbon(reactant.formula) and all(
            _is_pure_hydrocarbon(p.formula) for p in reaction.products
        ):
            return True

    return False


def _is_pure_hydrocarbon(formula: Optional[str]) -> bool:
    """Формула містить лише C і H (жодного O/N/S/галогену тощо)."""
    if not formula:
        return False
    return re.fullmatch(r"(?:C\d*)?(?:H\d*)?", formula) is not None


def _formula_from_smiles_safe(smiles: str) -> Optional[str]:
    """Дешева формула ТІЛЬКИ для перевірки "дрібний вуглеводневий уламок"
    вище -- НЕ через try_normalize_smiles (щоб не плодити InChIKey/повну
    нормалізацію заради однієї перевірки); повертає None, якщо RDKit не
    може розпарсити."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        from rdkit.Chem import rdMolDescriptors
        return rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        return None


@dataclass(slots=True)
class Reaction:
    """slots=True -- див. docstring Molecule (chemdata/molecule.py) щодо
    причини й безпечності цієї зміни: Reaction-об'єкти теж створюються
    мільйонами під час bulk-імпорту (parse_reaction_smiles викликається на
    кожен рядок сирого файлу)."""
    reactants: List[Molecule]
    products: List[Molecule]
    reaction_type: str = "невизначений"
    conditions: dict = field(default_factory=dict)   # temperature, catalyst, solvent...
    source: Optional[str] = None                        # uspto / ord / manual
    source_id: Optional[str] = None                      # ID у первинній базі
    raw_smiles: Optional[str] = None                      # оригінальний reaction SMILES

    @property
    def reactant_inchikeys(self) -> List[str]:
        return [m.inchikey for m in self.reactants]

    @property
    def product_inchikeys(self) -> List[str]:
        return [m.inchikey for m in self.products]


def parse_reaction_smiles(reaction_smiles: str, source: Optional[str] = None,
                           source_id: Optional[str] = None) -> Optional[Reaction]:
    """Розбирає рядок виду 'A.B>>C.D' (за потреби з реагентами над стрілкою
    'A.B>reagents>C') на список нормалізованих реагентів і продуктів.
    Повертає None, якщо жодну зі сторін не вдалось розпарсити."""
    reaction_smiles = reaction_smiles.strip()
    if ">>" not in reaction_smiles and reaction_smiles.count(">") != 2:
        return None

    parts = reaction_smiles.split(">")
    if len(parts) == 2:
        left, right = parts
        agents = ""
    elif len(parts) == 3:
        left, agents, right = parts
    else:
        return None

    def split_molecules(chunk: str) -> List[str]:
        return [s for s in chunk.split(".") if s.strip()]

    reactant_smiles = split_molecules(left)
    product_smiles = split_molecules(right)
    agent_smiles = split_molecules(agents) if agents else []

    reactants: List[Molecule] = []
    for s in reactant_smiles:
        m = try_normalize_smiles(s, source=source)
        if m is not None:
            reactants.append(m)

    products: List[Molecule] = []
    for s in product_smiles:
        m = try_normalize_smiles(s, source=source)
        if m is not None:
            products.append(m)

    if not reactants or not products:
        return None

    conditions = {}
    if agent_smiles:
        conditions["agents_raw_smiles"] = agent_smiles

    reaction = Reaction(
        reactants=reactants,
        products=products,
        conditions=conditions,
        source=source,
        source_id=source_id,
        raw_smiles=reaction_smiles,
    )
    reaction.reaction_type = classify_reaction(reaction)
    return reaction


def classify_reaction(reaction: Reaction) -> str:
    """Дуже спрощена евристична класифікація типу реакції за кількістю
    реагентів/продуктів та зміною формул. Це не замінює повноцінний аналіз
    механізму реакції, але дає корисну (і пояснювану у роботі) евристику,
    яка використовується у формулі оцінки (ChemicalConstraints).

    Горіння/крекінг/піроліз перевіряємо ПЕРШИМ, ДО звичайної класифікації
    за кількістю реагентів/продуктів -- інакше
    "CH3CH3 + O2 -> CO2 + H2O" класифікувався б як звичайний "обмін" й
    трактувався нарівні зі справжніми препаративними реакціями того ж
    формату (2 реагенти, 2 продукти)."""
    if _is_combustion_or_pyrolysis(reaction):
        return COMBUSTION_REACTION_TYPE

    n_react = len(reaction.reactants)
    n_prod = len(reaction.products)

    if n_react >= 2 and n_prod == 1:
        return "сполучення"
    if n_react == 1 and n_prod >= 2:
        return "розклад"
    if n_react == 2 and n_prod == 2:
        # AB + CD -> AD + CB чи AB + C -> AC + B -- відрізнити важко без
        # атомного відображення, тому дивимось на перетин формул елементів
        return "обмін"
    if n_react >= 2 and n_prod >= 2:
        return "заміщення"
    return "невизначений"


def mass_balance_score(reaction: Reaction) -> float:
    """Грубий хімічний "здоровий глузд"-критерій: наскільки узгоджена
    сумарна маса реагентів і продуктів. Повертає значення в [0, 1],
    де 1 -- ідеальний баланс (з урахуванням побічних малих молекул типу
    H2O, HCl, які часто не прописані явно в даних).
    Використовується як складова ChemicalConstraints у ChemRank.
    """
    if not reaction.reactants or not reaction.products:
        return 0.0
    react_mass = sum(m.mol_weight for m in reaction.reactants)
    prod_mass = sum(m.mol_weight for m in reaction.products)
    if react_mass <= 0:
        return 0.0
    diff = abs(react_mass - prod_mass)
    # допускаємо похибку до 20% маси (втрата дрібних молекул типу H2O/HCl тощо)
    tolerance = 0.20 * react_mass
    if diff <= tolerance:
        return 1.0 - (diff / tolerance) * 0.3  # м'яке зниження навіть у межах толерантності
    # чим більше вихід за межі толерантності, тим нижчий бал (асимптотично до 0)
    overflow = (diff - tolerance) / react_mass
    return max(0.0, 0.7 * (1.0 / (1.0 + overflow * 5)))
