"""
chemembedding.descriptors
----------------------------
Physico-chemical molecular descriptors (RDKit) -- computed locally and
instantly, with no network calls.

Fetching richer descriptors from PubChem is not viable: PubChem caps
requests at ~5/s, while the autoencoder trains on ALL molecules in the
database at once (hundreds of thousands to millions) -- at that scale,
PubChem lookups would take weeks and turn training into a networking
problem rather than a computational one.

RDKit, by contrast, computes meaningful physico-chemical properties
locally and instantly (milliseconds per molecule, parallelizes the same
way as fingerprints). These descriptors -- LogP (lipophilicity), TPSA
(polar surface area), H-bond donor/acceptor counts, ring count, sp3
carbon fraction, etc. -- carry information that isn't directly present
in circular fingerprint bits (which encode only "which fragments are
present", not the molecule's overall polarity, shape, or flexibility).

The autoencoder (chemembedding/neural.py) trains on the CONCATENATION
of [binary fingerprint | normalized descriptors], combining local
structure (fingerprint) with global physico-chemical properties
(descriptors) in one vector. The autoencoder itself is unaware of this:
it just accepts a vector of arbitrary dimensionality.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

# Deliberately compact and interpretable set -- unlike, say, all ~200
# RDKit descriptors at once, most of which are mutually correlated and
# just add noise.
DESCRIPTOR_NAMES = [
    "MolLogP",            # ліпофільність (розчинність у жирах/воді)
    "TPSA",               # полярна поверхня молекули
    "NumHDonors",         # донори водневого зв'язку
    "NumHAcceptors",      # акцептори водневого зв'язку
    "NumRotatableBonds",  # гнучкість молекули
    "RingCount",          # кількість кілець
    "NumAromaticRings",   # кількість ароматичних кілець
    "FractionCSP3",       # частка sp3-вуглецю (тривимірність/"плоскість")
    "HeavyAtomCount",     # кількість важких атомів (розмір молекули)
    "NumHeteroatoms",     # кількість гетероатомів (N, O, S, галогени...)
]


def compute_descriptors(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(len(DESCRIPTOR_NAMES), dtype=np.float64)
    try:
        return np.array([
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            float(Descriptors.NumHDonors(mol)),
            float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
            float(rdMolDescriptors.CalcNumRings(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            Descriptors.FractionCSP3(mol),
            float(mol.GetNumHeavyAtoms()),
            float(rdMolDescriptors.CalcNumHeteroatoms(mol)),
        ], dtype=np.float64)
    except Exception:
        return np.zeros(len(DESCRIPTOR_NAMES), dtype=np.float64)


def _compute_descriptors_task(smiles: str) -> np.ndarray:
    return compute_descriptors(smiles)


def compute_descriptor_matrix(
    id_to_smiles: Dict[int, str], n_workers: Optional[int] = None,
) -> Tuple[List[int], np.ndarray]:
    """Те саме, що fingerprints.compute_fingerprint_matrix, але для
    фізико-хімічних дескрипторів. Паралелізовано так само (незалежна
    робота по молекулах)."""
    ids = list(id_to_smiles.keys())
    n_workers = n_workers if n_workers else (os.cpu_count() or 4)

    if n_workers <= 1 or len(ids) < 2000:
        matrix = np.zeros((len(ids), len(DESCRIPTOR_NAMES)), dtype=np.float64)
        for i, mid in enumerate(ids):
            matrix[i] = compute_descriptors(id_to_smiles[mid])
        return ids, matrix

    smiles_list = [id_to_smiles[mid] for mid in ids]
    matrix = np.zeros((len(ids), len(DESCRIPTOR_NAMES)), dtype=np.float64)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for i, desc in enumerate(executor.map(_compute_descriptors_task, smiles_list, chunksize=200)):
            matrix[i] = desc
    return ids, matrix


def normalize_descriptor_matrix(matrix: np.ndarray) -> np.ndarray:
    """Z-score нормалізація по колонці, потім стиснення в [0, 1] через
    сигмоїду -- щоб дескриптори (різні природні масштаби: TPSA ~0-150,
    FractionCSP3 ~0-1) не домінували чи не губились порівняно з бінарними
    (0/1) бітами фінгерпринта в одному векторі."""
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    z = (matrix - mean) / std
    return 1.0 / (1.0 + np.exp(-z))  # сигмоїда -> компактно в (0, 1), як і біти фінгерпринта
