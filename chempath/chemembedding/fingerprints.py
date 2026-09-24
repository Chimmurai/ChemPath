"""
chemembedding.fingerprints
-----------------------------
Класична (не-нейромережева) частина простору ембедингів: кругові
фінгерпринти Моргана (ECFP-подібні) + міра схожості Танімото.

Це "структурна схожість" (StructuralSimilarity) з формули оцінки
Score = ... + beta*StructuralSimilarity + ...
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

_MORGAN_GENERATORS: dict = {}


def _get_generator(radius: int, n_bits: int):
    key = (radius, n_bits)
    gen = _MORGAN_GENERATORS.get(key)
    if gen is None:
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        _MORGAN_GENERATORS[key] = gen
    return gen


def compute_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.uint8)
    fp = _get_generator(radius, n_bits).GetFingerprint(mol)
    arr = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def compute_fingerprint_matrix(
    id_to_smiles: Dict[int, str], radius: int = 2, n_bits: int = 2048,
    n_workers: Optional[int] = None,
) -> Tuple[List[int], np.ndarray]:
    """Повертає (список molecule_id у порядку рядків, матриця фінгерпринтів
    [n_molecules x n_bits]).

    Обчислення фінгерпринта кожної молекули незалежне від інших, тож при
    великій базі (сотні тисяч+ молекул) це паралелізується по процесах на
    всіх доступних ядрах -- для маленьких наборів (менше ~2000 молекул)
    залишається послідовним, щоб не платити за запуск процесів там, де
    це не дає жодної вигоди."""
    import os

    ids = list(id_to_smiles.keys())
    n_workers = n_workers if n_workers else (os.cpu_count() or 4)

    if n_workers <= 1 or len(ids) < 2000:
        matrix = np.zeros((len(ids), n_bits), dtype=np.uint8)
        for i, mid in enumerate(ids):
            matrix[i] = compute_fingerprint(id_to_smiles[mid], radius=radius, n_bits=n_bits)
        return ids, matrix

    from concurrent.futures import ProcessPoolExecutor
    smiles_list = [id_to_smiles[mid] for mid in ids]
    tasks = [(s, radius, n_bits) for s in smiles_list]
    matrix = np.zeros((len(ids), n_bits), dtype=np.uint8)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for i, fp in enumerate(executor.map(_compute_fingerprint_task, tasks, chunksize=200)):
            matrix[i] = fp
    return ids, matrix


def _compute_fingerprint_task(args) -> np.ndarray:
    smiles, radius, n_bits = args
    return compute_fingerprint(smiles, radius=radius, n_bits=n_bits)


def tanimoto_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    a = fp_a.astype(bool)
    b = fp_b.astype(bool)
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def _popcount(arr: np.ndarray) -> np.ndarray:
    """Підрахунок встановлених бітів -- використовує нативний
    np.bitwise_count (NumPy >= 2.0, дуже швидкий) з фолбеком на таблицю
    пошуку по байтах для старіших версій NumPy."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(arr)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
    return table[arr]


def pack_fingerprint_matrix(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Packs the binary fingerprint matrix into bits (np.packbits) and
    precomputes the per-row popcount, once, at index build/load time.

    Without this, bulk_tanimoto's `.astype(bool)` would run on the full
    matrix (1.58M x 2048 -- several GB of copying) on every single call
    to EmbeddingIndex.nearest(), and a ChemPredict reconstruction calls
    nearest() dozens of times per request. Packed bits use 8x less
    memory (256 bytes/molecule instead of 2048) and let the intersection
    be computed via bitwise AND + popcount instead of logical_and on the
    full matrix -- roughly 15-20x faster at scale (about 7-8s/call down
    to 0.4s/call on 1.58M molecules)."""
    bool_matrix = matrix.astype(bool)
    packed = np.packbits(bool_matrix, axis=1)
    row_sums = bool_matrix.sum(axis=1, dtype=np.int32)
    return packed, row_sums


def bulk_tanimoto_packed(
    packed_query: np.ndarray, sum_query: int,
    packed_matrix: np.ndarray, row_sums: np.ndarray,
) -> np.ndarray:
    """Векторизована Танімото-схожість запакованого query проти
    запакованої матриці -- див. pack_fingerprint_matrix. Математично
    ідентичний результат до bulk_tanimoto, але на порядок швидший на
    великих базах завдяки бітовим операціям замість логічних на повних
    (розпакованих) масивах."""
    anded = np.bitwise_and(packed_matrix, packed_query)
    intersection = _popcount(anded).sum(axis=1, dtype=np.int32)
    union = row_sums + sum_query - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(union > 0, intersection / np.maximum(union, 1), 0.0)
    return sims.astype(float)


def bulk_tanimoto(query_fp: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Векторизована Танімото-схожість query_fp проти кожного рядка matrix.
    Для повторюваних запитів проти ОДНІЄЇ Й ТІЄЇ Ж великої матриці (напр.
    EmbeddingIndex.nearest на мільйонах молекул) використовуйте
    pack_fingerprint_matrix + bulk_tanimoto_packed замість цієї функції --
    вона тут лишається для одноразових/дрібних порівнянь, де накладні
    витрати на попереднє пакування не виправдані."""
    query = query_fp.astype(bool)
    mat = matrix.astype(bool)
    intersection = np.logical_and(mat, query).sum(axis=1)
    union = np.logical_or(mat, query).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(union > 0, intersection / np.maximum(union, 1), 0.0)
    return sims.astype(float)


def top_k_similar(query_fp: np.ndarray, ids: List[int], matrix: np.ndarray,
                   k: int = 8, exclude_ids: set | None = None) -> List[Tuple[int, float]]:
    sims = bulk_tanimoto(query_fp, matrix)
    order = np.argsort(-sims)
    results = []
    exclude_ids = exclude_ids or set()
    for idx in order:
        mid = ids[idx]
        if mid in exclude_ids:
            continue
        results.append((mid, float(sims[idx])))
        if len(results) >= k:
            break
    return results
