"""chemembedding.embedding_store: similarity of molecules from precomputed vectors.

Two vectors per molecule are stored in the data bundle:
  * Morgan fingerprint, 2048 bits (radius 2)  -> Tanimoto coefficient T;
  * 64-dimensional autoencoder vector         -> cosine of two vectors.
Similarity of two molecules (thesis, formula 3.2):
    sim = (1 - w) * T + w * (cosine + 1) / 2,   w = embedding.blend_weight.

The fingerprints are kept bit-packed (256 bytes per molecule) to save memory.
Training of the autoencoder is not part of this version: the vectors are read as they are.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_BLOCK_ROWS = 1 << 17


class EmbeddingFileError(RuntimeError):
    """The .npz files do not contain what the program needs."""


# --- Tanimoto on bit-packed fingerprints ------------------------------------------------
def _popcount(arr: np.ndarray) -> np.ndarray:
    """Number of set bits in every byte (np.bitwise_count where available, a lookup table otherwise)."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(arr)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
    return table[arr]


def pack_fingerprints(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(n, 2048) 0/1 matrix -> (n, 256) packed bytes and the number of set bits per row."""
    packed = np.empty((matrix.shape[0], (matrix.shape[1] + 7) // 8), dtype=np.uint8)
    row_sums = np.empty(matrix.shape[0], dtype=np.int32)
    for start in range(0, matrix.shape[0], _BLOCK_ROWS):
        block = matrix[start:start + _BLOCK_ROWS].astype(bool)
        packed[start:start + _BLOCK_ROWS] = np.packbits(block, axis=1)
        row_sums[start:start + _BLOCK_ROWS] = block.sum(axis=1, dtype=np.int32)
    return packed, row_sums


def tanimoto_packed(packed_a: np.ndarray, sum_a: int, packed_b: np.ndarray, sum_b: int) -> float:
    """Tanimoto coefficient of two packed fingerprints: |A and B| / |A or B|."""
    intersection = int(_popcount(np.bitwise_and(packed_a, packed_b)).sum())
    union = sum_a + sum_b - intersection
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def bulk_tanimoto_packed(
    packed_query: np.ndarray, sum_query: int, packed_matrix: np.ndarray, row_sums: np.ndarray,
) -> np.ndarray:
    """Tanimoto coefficient of one fingerprint against all rows."""
    n_rows = packed_matrix.shape[0]
    intersection = np.empty(n_rows, dtype=np.int32)
    for start in range(0, n_rows, _BLOCK_ROWS):
        block = packed_matrix[start:start + _BLOCK_ROWS]
        intersection[start:start + _BLOCK_ROWS] = _popcount(
            np.bitwise_and(block, packed_query)
        ).sum(axis=1, dtype=np.int32)
    union = row_sums + sum_query - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        sims = np.where(union > 0, intersection / np.maximum(union, 1), 0.0)
    return sims.astype(float)


# --- cosine of autoencoder vectors ------------------------------------------------------
def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Scales every row to unit length (the 1e-8 term avoids division by zero for all-zero rows)."""
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)


def cosine_to_all(query: np.ndarray, matrix_norm: np.ndarray) -> np.ndarray:
    """Cosine of one vector against all rows of an already row-normalised matrix."""
    query_norm = query / (np.linalg.norm(query) + 1e-8)
    return matrix_norm @ query_norm


@dataclass
class EmbeddingIndex:
    """Fingerprints and autoencoder vectors of all molecules, with the similarity queries ChemPredict needs.

    Row i of every array belongs to the molecule `ids[i]`.
    """

    ids: List[int]                      # molecule ids, one per row
    id_to_row: Dict[int, int]
    packed: np.ndarray                  # bit-packed fingerprints
    row_sums: np.ndarray                # set bits per fingerprint
    neural_matrix: np.ndarray           # autoencoder vectors
    neural_normed: np.ndarray           # the same vectors scaled to unit length
    blend_weight: float

    def fingerprint_similarity(self, mol_id_a: int, mol_id_b: int) -> float:
        """Tanimoto coefficient (the structural part of the similarity)."""
        row_a = self.id_to_row.get(mol_id_a)
        row_b = self.id_to_row.get(mol_id_b)
        if row_a is None or row_b is None:
            return 0.0
        return tanimoto_packed(self.packed[row_a], int(self.row_sums[row_a]),
                               self.packed[row_b], int(self.row_sums[row_b]))

    def similarity(self, mol_id_a: int, mol_id_b: int) -> float:
        """Blended similarity of two molecules (formula 3.2)."""
        row_a = self.id_to_row.get(mol_id_a)
        row_b = self.id_to_row.get(mol_id_b)
        if row_a is None or row_b is None:
            return 0.0
        tanimoto = self.fingerprint_similarity(mol_id_a, mol_id_b)
        cosine = float(cosine_to_all(self.neural_matrix[row_a], normalize_rows(self.neural_matrix[row_b][None, :]))[0])
        cosine01 = (cosine + 1) / 2
        return (1 - self.blend_weight) * tanimoto + self.blend_weight * cosine01

    def structural_analogs(self, mol_id: int, threshold: float = 0.85) -> set:
        """Ids of molecules with Tanimoto >= threshold to the given one (itself excluded)."""
        row = self.id_to_row.get(mol_id)
        if row is None:
            return set()
        fp_sims = bulk_tanimoto_packed(self.packed[row], int(self.row_sums[row]), self.packed, self.row_sums)
        above = np.nonzero(fp_sims >= threshold)[0]
        return {self.ids[i] for i in above if self.ids[i] != mol_id}

    def nearest(self, mol_id: int, k: int = 8) -> List[Tuple[int, float]]:
        """The k molecules most similar to the given one (itself excluded), best first: (id, similarity)."""
        row = self.id_to_row.get(mol_id)
        if row is None:
            return []
        fp_sims = bulk_tanimoto_packed(self.packed[row], int(self.row_sums[row]), self.packed, self.row_sums)
        cos_sims = cosine_to_all(self.neural_matrix[row], self.neural_normed)
        cos_sims01 = (cos_sims + 1) / 2
        blended = (1 - self.blend_weight) * fp_sims + self.blend_weight * cos_sims01

        n_needed = min(len(blended), k + 1)
        if n_needed < len(blended):
            top_idx = np.argpartition(-blended, n_needed - 1)[:n_needed]
            top_idx = top_idx[np.argsort(-blended[top_idx])]
        else:
            top_idx = np.argsort(-blended)

        results = []
        for idx in top_idx:
            mid = self.ids[idx]
            if mid == mol_id:
                continue
            results.append((mid, float(blended[idx])))
            if len(results) >= k:
                break
        return results


def load_index(fingerprint_path: str | Path, neural_path: str | Path, blend_weight: float) -> EmbeddingIndex:
    """Reads fingerprints.npz and neural_embeddings.npz (both must exist and describe the same molecules)."""
    with np.load(fingerprint_path) as data:
        for name in ("ids", "fingerprints"):
            if name not in data.files:
                raise EmbeddingFileError(f"У {Path(fingerprint_path).name} немає масиву '{name}'.")
        ids = data["ids"]
        packed, row_sums = pack_fingerprints(data["fingerprints"])
    with np.load(neural_path) as data:
        if "embeddings" not in data.files:
            raise EmbeddingFileError(f"У {Path(neural_path).name} немає масиву 'embeddings'.")
        neural_matrix = data["embeddings"]

    if neural_matrix.shape[0] != packed.shape[0] or ids.shape[0] != packed.shape[0]:
        raise EmbeddingFileError(
            f"Розміри не збігаються: відбитків {packed.shape[0]}, векторів {neural_matrix.shape[0]}, id {ids.shape[0]}."
        )
    id_list = ids.tolist()
    return EmbeddingIndex(
        ids=id_list, id_to_row={mid: i for i, mid in enumerate(id_list)},
        packed=packed, row_sums=row_sums, neural_matrix=neural_matrix,
        neural_normed=normalize_rows(neural_matrix), blend_weight=blend_weight,
    )
