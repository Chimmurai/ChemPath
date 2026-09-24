"""
chemembedding.embedding_store
--------------------------------
Об'єднує фінгерпринти (fingerprints.py) та нейро-ембединги (neural.py) в
єдиний зручний індекс EmbeddingIndex, з кешуванням на диск, щоб не
перераховувати все при кожному запуску.

EmbeddingSimilarity (з формули Score) рахується тут же -- як зважена
комбінація Tanimoto-схожості фінгерпринтів і косинусної схожості
нейро-ембедингів (вага задається embedding.neural.blend_weight у config.yaml).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from chempath.chemembedding import fingerprints as fp_module
from chempath.chemembedding import neural as neural_module
from chempath.chemembedding import descriptors as desc_module
from chempath.chemstorage.repository import ChemRepository


@dataclass
class EmbeddingIndex:
    ids: List[int]
    id_to_row: Dict[int, int]
    fingerprint_matrix: np.ndarray
    neural_matrix: Optional[np.ndarray]
    blend_weight: float
    # Запаковані у біти фінгерпринти + суми по рядках -- рахуються ОДИН
    # РАЗ у __post_init__ (не на кожен виклик nearest()), критичний фікс
    # продуктивності на великих базах -- див. fingerprints.pack_fingerprint_matrix.
    _packed_matrix: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    _row_sums: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._packed_matrix is None or self._row_sums is None:
            self._packed_matrix, self._row_sums = fp_module.pack_fingerprint_matrix(self.fingerprint_matrix)

    def fingerprint_similarity(self, mol_id_a: int, mol_id_b: int) -> float:
        """Pure structural (Tanimoto fingerprint) similarity, without the
        neural component. Kept separate from similarity() below so that
        StructuralSimilarity and EmbeddingSimilarity in chemrank.scoring
        are genuinely independent signals: fingerprint_similarity is the
        classical cheminformatics (topological) similarity, while
        similarity() blends in the learned neural embedding."""
        row_a = self.id_to_row.get(mol_id_a)
        row_b = self.id_to_row.get(mol_id_b)
        if row_a is None or row_b is None:
            return 0.0
        return fp_module.tanimoto_similarity(
            self.fingerprint_matrix[row_a], self.fingerprint_matrix[row_b]
        )

    def similarity(self, mol_id_a: int, mol_id_b: int) -> float:
        row_a = self.id_to_row.get(mol_id_a)
        row_b = self.id_to_row.get(mol_id_b)
        if row_a is None or row_b is None:
            return 0.0
        tanimoto = fp_module.tanimoto_similarity(
            self.fingerprint_matrix[row_a], self.fingerprint_matrix[row_b]
        )
        if self.neural_matrix is None:
            return tanimoto
        cosine = float(neural_module.cosine_similarity_matrix(
            self.neural_matrix[row_a], self.neural_matrix[row_b][None, :]
        )[0])
        cosine01 = (cosine + 1) / 2  # приводимо косинус з [-1,1] до [0,1]
        return (1 - self.blend_weight) * tanimoto + self.blend_weight * cosine01

    def structural_analogs(self, mol_id: int, threshold: float = 0.85, exclude_ids: Optional[set] = None) -> set:
        """All molecules with pure (no neural component) fingerprint
        Tanimoto similarity >= threshold to mol_id -- "same scaffold, ±
        a minor difference (e.g. a halogen)". Unlike nearest() (top-K,
        blended similarity), this returns the ENTIRE set of close
        structural analogs, not capped at some K -- needed for the
        query-scoped filter "the target or a close analog of it cannot
        be a reactant of an intermediate step" (see
        chemgraph.structure_constraints). Uses the same packed (bitwise)
        matrix as nearest() -- about 0.4s on 1.58M molecules, cheap
        enough to call once per search query."""
        row = self.id_to_row.get(mol_id)
        if row is None:
            return set()
        exclude_ids = set(exclude_ids or set())
        exclude_ids.add(mol_id)

        fp_sims = fp_module.bulk_tanimoto_packed(
            self._packed_matrix[row], int(self._row_sums[row]), self._packed_matrix, self._row_sums,
        )
        above = np.nonzero(fp_sims >= threshold)[0]
        return {self.ids[i] for i in above if self.ids[i] not in exclude_ids}

    def nearest(self, mol_id: int, k: int = 8, exclude_ids: Optional[set] = None) -> List[Tuple[int, float]]:
        """Топ-k найближчих молекул за змішаною (fingerprint + neural) схожістю."""
        row = self.id_to_row.get(mol_id)
        if row is None:
            return []
        exclude_ids = set(exclude_ids or set())
        exclude_ids.add(mol_id)

        fp_sims = fp_module.bulk_tanimoto_packed(
            self._packed_matrix[row], int(self._row_sums[row]), self._packed_matrix, self._row_sums,
        )
        if self.neural_matrix is not None:
            cos_sims = neural_module.cosine_similarity_matrix(
                self.neural_matrix[row], self.neural_matrix
            )
            cos_sims01 = (cos_sims + 1) / 2
            blended = (1 - self.blend_weight) * fp_sims + self.blend_weight * cos_sims01
        else:
            blended = fp_sims

        # top-(k + len(exclude)) через argpartition замість повного argsort --
        # не є домінуючим фактором (сама bulk_tanimoto_packed -- головний
        # виграш), але додатково трохи швидше на дуже великих матрицях і не
        # шкодить на малих.
        n_needed = min(len(blended), k + len(exclude_ids))
        if n_needed < len(blended):
            top_idx = np.argpartition(-blended, n_needed - 1)[:n_needed]
            top_idx = top_idx[np.argsort(-blended[top_idx])]
        else:
            top_idx = np.argsort(-blended)

        results = []
        for idx in top_idx:
            mid = self.ids[idx]
            if mid in exclude_ids:
                continue
            results.append((mid, float(blended[idx])))
            if len(results) >= k:
                break
        return results


def _build_reaction_pairs(repo: ChemRepository, id_to_row: Dict[int, int], verbose: bool = True) -> np.ndarray:
    """Готує масив [N, 2] РЯДКОВИХ індексів (реагент, продукт) з усіх
    РЕАЛЬНИХ (не-гіпотетичних) реакцій бази -- вхід для
    neural.train_reaction_aware_autoencoder. Для багатокомпонентних
    реакцій береться лише "головна" пара (найважчий реагент, найважчий
    продукт за mol_weight) -- той самий принцип, що й is_peripheral у
    chemgraph.graph_builder, щоб контрастивне тренування не вчилось на
    зашумлених парах "розчинник<->побічний продукт"."""
    reactions = repo.all_reactions()
    mol_weight_cache: Dict[int, float] = {}

    def _mw(mid: int) -> float:
        if mid not in mol_weight_cache:
            m = repo.get_molecule_by_id(mid)
            mol_weight_cache[mid] = (m.mol_weight if m is not None and m.mol_weight else 0.0)
        return mol_weight_cache[mid]

    pairs = []
    for r in reactions:
        if r.is_hypothesis or not r.reactant_ids or not r.product_ids:
            continue
        main_r = max(r.reactant_ids, key=_mw)
        main_p = max(r.product_ids, key=_mw)
        row_r = id_to_row.get(main_r)
        row_p = id_to_row.get(main_p)
        if row_r is not None and row_p is not None and row_r != row_p:
            pairs.append((row_r, row_p))

    if verbose:
        print(f"[ChemEmbedding] Зібрано {len(pairs):,} реальних пар реагент->продукт "
              f"для контрастивного тренування.".replace(",", " "))
    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    return np.array(pairs, dtype=np.int64)


def build_embedding_index(
    repo: ChemRepository,
    radius: int = 2,
    n_bits: int = 2048,
    train_neural: bool = True,
    hidden_dim: int = 256,
    latent_dim: int = 64,
    epochs: int = 40,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    blend_weight: float = 0.4,
    verbose: bool = True,
    n_workers: Optional[int] = None,
    use_physchem_descriptors: bool = True,
    reaction_aware: bool = True,
    contrastive_weight: float = 0.5,
    contrastive_margin: float = 0.3,
    checkpoint_path: Optional[str | Path] = None,
    checkpoint_every: int = 5,
    resume_from_checkpoint: bool = True,
    max_reaction_pairs_per_epoch: Optional[int] = 200_000,
) -> EmbeddingIndex:
    molecules = repo.all_molecules()
    id_to_smiles = {m.id: m.smiles for m in molecules}

    if verbose:
        print(f"[ChemEmbedding] Обчислюю фінгерпринти для {len(id_to_smiles)} молекул...")
    ids, fp_matrix = fp_module.compute_fingerprint_matrix(
        id_to_smiles, radius=radius, n_bits=n_bits, n_workers=n_workers,
    )
    id_to_row = {mid: i for i, mid in enumerate(ids)}

    # Вхід для автоенкодера -- фінгерпринт + (опційно) фізико-хімічні
    # дескриптори (LogP, TPSA, донори/акцептори Н-зв'язку, кільця...).
    # ВАЖЛИВО: fingerprint_matrix у EmbeddingIndex лишається ЧИСТО бінарним
    # (для коректної Tanimoto-схожості в similarity()/nearest()) --
    # дескриптори домішуються лише в те, на чому тренується нейромережа.
    autoencoder_input = fp_matrix.astype(np.float32)
    if use_physchem_descriptors and len(ids) > 0:
        if verbose:
            print(f"[ChemEmbedding] Обчислюю фізико-хімічні дескриптори "
                  f"({', '.join(desc_module.DESCRIPTOR_NAMES)})...")
        _, desc_matrix = desc_module.compute_descriptor_matrix(id_to_smiles, n_workers=n_workers)
        # переставляємо рядки descriptor matrix у той самий порядок ids, що й fp_matrix
        # (compute_descriptor_matrix і compute_fingerprint_matrix обидва йдуть по
        # dict.keys() в однаковому порядку Python 3.7+, але перестрахуємось явно)
        desc_ids_order = list(id_to_smiles.keys())
        if desc_ids_order == ids:
            desc_norm = desc_module.normalize_descriptor_matrix(desc_matrix)
            autoencoder_input = np.concatenate(
                [autoencoder_input, desc_norm.astype(np.float32)], axis=1
            )
        elif verbose:
            print("  [!] Порядок molecule_id розійшовся -- пропускаю дескриптори "
                  "для цього прогону (фінгерпринти й нейромережа не постраждають).")

    neural_matrix = None
    if train_neural and len(ids) >= 8:
        if reaction_aware:
            reaction_pairs = _build_reaction_pairs(repo, id_to_row, verbose=verbose)
            if verbose:
                print(f"[ChemEmbedding] Тренування реакційно-обізнаного автоенкодера на "
                      f"{len(ids)} молекулах (вхід: {autoencoder_input.shape[1]} ознак)...")
            result = neural_module.train_reaction_aware_autoencoder(
                autoencoder_input, reaction_pairs,
                hidden_dim=hidden_dim, latent_dim=latent_dim,
                epochs=epochs, batch_size=min(batch_size, max(1, len(ids))),
                learning_rate=learning_rate, contrastive_weight=contrastive_weight,
                margin=contrastive_margin, verbose=verbose, num_threads=n_workers,
                checkpoint_path=checkpoint_path, checkpoint_every=checkpoint_every,
                resume=resume_from_checkpoint,
                max_reaction_pairs_per_epoch=max_reaction_pairs_per_epoch,
            )
        else:
            if verbose:
                print(f"[ChemEmbedding] Тренування автоенкодера на {len(ids)} молекулах "
                      f"(вхід: {autoencoder_input.shape[1]} ознак)...")
            result = neural_module.train_autoencoder(
                autoencoder_input,
                hidden_dim=hidden_dim, latent_dim=latent_dim,
                epochs=epochs, batch_size=min(batch_size, max(1, len(ids))),
                learning_rate=learning_rate, verbose=verbose, num_threads=n_workers,
            )
        neural_matrix = result.embeddings

    return EmbeddingIndex(
        ids=ids, id_to_row=id_to_row,
        fingerprint_matrix=fp_matrix, neural_matrix=neural_matrix,
        blend_weight=blend_weight,
    )


def save_index(index: EmbeddingIndex, fingerprint_path: str | Path,
                neural_path: Optional[str | Path]) -> None:
    fingerprint_path = Path(fingerprint_path)
    fingerprint_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        fingerprint_path,
        ids=np.array(index.ids, dtype=np.int64),
        fingerprints=index.fingerprint_matrix,
    )
    if neural_path is not None and index.neural_matrix is not None:
        neural_path = Path(neural_path)
        neural_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(neural_path, ids=np.array(index.ids, dtype=np.int64),
                             embeddings=index.neural_matrix)


def load_index(fingerprint_path: str | Path, neural_path: Optional[str | Path],
                blend_weight: float = 0.4) -> Optional[EmbeddingIndex]:
    fingerprint_path = Path(fingerprint_path)
    if not fingerprint_path.exists():
        return None
    data = np.load(fingerprint_path)
    ids = data["ids"].tolist()
    fp_matrix = data["fingerprints"]

    neural_matrix = None
    if neural_path is not None:
        neural_path = Path(neural_path)
        if neural_path.exists():
            ndata = np.load(neural_path)
            neural_matrix = ndata["embeddings"]

    id_to_row = {mid: i for i, mid in enumerate(ids)}
    return EmbeddingIndex(
        ids=ids, id_to_row=id_to_row,
        fingerprint_matrix=fp_matrix, neural_matrix=neural_matrix,
        blend_weight=blend_weight,
    )
