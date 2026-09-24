"""
chemembedding.neural
-----------------------
Neural part of the embedding space.

Rather than pulling in a heavy pretrained external model (a multi-
gigabyte download and an opaque black box), ChemPath trains a small
autoencoder directly on its own reaction database. The autoencoder
compresses the sparse binary fingerprint (2048 bits) into a dense
vector (64 dimensions by default) that better captures "implicit"
molecular similarity: molecules that often appear in similar reaction
contexts end up closer together in latent space, even when their raw
fingerprints differ.

This is a neural complement to the classical fingerprints -- the final
similarity is a blend of Tanimoto(fingerprints) + cosine(neural
embeddings); see EmbeddingSimilarity in chemrank.scoring.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class FingerprintAutoencoder(nn.Module):
    def __init__(self, n_bits: int, hidden_dim: int = 256, latent_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_bits, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_bits),
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return z, recon

    def encode(self, x):
        with torch.no_grad():
            return self.encoder(x)


@dataclass
class TrainResult:
    model: FingerprintAutoencoder
    embeddings: np.ndarray   # [n_molecules, latent_dim], у тому ж порядку, що molecule_ids
    final_loss: float


def train_autoencoder(
    fingerprint_matrix: np.ndarray,
    hidden_dim: int = 256,
    latent_dim: int = 64,
    epochs: int = 40,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    device: str = "cpu",
    verbose: bool = True,
    num_threads: int | None = None,
) -> TrainResult:
    if device == "cpu":
        import os
        n_threads = num_threads or (os.cpu_count() or 4)
        torch.set_num_threads(n_threads)
        if verbose:
            print(f"  [autoencoder] CPU-потоків для тренування: {n_threads}")

    n_bits = fingerprint_matrix.shape[1]
    X = torch.tensor(fingerprint_matrix, dtype=torch.float32)

    dataset = TensorDataset(X)
    # num_workers у DataLoader тут навмисно 0: дані вже повністю в пам'яті
    # (це не диск-I/O задача), а окремі процеси лише додали б накладні
    # витрати на IPC. Паралелізм тут -- усередині самих матричних операцій
    # PyTorch (через torch.set_num_threads вище), а не на рівні DataLoader.
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = FingerprintAutoencoder(n_bits, hidden_dim, latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    final_loss = 0.0
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            _, recon = model(batch)
            loss = F.binary_cross_entropy_with_logits(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        final_loss = epoch_loss / max(1, n_batches)
        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            print(f"  [autoencoder] епоха {epoch + 1}/{epochs}, loss={final_loss:.4f}")

    model.eval()
    with torch.no_grad():
        embeddings = model.encode(X.to(device)).cpu().numpy()

    return TrainResult(model=model, embeddings=embeddings, final_loss=final_loss)


def _cosine_sim_batch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = F.normalize(a, dim=1, eps=1e-8)
    b = F.normalize(b, dim=1, eps=1e-8)
    return (a * b).sum(dim=1)


def train_reaction_aware_autoencoder(
    fingerprint_matrix: np.ndarray,
    reaction_pairs: np.ndarray,
    hidden_dim: int = 256,
    latent_dim: int = 64,
    epochs: int = 40,
    batch_size: int = 256,
    reaction_batch_size: int = 512,
    learning_rate: float = 1e-3,
    contrastive_weight: float = 0.5,
    margin: float = 0.3,
    device: str = "cpu",
    verbose: bool = True,
    num_threads: int | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_every: int = 5,
    resume: bool = True,
    max_reaction_pairs_per_epoch: int | None = 200_000,
) -> TrainResult:
    """Like train_autoencoder, but additionally trains the embeddings on
    the database's real reaction context. A plain autoencoder
    (train_autoencoder above) trains ONLY on self-reconstruction loss --
    it has no signal at all about "who reacts with whom", so two
    structurally dissimilar molecules that are actually linked by a
    reaction have no reason to end up close together in latent space.

    Here, a contrastive (triplet-margin) term is added to the usual
    reconstruction loss, computed on real (reactant, product) pairs from
    the database: a positive pair is pulled closer together in latent
    space than a random (almost certainly unrelated) negative pair, by
    at least `margin`. This isn't a full asymmetric "directional" model
    (that would need two separate encoders -- one for the reactant role,
    one for the product role -- a much larger and riskier architecture
    change), but it does give the embeddings a real "these two molecules
    actually took part in the same reaction" signal that plain
    reconstruction loss cannot provide.

    reaction_pairs: a [N, 2] array of ROW indices (not molecule_id!)
    into fingerprint_matrix -- (row_reactant, row_product) for each real
    (non-hypothetical) reaction in the database (see
    chempath.chemembedding.embedding_store._build_reaction_pairs).

    checkpoint_path/checkpoint_every/resume: periodically saves state
    (model + optimizer + epoch number) to disk. This matters for long
    unattended training runs (e.g. overnight): if the process is
    interrupted (power loss, reboot), training resumes from the last
    saved epoch instead of starting over from scratch.

    max_reaction_pairs_per_epoch: a speed safeguard for weaker machines
    -- on a database of millions of reactions, the contrastive phase can
    nearly double the time per epoch if every pair is used every time.
    By default each epoch sees only a random subsample (standard
    practice for contrastive learning on large datasets -- over many
    epochs the full pair space still gets covered, statistically). None
    disables the cap (using all pairs every time -- slower, but slightly
    more stable convergence on small databases)."""
    if device == "cpu":
        import os
        n_threads = num_threads or (os.cpu_count() or 4)
        torch.set_num_threads(n_threads)
        if verbose:
            print(f"  [autoencoder] CPU-потоків для тренування: {n_threads}")

    n_bits = fingerprint_matrix.shape[1]
    n_molecules = fingerprint_matrix.shape[0]
    X = torch.tensor(fingerprint_matrix, dtype=torch.float32)

    dataset = TensorDataset(X)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = FingerprintAutoencoder(n_bits, hidden_dim, latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    start_epoch = 0
    if resume and checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if ckpt.get("n_bits") == n_bits and ckpt.get("latent_dim") == latent_dim:
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_epoch = ckpt.get("epoch", 0)
            if verbose:
                print(f"  [autoencoder] Знайдено чекпойнт -- продовжую з епохи {start_epoch + 1}")
        elif verbose:
            print("  [autoencoder] [!] Чекпойнт не збігається за розмірами -- тренування з нуля")

    has_reactions = reaction_pairs is not None and len(reaction_pairs) > 0
    if not has_reactions and verbose:
        print("  [autoencoder] [!] Немає реальних реакційних пар -- лише reconstruction loss "
              "(поведінка ідентична train_autoencoder)")

    model.train()
    final_loss = 0.0
    for epoch in range(start_epoch, epochs):
        epoch_recon_loss = 0.0
        epoch_contrastive_loss = 0.0
        n_batches = 0

        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            _, recon = model(batch)
            recon_loss = F.binary_cross_entropy_with_logits(recon, batch)
            recon_loss.backward()
            optimizer.step()
            epoch_recon_loss += recon_loss.item()
            n_batches += 1

        n_contrastive_batches = 0
        if has_reactions:
            n_pairs = len(reaction_pairs)
            if max_reaction_pairs_per_epoch is not None and n_pairs > max_reaction_pairs_per_epoch:
                perm = np.random.choice(n_pairs, size=max_reaction_pairs_per_epoch, replace=False)
            else:
                perm = np.random.permutation(n_pairs)
            for start in range(0, len(perm), reaction_batch_size):
                idx = perm[start:start + reaction_batch_size]
                pos_a = reaction_pairs[idx, 0]
                pos_b = reaction_pairs[idx, 1]
                neg_b = np.random.randint(0, n_molecules, size=len(idx))

                xa = X[pos_a].to(device)
                xb = X[pos_b].to(device)
                xn = X[neg_b].to(device)

                za = model.encoder(xa)
                zb = model.encoder(xb)
                zn = model.encoder(xn)

                pos_sim = _cosine_sim_batch(za, zb)
                neg_sim = _cosine_sim_batch(za, zn)
                contrastive_loss = F.relu(margin - pos_sim + neg_sim).mean()

                optimizer.zero_grad()
                (contrastive_weight * contrastive_loss).backward()
                optimizer.step()
                epoch_contrastive_loss += contrastive_loss.item()
                n_contrastive_batches += 1

        avg_recon = epoch_recon_loss / max(1, n_batches)
        avg_contrastive = epoch_contrastive_loss / max(1, n_contrastive_batches)
        final_loss = avg_recon
        if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            print(f"  [autoencoder] епоха {epoch + 1}/{epochs}, "
                  f"recon_loss={avg_recon:.4f}, contrastive_loss={avg_contrastive:.4f}")

        if checkpoint_path is not None and (
            (epoch + 1) % checkpoint_every == 0 or epoch == epochs - 1
        ):
            ckpt_path = Path(checkpoint_path)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch + 1,
                "n_bits": n_bits,
                "hidden_dim": hidden_dim,
                "latent_dim": latent_dim,
            }, ckpt_path)

    model.eval()
    with torch.no_grad():
        embeddings = model.encode(X.to(device)).cpu().numpy()

    return TrainResult(model=model, embeddings=embeddings, final_loss=final_loss)


def save_model(model: FingerprintAutoencoder, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "n_bits": model.encoder[0].in_features,
        "hidden_dim": model.encoder[0].out_features,
        "latent_dim": model.encoder[2].out_features,
    }, path)


def load_model(path: str | Path) -> FingerprintAutoencoder:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = FingerprintAutoencoder(
        checkpoint["n_bits"], checkpoint["hidden_dim"], checkpoint["latent_dim"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def encode_single(model: FingerprintAutoencoder, fingerprint: np.ndarray) -> np.ndarray:
    x = torch.tensor(fingerprint, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        z = model.encode(x)
    return z.squeeze(0).numpy()


def cosine_similarity_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = query / (np.linalg.norm(query) + 1e-8)
    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-8)
    return matrix_norm @ query_norm


def top_k_similar_neural(
    query_embedding: np.ndarray, ids: List[int], embedding_matrix: np.ndarray,
    k: int = 8, exclude_ids: set | None = None,
) -> List[Tuple[int, float]]:
    sims = cosine_similarity_matrix(query_embedding, embedding_matrix)
    order = np.argsort(-sims)
    exclude_ids = exclude_ids or set()
    results = []
    for idx in order:
        mid = ids[idx]
        if mid in exclude_ids:
            continue
        results.append((mid, float(sims[idx])))
        if len(results) >= k:
            break
    return results
