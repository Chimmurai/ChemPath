"""chemstorage.files: the four data files ChemPath needs and a check that they are the right ones.

The program refuses to start (with an explanation) when a file is missing, has
a different size or does not look like the expected format. It never falls back
to an empty database.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

DATASET_URL = "https://huggingface.co/datasets/Chimmurai/ChemPath-Data"


@dataclass(frozen=True)
class DataFile:
    """Expected properties of one data file: exact size, SHA-256 and the first bytes of a valid file."""

    key: str          # key in config.yaml -> paths
    name: str         # file name inside data/product/
    size: int         # exact size in bytes
    sha256: str
    magic: bytes      # first bytes of a valid file
    purpose: str


DATA_FILES = (
    DataFile("db_file", "chempath.sqlite3", 2_073_026_560,
             "e838876b50a7f480b4c9d98553ecfc0cccb9254a42ce5e29b6dbfa1c557934ef",
             b"SQLite format 3\x00", "molecule and reaction database (SQLite)"),
    DataFile("graph_cache", "graph.gpickle", 1_546_005_007,
             "ba1bffab4b8f7aeee29a64ad5410ba0e52859cfed781241c1d6d8d2d3a333870",
             b"\x80\x05", "prebuilt reaction graph with hub / stop-node caches (pickled NetworkX)"),
    DataFile("neural_embedding_cache", "neural_embeddings.npz", 375_107_428,
             "12b54c6e627fae86533a69f670ffaa50c6c094a7fee39b26c05319521234949d",
             b"PK\x03\x04", "autoencoder vectors of all molecules (NumPy .npz)"),
    DataFile("fingerprint_cache", "fingerprints.npz", 101_350_512,
             "ce991338ecaa89262005c251819efd49923858cef5c3a27a8155eb0b60eba95e",
             b"PK\x03\x04", "Morgan fingerprints of all molecules (NumPy .npz)"),
)


class DataFilesError(RuntimeError):
    """A data file is missing or is not the expected one."""


def _problems_for(spec: DataFile, path: Path) -> List[str]:
    """Cheap checks of one file (exists, exact size, magic bytes); no hashing."""
    if not path.is_file():
        return [f"{spec.name}: файл не знайдено ({path})"]
    size = path.stat().st_size
    if size != spec.size:
        return [f"{spec.name}: розмір {size:,} байт, очікується {spec.size:,} (файл неповний або це інша версія)"
                .replace(",", " ")]
    with open(path, "rb") as f:
        head = f.read(len(spec.magic))
    if head != spec.magic:
        return [f"{spec.name}: вміст не схожий на очікуваний формат"]
    return []


def check_data_files(cfg: Dict, with_hash: bool = False) -> List[str]:
    """Problems found with the four data files (empty list = all fine).
    with_hash=True also reads every file and compares SHA-256 (a few seconds per GB)."""
    problems: List[str] = []
    for spec in DATA_FILES:
        path = Path(cfg["paths"][spec.key])
        found = _problems_for(spec, path)
        if not found and with_hash and sha256_of(path) != spec.sha256:
            found = [f"{spec.name}: контрольна сума SHA-256 не збігається з очікуваною"]
        problems.extend(found)
    return problems


def require_data_files(cfg: Dict) -> None:
    """Raises DataFilesError with instructions if the data files are not in place."""
    problems = check_data_files(cfg)
    if problems:
        raise DataFilesError(
            "Файли даних ChemPath відсутні або пошкоджені:\n  - " + "\n  - ".join(problems)
            + f"\n\nЗавантажте набір даних {DATASET_URL} у папку data/product/ "
              "(див. README.md, розділ Data) і запустіть `python check_install.py`."
        )


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    """SHA-256 of a file as a hex string, read in 16 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()
