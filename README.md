# ChemPath

ChemPath finds synthesis routes between two chemical compounds by searching
a graph of known reactions. When no direct path exists in the database, it
falls back to analogy: it looks for structurally similar molecules, checks how
*they* react, and proposes a hypothesis reaction to bridge the gap, clearly
labeled as a hypothesis and never presented as fact.

This repository is the **demo version** of the product: the search application only
(code and configuration), with a console interface; substances are entered as SMILES.
The reaction database, the reaction graph and the vector files are large binary
files distributed separately; see [Data](#data). Building the database and
training the neural vectors are not part of this repository.

## How it works

1. **Direct search.** A bidirectional breadth-first search checks whether the
   target is reachable from the start within `search.max_path_length` steps.
   If so, up to `search.max_paths_returned` routes are found with Yen's
   k-shortest-paths algorithm over a weighted graph (the edge cost grows for
   hypotheses, peripheral molecules, bad mass balance, hub molecules such as
   water, and lost N/S/P atoms). Bare ions and common solvents are never
   allowed as intermediate steps.
2. **Hypotheses (ChemPredict).** ChemPredict takes the deepest nodes the real
   graph reaches from each side, finds their nearest neighbours by similarity
   (Tanimoto of Morgan fingerprints blended with the cosine of autoencoder
   vectors), copies a real reaction of a neighbour onto the molecule and scores
   it with a confidence. Hypotheses never build on other hypotheses. They are
   temporary graph edges: nothing is written to the database.
3. **Ranking (ChemRank).** Every route gets a score from six weighted
   components (similarity, structure, reaction types, length, chemical
   constraints, severity of red flags; weights in `config.yaml`). Routes made
   only of database reactions are always listed before any route that contains
   a hypothesis.

Every step of a printed route is labeled either with its source reaction
number or as `ГІПОТЕЗА (довіра X.XX)` (HYPOTHESIS, confidence).

## Requirements

- Python 3.10 or newer (developed and tested with 3.12 on Windows 11).
- About 4.1 GB of disk space for the data bundle.
- **Memory: plan for a computer with 32 GB of RAM** (details in
  [Memory and time](#memory-and-time)). A laptop with 16 GB will not be able
  to load the graph.
- No GPU, no PyTorch, and no network connection at run time.

## Install

```
python -m venv .venv
.venv\Scripts\activate            (Linux / macOS:  source .venv/bin/activate)
pip install -r requirements.txt
```

Libraries (versions used for testing): RDKit 2026.3.5, NumPy 2.5.2,
NetworkX 3.6.1, PyYAML 6.0.3, rich 15.0.0.

## Data

Four files are needed in `data/product/`. They are distributed as the
[`Chimmurai/ChemPath-Data`](https://huggingface.co/datasets/Chimmurai/ChemPath-Data)
dataset on Hugging Face (CC-BY-4.0):

| File | Purpose | Size (bytes) |
|---|---|---|
| `chempath.sqlite3` | molecules (1 585 256) and reactions (1 915 423) | 2 073 026 560 |
| `graph.gpickle` | prebuilt reaction graph (NetworkX) with hub and stop-node sets | 1 546 005 007 |
| `neural_embeddings.npz` | autoencoder vectors of all molecules | 375 107 428 |
| `fingerprints.npz` | Morgan fingerprints of all molecules | 101 350 512 |

```
pip install huggingface_hub
huggingface-cli download Chimmurai/ChemPath-Data --repo-type dataset --local-dir data/product
```

(or download the four files by hand from the dataset page into `data/product/`).

The files are not tracked by git (`.gitignore`). **ChemPath refuses to start**
if a file is missing, has a different size or does not look like the expected
format; it never falls back to an empty database. The expected sizes and
SHA-256 sums are in `chempath/chemstorage/files.py`.

`graph.gpickle` is a pickle file: **only use the file from the dataset above**
and check it with `python check_install.py --hash` (a pickle from an unknown
source can run code when loaded).

## Check the installation

```
python check_install.py              # Python, libraries, config, data files, database (a few seconds)
python check_install.py --hash       # + SHA-256 of the four data files
python check_install.py --smoke      # + loads everything and runs phenol -> aspirin (about a minute)
python check_install.py --reference  # + runs the queries of tests/reference_routes.json and compares the routes
```

`tests/reference_routes.json` holds the routes and scores that the development
version of ChemPath produced for 18 queries on the same data files. The
unit tests (no data needed) run with `python -m unittest discover -s tests`.

## Use

```
python main.py                  # menu: 1 search, 2 molecule info, 3 statistics, 4 help (about the demo)
python main.py Oc1ccccc1 "CC(=O)Oc1ccccc1C(=O)O"     # one search: phenol -> aspirin
```

Substances are entered as **SMILES** (the database has no substance names).
Examples: phenol `Oc1ccccc1`, acetic acid `CC(=O)O`, ethanol `CCO`.
Any valid SMILES of a molecule works; it is looked up by its InChIKey.
The console output is in Ukrainian.

## Memory and time

Measured on one computer (Intel Core i7-14700KF, 64 GB RAM, Windows 11, Python 3.12):

| Stage | Working memory | Time |
|---|---|---|
| after loading (graph + vectors) | 10.7 GB (peak 11.2 GB while loading) | about 19 s |
| after the first search | 13.0 GB (stays at this level) | the first search about 26 s, later searches about 4 to 10 s |

Over 41 different queries in one session the peak was 13.4 GB of working memory
(14.2 GB committed). The graph is read with `pickle` as it is, which is simple
but needs this much RAM for the process itself. Search time depends on the query.

## Configuration

All tunable parameters are in `config.yaml`; the Python code has no default
values of its own, and a missing key stops the program with a list of missing
keys. The six `scoring:` weights should sum to 1. Change them deliberately,
one value at a time.

## Layout

```
main.py             entry point
check_install.py    installation check
config.yaml         all parameters
chempath/
  session.py        the search scenario A -> B (no printing)
  cli.py            console menu
  config.py         reading and checking config.yaml
  chemdata/         molecule and reaction records, functional groups (SMARTS)
  chemstorage/      read-only SQLite access; the list and checks of the four data files
  chemgraph/        loading the graph; stop nodes and per-query rules
  chemsearch/       bidirectional BFS and Yen's k shortest paths
  chemembedding/    similarity from fingerprints and autoencoder vectors
  chempredict/      hypotheses by analogy (ChemPredict)
  chemrank/         route scoring (ChemRank)
  chemvalidate/     explanations when no route exists; comparison with the reference routes
  chemviewer/       console output
tests/              unit tests and the reference routes
```

## Limitations

This is a research prototype, not a production synthesis planner: it reasons
over a finite reaction database and does not model reaction conditions, yields
or selectivity. Hypothesis routes are structural analogies, not validated
chemistry: treat them as leads to investigate, not as confirmed procedures.
ChemPredict compares substructures with a time limit of one second per pair, so
on a very slow or heavily loaded computer a hypothesis close to the acceptance
threshold may appear in one run and not in another.
