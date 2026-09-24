# ChemPath

ChemPath finds synthesis routes between two chemical compounds by searching
a graph of known reactions. When no direct path exists in the database, it
falls back to embedding-based analogy: it looks for structurally similar
molecules, checks how *they* react, and proposes a hypothesis reaction to
bridge the gap — clearly labeled as a hypothesis, never presented as fact.

This repository contains the search application only (code + configuration).
The reaction database, reaction graph, and embedding caches are large binary
files distributed separately — see [Data](#data) below.

## How it works

1. **Direct search.** A bidirectional BFS checks whether the target is
   reachable from the source within the configured path length. If so, the
   best routes are ranked by a weighted score (ChemRank — see
   `config.yaml`'s `scoring:` section) that combines embedding similarity,
   structural similarity, reaction frequency, path length, and a set of
   chemistry-aware sanity checks.
2. **Hypothesis fallback (ChemPredict).** If no direct path exists, ChemPath
   finds the nearest known molecules to the query (by embedding similarity),
   takes their real, documented reactions, and proposes an analogous
   reaction as a temporary graph edge. Hypotheses never build on other
   hypotheses — only on real reactions from the database — and a
   hypothesis-containing route's score is capped
   (`layers.hypothesis_layer_cap` in `config.yaml`, default 0.70), so it
   ranks purely on that (capped) score alongside factual routes: it can
   outrank a weak factual route, but never one that scores at or above
   the cap.
3. Every step in a printed route is labeled either with its source reaction
   ID or as `HYPOTHESIS (confidence X.XX)`.

## Requirements

- Python 3.10+
- ~4 GB free disk space for the data bundle (see below)
- A machine that can hold the reaction graph in memory (a few GB of RAM)

## Setup

```bash
# Windows
setup.bat
run.bat

# Linux / macOS
./setup.sh
./run.sh
```

This creates a virtual environment and installs the dependencies in
`requirements.txt`. It does **not** download the data bundle — do that
first (see below), or the app will report missing files on first run.

## Data

The app needs four files in `data/product/`:

| File | Purpose |
|---|---|
| `chempath.sqlite3` | Molecule and reaction database |
| `graph.gpickle` | Prebuilt reaction graph (NetworkX) |
| `neural_embeddings.npz` | Precomputed molecule embeddings |
| `fingerprints.npz` | Precomputed molecular fingerprints |

These are distributed as a single bundle (not through git — they are too
large for a normal repository). Download them and place them under
`data/product/` before running the app:

```bash
huggingface-cli download <repo> --repo-type dataset --local-dir data/product
```

(Replace `<repo>` with wherever the maintainer has published the bundle.)
Without these files, `python main.py` will start against an empty
database instead of failing outright — place the files first, then run
the app.

## Usage

```
python main.py
```

opens an interactive menu:

```
1. Search for a synthesis route
2. Molecule info
3. Database/graph statistics
0. Exit
```

For a route search, enter a SMILES string (e.g. `CCO` for ethanol) or a
known compound name.

## Project layout

```
chempath/
├── chemdata/       # molecule normalization, reaction parsing
├── chemstorage/     # SQLite schema + repository
├── chemgraph/         # reaction graph construction (NetworkX)
├── chemsearch/          # bidirectional search + k-best-paths
├── chemembedding/         # fingerprints + neural autoencoder embeddings
├── chempredict/             # hypothesis generation for missing reactions
├── chemrank/                  # route scoring formula
├── chemviewer/                  # console output
├── cli.py                        # interactive menu
└── api.py                         # UI-independent facade over the core
```

## Configuration

All tunable parameters live in `config.yaml`, grouped by subsystem, each
with an inline comment explaining what it does. The `scoring:` weights
(`alpha`..`theta`) were tuned empirically against holdout evaluation and
should be changed deliberately, one value at a time.

## Limitations

This is a research prototype, not a production synthesis planner: it
reasons over a finite reaction database and does not model reaction
conditions, yields, or selectivity in detail. Hypothesis routes are
structural analogies, not validated chemistry — treat them as leads to
investigate, not as confirmed procedures.
