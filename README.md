# quiver

A vector database written from scratch in Rust. It stores embeddings with metadata and finds their nearest neighbours by cosine, dot product or L2 distance, using exact search or an HNSW graph index. Persistence is crash-safe, and everything is driven from a command-line interface.

> **Status: early development.** The design is settled and the build is starting. Nothing below is a measured result yet. Features are marked as planned until they ship. Follow along in the [devlog](https://docs.google.com/document/d/1v-HZoCeqtvZB0NOzkujrp_gjbANqsZNDX4D0624Zmxs/edit?usp=sharing).


## What it does

- Stores fixed-length `f32` vectors with an ID and metadata (text, source, page, tags).
- Returns the top-k nearest vectors to a query vector.
- Supports cosine similarity, dot product and L2 distance, chosen when a database is created.
- Offers exact (brute-force) search and approximate search with an HNSW graph index.
- Survives restarts and crashes using a write-ahead log and snapshots.
- Handles upsert and delete.
- Filters results by metadata.
- Runs from the command line and as a Rust library.


## Architecture



### How a request moves through it

- **Search:** the index walks its structure (an exact scan or the HNSW graph), scores candidates with the distance functions, and skips rows that fail the metadata filter or are marked deleted. Vectors come from the vector store, and the top-k internal rows are mapped back to your IDs and text.
- **Add or upsert:** the record is appended to the write-ahead log first. The vector is then added to the vector store (normalized for cosine), the ID is registered in the ID map, the metadata is stored, and the index is updated.
- **Delete:** the row is marked with a tombstone and skipped by search. Space is reclaimed later by compaction or a rebuild.
- **Restart:** recovery loads the latest snapshot, replays the log entries written after it, and rebuilds the in-memory state.

## Design decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Vector layout | One flat `Vec<f32>`, row `i` at `data[i*dim..(i+1)*dim]` | Far more cache-friendly than `Vec<Vec<f32>>`, and easy to memory-map |
| Cosine similarity | Normalize on insert, then use a dot product | Turns the metric into one cheap operation |
| IDs | External `u64` ID plus an internal `u32` row number, joined by an ID map | Keeps upsert and delete clean |
| Index | Enum over `Flat` and `Hnsw` | Two implementations do not justify dynamic dispatch |
| Exact search | Always available | It is the ground truth for measuring HNSW recall |
| Deletes | Tombstones first, compaction later | Removing nodes from an HNSW graph is subtle, so the first version avoids it |
| Collections | One database per folder, with a fixed dimension and metric | No multi-collection logic in version one |
| Embeddings | Outside the database | Models can change without touching the engine, and benchmarks stay clean |

## Planned CLI

The command names below are the target design and may change before release.

```bash
# create a database in a folder (dimension and metric are fixed here)
quiver init ./notes-db --dim 384 --metric cosine

# add one vector with metadata
quiver add ./notes-db --id 1 --vector vec.json --meta '{"source":"ch1.md","page":3}'

# find the 5 nearest neighbours
quiver search ./notes-db --vector query.json -k 5

# inspect
quiver stats ./notes-db

# embed and add a document in one step (ingest tool)
quiver-ingest ./notes-db notes.md --model bge-small-en
```

Each command loads the database from disk, so snapshot loading and memory-mapped vectors matter for large databases. An interactive shell that loads once and keeps the index in memory is a possible later addition.

## Embeddings

quiver only handles vectors, so something else has to produce them. There are two routes, and both end in the same insert call.

- **Small documents and all queries:** run a model locally with [fastembed](https://github.com/Anush008/fastembed-rs) (for example `bge-small-en`, 384 dimensions). No Python, no server and no API key.
- **Big documents:** embed in a Google Colab notebook with `sentence-transformers`, save a vector file (vectors, text and page numbers), and load it with the ingest tool.

Documents and queries must be embedded with the **same model**. The database records the model name and dimension in its config and rejects mismatches.


## Building

Requires stable Rust.

```bash
git clone github.com/sakaleshhubli/quiver.git
cd quiver
cargo build --release
cargo test
cargo bench
```

## Devlog

The build is documented as it happens: design notes, mistakes, benchmark results and what changed as a result. Read it at [DEVLOG.md](https://docs.google.com/document/d/1v-HZoCeqtvZB0NOzkujrp_gjbANqsZNDX4D0624Zmxs/edit?usp=sharing).
