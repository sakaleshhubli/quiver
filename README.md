# quiver
quiver is a vector database written from scratch in rust. It stores embeddings with metadata and finds their nearest neighbours by cosine, dot product or L2 distance using exact search or an HNSW graph index. Crash-safe persistence (write-ahead log and snapshots), upserts, deletes, metadata filtering and a CLI.
