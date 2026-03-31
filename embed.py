"""
Chunks report JSON files and indexes them into ChromaDB using sentence-transformers.

Run after download_reports.py:
  python embed.py
  python embed.py --reports-dir reports --index-file index.json --db-dir chroma_db
"""

import json
import argparse
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 512      # characters
CHUNK_OVERLAP = 64    # characters
COLLECTION_NAME = "report"
EMBED_MODEL = "all-MiniLM-L6-v2"


def create_argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-file", default="index.json")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--db-dir", default="chroma_db")
    parser.add_argument(
        "--reset",
        action="store_true",
        default=False,
        help="Delete and recreate the collection",
    )
    return parser


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def load_report(report_path: str) -> dict | None:
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"  Could not load {report_path}: {e}")
        return None


def embed(args):
    # Load index
    with open(args.index_file, "r", encoding="utf-8") as f:
        index = json.load(f)
    print(f"Loaded {len(index)} reports from index")

    # Init ChromaDB
    client = chromadb.PersistentClient(path=args.db_dir)
    if args.reset and COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection '{COLLECTION_NAME}'")

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_ids = set(collection.get()["ids"])
    print(f"Collection already has {len(existing_ids)} chunks")

    # Load embedding model
    print(f"Loading embedding model '{EMBED_MODEL}' ...")
    model = SentenceTransformer(EMBED_MODEL)

    added = 0
    skipped = 0

    for entry in index:
        report_id = entry["id"]
        report = load_report(entry["file"])
        if not report:
            continue

        full_text = report.get("full_text", "").strip()
        if not full_text:
            skipped += 1
            continue

        chunks = chunk_text(full_text)

        chunk_ids = []
        chunk_texts = []
        chunk_metas = []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{report_id}_chunk_{i}"
            if chunk_id in existing_ids:
                continue
            chunk_ids.append(chunk_id)
            chunk_texts.append(chunk)
            chunk_metas.append({
                "report_id": report_id,
                "url": entry["url"],
                "title": entry["title"],
                "program": entry["program"],
                "vuln_type": entry["vuln_type"],
                "severity": entry["severity"],
                "upvotes": entry["upvotes"],
                "bounty": entry["bounty"],
                "chunk_index": i,
                "total_chunks": len(chunks),
            })

        if not chunk_ids:
            skipped += 1
            continue

        # Embed and upsert in batches of 64
        batch_size = 64
        for b in range(0, len(chunk_ids), batch_size):
            batch_texts = chunk_texts[b : b + batch_size]
            embeddings = model.encode(batch_texts, show_progress_bar=False).tolist()
            collection.upsert(
                ids=chunk_ids[b : b + batch_size],
                embeddings=embeddings,
                documents=batch_texts,
                metadatas=chunk_metas[b : b + batch_size],
            )

        added += len(chunk_ids)
        print(f"  [{report_id}] {entry['title'][:55]} → {len(chunk_ids)} chunks")

    print(f"\nDone. Added {added} chunks  Skipped {skipped} reports  DB: {args.db_dir}/")


if __name__ == "__main__":
    parser = create_argument_parser()
    args = parser.parse_args()
    embed(args)
