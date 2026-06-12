"""
retrieve.py
-----------
Embedding + persistent storage + retrieval for the RAG pipeline.
Day 2: handles MULTIPLE documents, each chunk tagged with its source.

Used by rag.py via:  from retrieve import retrieve
"""

from google.genai import types
import chromadb

from chunk import chunk_by_definition, load_text
from embed_intro import client, EMBED_MODEL


# ---------------------------------------------------------------------------
# 1) Role-aware embedding
# ---------------------------------------------------------------------------
def embed_documents(texts):
    """Embed a list of chunks (the things being searched)."""
    vectors = []
    for t in texts:
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=t,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        vectors.append(result.embeddings[0].values)
    return vectors


def embed_query(text):
    """Embed a single question (the thing doing the searching)."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return result.embeddings[0].values


# ---------------------------------------------------------------------------
# 2) Persistent vector store
# ---------------------------------------------------------------------------
chroma = chromadb.PersistentClient(path="./chroma_db")
col = chroma.get_or_create_collection("policies")


# ---------------------------------------------------------------------------
# 3) Index MULTIPLE documents ONCE, each chunk tagged with its source
# ---------------------------------------------------------------------------
DOCUMENTS = {
    "policy_a": "policy_a.txt",
    "policy_b": "policy_b.txt",
}

if col.count() == 0:
    print("Embedding all documents (first run)...")
    for doc_name, path in DOCUMENTS.items():
        doc_chunks = chunk_by_definition(load_text(path))
        doc_vecs = embed_documents(doc_chunks)
        col.add(
            ids=[f"{doc_name}_{i}" for i in range(len(doc_chunks))],
            embeddings=doc_vecs,
            documents=doc_chunks,
            metadatas=[{"source": doc_name} for _ in doc_chunks],
        )
        print(f"  indexed {len(doc_chunks)} chunks from {doc_name}")
    print(f"Total: {col.count()} chunks.")
else:
    print(f"Already indexed ({col.count()} chunks) - skipping embedding.")


# ---------------------------------------------------------------------------
# 4) Retrieve - returns (text, source) pairs so you know which doc each is from
# ---------------------------------------------------------------------------
def retrieve(question, k=3, source=None):
    q_vec = embed_query(question)
    where = {"source": source} if source else None     # optional filter
    res = col.query(query_embeddings=[q_vec], n_results=k, where=where)
    docs = res["documents"][0]
    sources = [m["source"] for m in res["metadatas"][0]]
    return list(zip(docs, sources))                     # text + where it's from

# ---------------------------------------------------------------------------
# Quick self-test: run `python retrieve.py` directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    results = retrieve("Who is a Minor?")
    # unfiltered - searches both documents
    print(retrieve("Who is a Minor?"))

    # filtered - only searches policy_a
    print(retrieve("Who is a Minor?", source="policy_a"))

    # filtered - only searches policy_b
    print(retrieve("Who is a Minor?", source="policy_b"))
    for i, (text, source) in enumerate(results, 1):
        print(f"\n--- match {i}  [from: {source}] ---\n{text[:300]}")