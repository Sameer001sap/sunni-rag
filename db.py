import os
import time
import uuid
from typing import List, Dict, Any
from dotenv import load_dotenv
from pinecone import Pinecone, EmbedQuery

load_dotenv()

REQUIRED_FIELDS = ("book_title", "author", "jild", "safa", "topic_category", "language", "chunk_text")
VALID_TOPICS = {"Fiqh", "Aqeedah", "Munazara", "Tafsir", "Quran", "Hadith", "Hadith_Sharh"}
VALID_LANGS = {"Urdu", "Roman Urdu", "English", "Arabic"}

_pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
INDEX_NAME = os.environ.get("PINECONE_INDEX", "my-rag")
NAMESPACE = os.environ.get("PINECONE_NAMESPACE", "ahle-sunnat")


def get_index():
    return _pc.index(name=INDEX_NAME)


def upsert_chunks(
    chunks: List[Dict[str, Any]],
    batch_size: int = 50,
    namespace: str = NAMESPACE,
) -> int:
    """Validates mandatory metadata and upserts documents into the chosen Pinecone namespace."""
    docs = []
    for idx, c in enumerate(chunks):
        for f in REQUIRED_FIELDS:
            if not str(c.get(f, "")).strip():
                raise ValueError(f"Chunk {idx} missing mandatory field: {f}")
        if c["topic_category"] not in VALID_TOPICS:
            raise ValueError(f"Invalid topic_category: {c['topic_category']}")
        if c["language"] not in VALID_LANGS:
            raise ValueError(f"Invalid language: {c['language']}")

        doc_id = c.get("_id") or str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{c['book_title']}|{c['jild']}|{c['safa']}|{c['chunk_text'][:120]}",
            )
        )
        docs.append({
            "_id": doc_id,
            "title": f"{c['book_title']} - Jild {c['jild']} Safa {c['safa']}",
            "chunk_text": c["chunk_text"].strip(),
            "book_title": str(c["book_title"]).strip(),
            "author": str(c["author"]).strip(),
            "jild": str(c["jild"]).strip(),
            "safa": str(c["safa"]).strip(),
            "topic_category": c["topic_category"],
            "language": c["language"],
            "sub_reference": str(c.get("sub_reference", "")).strip(),
        })

    index = get_index()
    for i in range(0, len(docs), batch_size):
        index.documents.upsert(namespace=namespace, documents=docs[i : i + batch_size])
    return len(docs)


def search_chunks(
    query: str,
    categories: List[str],
    top_k: int = 6,
    min_score: float = 0.50,
    namespace: str = NAMESPACE,
) -> List[Dict[str, Any]]:
    """Semantic search filtered by topic_category inside the chosen Pinecone namespace."""
    index = get_index()
    res = index.documents.search(
        namespace=namespace,
        top_k=top_k,
        score_by=[EmbedQuery(field="chunk_text", query=query)],
        filter={"topic_category": {"$in": categories}},
        include_fields=["*"],
    )
    hits = []
    for doc in res.matches:
        score = float(doc.score or 0.0)
        book = str(doc.get("book_title") or "").strip()
        jild = str(doc.get("jild") or "").strip()
        safa = str(doc.get("safa") or "").strip()
        text = str(doc.get("chunk_text") or "").strip()
        if score >= min_score and book and jild and safa and text:
            hits.append({
                "chunk_id": doc.id,
                "score": round(score, 4),
                "text": text,
                "book_title": book,
                "author": str(doc.get("author") or "").strip(),
                "jild": jild,
                "safa": safa,
                "topic_category": str(doc.get("topic_category") or ""),
                "language": str(doc.get("language") or ""),
                "sub_reference": str(doc.get("sub_reference") or ""),
            })
    return hits


if __name__ == "__main__":
    hits = search_chunks("What are the fard acts of wudu?", categories=["Fiqh", "Aqeedah"])
    print(f"[OK] Connected to index '{INDEX_NAME}' (namespace '{NAMESPACE}'). Found {len(hits)} match(es):")
    for h in hits[:3]:
        print(f"  - score={h['score']} | {h['book_title']} | Jild {h['jild']}, Safa {h['safa']}")