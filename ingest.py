import argparse
import json
import re
from typing import List
from pypdf import PdfReader
from db import upsert_chunks, get_index, NAMESPACE


def split_page(text: str, max_chars: int = 1200, overlap: int = 180) -> List[str]:
    """Splits one page into overlapping chunks without ever crossing a Safa boundary."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks, start = [], 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        if end < len(cleaned):
            cut = max(
                cleaned.rfind(".", start, end),
                cleaned.rfind("۔", start, end),
                cleaned.rfind(" ", start, end),
            )
            if cut > start + 300:
                end = cut + 1
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def ingest_pdf(
    pdf_path: str,
    book_title: str,
    author: str,
    jild: str,
    topic_category: str,
    language: str,
    page_offset: int = 0,
    start_pdf_page: int = 1,
    end_pdf_page: int | None = None,
) -> int:
    reader = PdfReader(pdf_path)
    last_page = end_pdf_page or len(reader.pages)
    batch, total, skipped = [], 0, 0

    for idx in range(start_pdf_page - 1, last_page):
        printed_safa = (idx + 1) - page_offset
        if printed_safa <= 0:
            continue

        page_text = reader.pages[idx].extract_text() or ""
        if len(page_text.strip()) < 40:
            skipped += 1
            continue

        for c_idx, chunk in enumerate(split_page(page_text)):
            batch.append({
                "_id": f"{book_title}|{jild}|{printed_safa}|{c_idx}".replace(" ", "_"),
                "book_title": book_title,
                "author": author,
                "jild": str(jild),
                "safa": str(printed_safa),
                "topic_category": topic_category,
                "language": language,
                "chunk_text": chunk,
            })
            if len(batch) >= 50:
                total += upsert_chunks(batch)
                batch.clear()

    if batch:
        total += upsert_chunks(batch)

    print(f"[OK] Upserted {total} chunks from '{book_title}' (Jild {jild}). Skipped low-text/scanned pages: {skipped}")
    return total


def ingest_transcript(json_path: str) -> int:
    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    total = upsert_chunks(records)
    print(f"[OK] Upserted {total} Munazara transcript chunks from '{json_path}'.")
    return total


def cleanup_test_samples() -> None:
    index = get_index()
    index.documents.delete(
        namespace=NAMESPACE,
        ids=["smoke-test-fiqh-1", "smoke-test-munazara-1"],
    )
    print("[OK] Deleted the 2 [TEST SAMPLE] records from Pinecone.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Ingest verified Ahle Sunnat PDFs or Munazara JSON into Pinecone.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pdf = sub.add_parser("pdf", help="Ingest a PDF book page-by-page with exact Jild & Safa.")
    p_pdf.add_argument("--file", required=True)
    p_pdf.add_argument("--book", required=True)
    p_pdf.add_argument("--author", required=True)
    p_pdf.add_argument("--jild", required=True)
    p_pdf.add_argument("--topic", required=True, choices=["Fiqh", "Aqeedah", "Munazara", "Tafsir"])
    p_pdf.add_argument("--lang", required=True, choices=["Urdu", "Roman Urdu", "English", "Arabic"])
    p_pdf.add_argument("--offset", type=int, default=0, help="printed_safa = pdf_page - offset")
    p_pdf.add_argument("--start", type=int, default=1, help="First PDF page (1-based)")
    p_pdf.add_argument("--end", type=int, default=None, help="Last PDF page (optional)")

    p_tr = sub.add_parser("transcript", help="Ingest a verified Munazara JSON file.")
    p_tr.add_argument("--file", required=True)

    sub.add_parser("cleanup-test", help="Remove the 2 initial [TEST SAMPLE] records.")

    args = p.parse_args()
    if args.cmd == "pdf":
        ingest_pdf(args.file, args.book, args.author, args.jild, args.topic, args.lang, args.offset, args.start, args.end)
    elif args.cmd == "transcript":
        ingest_transcript(args.file)
    elif args.cmd == "cleanup-test":
        cleanup_test_samples()