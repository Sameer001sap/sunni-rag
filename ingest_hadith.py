import argparse
import json
import ssl
import time
import urllib.request
from pathlib import Path

from db import upsert_chunks
from ingest import split_page

SSL_CTX = ssl._create_unverified_context()
HEADERS = {"User-Agent": "SunniRAG-LibraryBuilder/1.0"}
LOG_FILE = Path("books/ingested_log.json")
HADITH_NAMESPACE = "hadith"

COLLECTIONS = {
    "bukhari": {
        "edition": "eng-bukhari",
        "book_title": "Sahih al-Bukhari",
        "author": "Imam Muhammad ibn Ismail al-Bukhari (Rahmatullahi Alaih)",
    },
    "muslim": {
        "edition": "eng-muslim",
        "book_title": "Sahih Muslim",
        "author": "Imam Muslim ibn al-Hajjaj (Rahmatullahi Alaih)",
    },
    "tirmidhi": {
        "edition": "eng-tirmidhi",
        "book_title": "Jami at-Tirmidhi",
        "author": "Imam Abu Isa at-Tirmidhi (Rahmatullahi Alaih)",
    },
    "abudawud": {
        "edition": "eng-abudawud",
        "book_title": "Sunan Abi Dawud",
        "author": "Imam Abu Dawud al-Sijistani (Rahmatullahi Alaih)",
    },
}


def _load_log() -> dict:
    return json.loads(LOG_FILE.read_text(encoding="utf-8")) if LOG_FILE.exists() else {}


def _save_log(data: dict) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    LOG_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _download_edition(edition: str) -> dict:
    urls = [
        f"https://cdn.jsdelivr.net/gh/fawazahmed0/hadith-api@1/editions/{edition}.min.json",
        f"https://raw.githubusercontent.com/fawazahmed0/hadith-api/1/editions/{edition}.min.json",
    ]
    last_err = None
    for url in urls:
        try:
            print(f"[DOWNLOADING] {url} ...")
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120, context=SSL_CTX) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            print(f"  [WARN] Failed ({e}), trying fallback mirror...")
    raise RuntimeError(f"Could not download {edition}: {last_err}")


def _upsert_with_retry(batch: list, retries: int = 5) -> int:
    for attempt in range(retries):
        try:
            return upsert_chunks(batch, batch_size=40, namespace=HADITH_NAMESPACE)
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = 4 * (attempt + 1)
            print(f"  [WARN] Transient error ({e}). Retrying in {wait}s...")
            time.sleep(wait)
    return 0


def ingest_collection(slug: str, force: bool = False) -> int:
    cfg = COLLECTIONS[slug]
    log = _load_log()
    key = f"hadith|{cfg['edition']}"
    if key in log and not force:
        print(f"[DONE ALREADY] {cfg['book_title']}: {log[key]['chunks']} chunks in '{HADITH_NAMESPACE}'.")
        return 0

    data = _download_edition(cfg["edition"])
    sections = (data.get("metadata") or {}).get("sections") or {}
    hadiths = data.get("hadiths") or []
    print(f"  Loaded {len(hadiths)} Hadiths from {cfg['book_title']}. Uploading to '{HADITH_NAMESPACE}'...")

    batch, total, skipped = [], 0, 0
    for idx, h in enumerate(hadiths, 1):
        text = str(h.get("text") or "").strip()
        if len(text) < 25:
            skipped += 1
            continue

        h_num = str(h.get("hadithnumber") or idx).strip()
        ref = h.get("reference") or {}
        book_no = str(ref.get("book") or "1").strip()
        sec_name = str(sections.get(book_no) or "").strip()
        jild_lbl = f"Book {book_no} ({sec_name})" if sec_name else f"Book {book_no}"
        safa_lbl = f"Hadith {h_num}"

        header = f"{cfg['book_title']}, {jild_lbl}, {safa_lbl}: "
        parts = split_page(header + text, max_chars=1200, overlap=150)

        for c_idx, chunk in enumerate(parts):
            batch.append({
                "_id": f"{slug}|H{h_num}|{c_idx}",
                "book_title": cfg["book_title"],
                "author": cfg["author"],
                "jild": jild_lbl,
                "safa": safa_lbl,
                "topic_category": "Hadith",
                "language": "English",
                "sub_reference": f"Book {book_no}, Hadith {ref.get('hadith', h_num)}",
                "chunk_text": chunk,
            })
            if len(batch) >= 40:
                total += _upsert_with_retry(batch)
                batch.clear()
                time.sleep(0.35)

        if idx % 500 == 0:
            print(f"  ...processed {idx}/{len(hadiths)} Hadiths ({total} chunks uploaded)")

    if batch:
        total += _upsert_with_retry(batch)

    print(f"[OK] {cfg['book_title']}: {total} chunks live in '{HADITH_NAMESPACE}' (skipped {skipped} empty entries).")
    log[key] = {"book": cfg["book_title"], "namespace": HADITH_NAMESPACE, "chunks": total}
    _save_log(log)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest structured Hadith collections into the 'hadith' Pinecone namespace.")
    parser.add_argument("--book", default="bukhari", choices=list(COLLECTIONS.keys()), help="Which Hadith collection to ingest.")
    parser.add_argument("--force", action="store_true", help="Re-upload even if already logged.")
    args = parser.parse_args()

    count = ingest_collection(args.book, force=args.force)
    print(f"\n=== PHASE 2 ({args.book.upper()}) COMPLETE: {count} new chunks live in '{HADITH_NAMESPACE}' ===")