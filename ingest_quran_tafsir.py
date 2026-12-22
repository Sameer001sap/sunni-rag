import argparse
import json
import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

from db import upsert_chunks
from ingest import split_page

SSL_CTX = ssl._create_unverified_context()
HEADERS = {"User-Agent": "SunniRAG-LibraryBuilder/1.0"}
LOG_FILE = Path("books/ingested_log.json")
QURAN_NAMESPACE = "quran-tafsir"

KANZUL_IMAN_URL = "https://api.alquran.cloud/v1/quran/en.ahmedraza"
NOOR_UL_IRFAN_ITEM = "NoorUlIrfanEnglishCOMPLETEV1AndV2"


def _load_log() -> dict:
    return json.loads(LOG_FILE.read_text(encoding="utf-8")) if LOG_FILE.exists() else {}


def _save_log(data: dict) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    LOG_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=90, context=SSL_CTX) as r:
        return r.read()


def _upsert_with_retry(batch: list, retries: int = 4) -> int:
    for attempt in range(retries):
        try:
            return upsert_chunks(batch, batch_size=30, namespace=QURAN_NAMESPACE)
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = 3 * (attempt + 1)
            print(f"  [WARN] Transient error ({e}). Retrying in {wait}s...")
            time.sleep(wait)
    return 0


def ingest_kanzul_iman(force: bool = False) -> int:
    log = _load_log()
    key = "quran|Kanz-ul-Iman|en.ahmedraza"
    if key in log and not force:
        print(f"[DONE ALREADY] Holy Quran (Kanz-ul-Iman): {log[key]['chunks']} chunks in '{QURAN_NAMESPACE}'.")
        return 0

    print("\n[DOWNLOADING] Holy Quran (Kanz-ul-Iman - English) from AlQuran Cloud...")
    payload = json.loads(_fetch_bytes(KANZUL_IMAN_URL).decode("utf-8"))
    surahs = payload.get("data", {}).get("surahs", [])
    print(f"  Loaded {len(surahs)} Surahs. Grouping by Ruku and uploading to '{QURAN_NAMESPACE}'...")

    batch, total = [], 0
    for surah in surahs:
        s_num = surah["number"]
        s_name = surah["englishName"]
        ayahs = surah.get("ayahs", [])

        # Group ayahs by Ruku (keeping chunks under ~1,300 chars for sharp vector search)
        groups, cur_group, cur_ruku, cur_len = [], [], None, 0
        for a in ayahs:
            line = f"({s_num}:{a['numberInSurah']}) {a['text'].strip()}"
            ruku = a.get("ruku")
            if cur_group and (ruku != cur_ruku or cur_len + len(line) > 1300):
                groups.append(cur_group)
                cur_group, cur_len = [], 0
            cur_group.append(a)
            cur_ruku = ruku
            cur_len += len(line) + 1
        if cur_group:
            groups.append(cur_group)

        for grp in groups:
            a_start = grp[0]["numberInSurah"]
            a_end = grp[-1]["numberInSurah"]
            juz = grp[0].get("juz", "")
            ruku = grp[0].get("ruku", "")
            safa_lbl = f"Ayah {a_start}" if a_start == a_end else f"Ayah {a_start}-{a_end}"
            text_body = f"Surah {s_num} {s_name} ({safa_lbl}):\n" + "\n".join(
                f"({s_num}:{a['numberInSurah']}) {a['text'].strip()}" for a in grp
            )

            batch.append({
                "_id": f"KanzulIman|S{s_num}|A{a_start}-{a_end}",
                "book_title": "Holy Quran (Kanz-ul-Iman)",
                "author": "Imam Ahmad Raza Khan Qadri (Rahmatullahi Alaih)",
                "jild": f"Surah {s_num} ({s_name})",
                "safa": safa_lbl,
                "topic_category": "Quran",
                "language": "English",
                "sub_reference": f"Para {juz}, Ruku {ruku}",
                "chunk_text": text_body,
            })
            if len(batch) >= 30:
                total += _upsert_with_retry(batch)
                batch.clear()
                time.sleep(0.4)

        if s_num % 20 == 0:
            print(f"  ...processed up to Surah {s_num}/114 ({total} chunks uploaded)")

    if batch:
        total += _upsert_with_retry(batch)

    print(f"[OK] Holy Quran (Kanz-ul-Iman): {total} chunks live in namespace '{QURAN_NAMESPACE}'.")
    log[key] = {"book": "Holy Quran (Kanz-ul-Iman)", "namespace": QURAN_NAMESPACE, "chunks": total}
    _save_log(log)
    return total


def ingest_noor_ul_irfan(force: bool = False) -> int:
    log = _load_log()
    key = f"tafsir|{NOOR_UL_IRFAN_ITEM}"
    if key in log and not force:
        print(f"[DONE ALREADY] Tafsir Noor-ul-Irfan: {log[key]['chunks']} chunks in '{QURAN_NAMESPACE}'.")
        return 0

    print(f"\n[CHECKING] archive.org/details/{NOOR_UL_IRFAN_ITEM} for Tafsir Noor-ul-Irfan...")
    meta = json.loads(_fetch_bytes(f"https://archive.org/metadata/{NOOR_UL_IRFAN_ITEM}").decode("utf-8"))
    txts = [f for f in meta.get("files", []) if str(f.get("name", "")).lower().endswith("_djvu.txt")]
    if not txts:
        print("[SKIP] No OCR text file found for Tafsir Noor-ul-Irfan.")
        return 0

    best = max(txts, key=lambda x: int(x.get("size") or 0))
    url = f"https://archive.org/download/{NOOR_UL_IRFAN_ITEM}/{urllib.parse.quote(best['name'])}"
    print(f"[DOWNLOADING] {best['name']} ({int(best.get('size') or 0)/1e6:.1f} MB)...")
    raw = _fetch_bytes(url).decode("utf-8", errors="ignore")

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw) if len(p.strip()) >= 60]
    sections, buf, sec_no = [], "", 1
    for p in paragraphs:
        if len(buf) + len(p) > 2200 and buf:
            sections.append((f"Sec-{sec_no}", buf))
            sec_no += 1
            buf = p
        else:
            buf = f"{buf}\n{p}".strip()
    if buf:
        sections.append((f"Sec-{sec_no}", buf))

    print(f"  Parsed {len(sections)} Tafsir sections. Uploading to '{QURAN_NAMESPACE}'...")
    batch, total = [], 0
    for idx, (safa_lbl, sec_text) in enumerate(sections, 1):
        for c_idx, chunk in enumerate(split_page(sec_text)):
            batch.append({
                "_id": f"NoorUlIrfan|1-2|{safa_lbl}|{c_idx}",
                "book_title": "Tafsir Noor-ul-Irfan",
                "author": "Mufti Ahmad Yar Khan Naeemi (Rahmatullahi Alaih)",
                "jild": "1-2",
                "safa": safa_lbl,
                "topic_category": "Tafsir",
                "language": "English",
                "chunk_text": chunk,
            })
            if len(batch) >= 30:
                total += _upsert_with_retry(batch)
                batch.clear()
                time.sleep(0.5)
        if idx % 100 == 0:
            print(f"  ...processed {idx}/{len(sections)} sections ({total} chunks uploaded)")

    if batch:
        total += _upsert_with_retry(batch)

    print(f"[OK] Tafsir Noor-ul-Irfan: {total} chunks live in namespace '{QURAN_NAMESPACE}'.")
    log[key] = {"book": "Tafsir Noor-ul-Irfan", "namespace": QURAN_NAMESPACE, "chunks": total}
    _save_log(log)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Kanz-ul-Iman and Tafsir Noor-ul-Irfan into quran-tafsir namespace.")
    parser.add_argument("--quran-only", action="store_true", help="Upload Kanz-ul-Iman only first.")
    parser.add_argument("--force", action="store_true", help="Re-upload even if logged.")
    args = parser.parse_args()

    grand = ingest_kanzul_iman(force=args.force)
    if not args.quran_only:
        grand += ingest_noor_ul_irfan(force=args.force)
    print(f"\n=== PHASE 1 COMPLETE: {grand} new chunks live in '{QURAN_NAMESPACE}' ===")