import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict, Literal, List, Dict, Any, Tuple
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langgraph.graph import StateGraph, END

from db import search_chunks, NAMESPACE
from guardrails import (
    input_guardrail_node,
    output_guardrail_node,
    LIBRARY_GAP_MSG,
    CITATION_REGEX,
)

load_dotenv()

_ai = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL_NAME = "gemini-3.5-flash-lite"

QURAN_NAMESPACE = "quran-tafsir"
HADITH_NAMESPACE = "hadith"

HINGLISH_GAP_MSG = (
    "Mere current verified library mein is sawal ka Jild aur Safa number ke saath "
    "hawala maujood nahi hai. Barah-e-karam kisi mustanad Sunni Mufti se ruju farmayein."
)

QUOTA_EXCEEDED_MSG = (
    "Vector search is temporarily paused because Pinecone's monthly embedding token limit "
    "has been reached. Your library is safe—please retry after the monthly reset."
)

HINGLISH_QUOTA_MSG = (
    "Pinecone ka monthly embedding token limit abhi poora ho chuka hai, isliye search "
    "temporarily ruka hua hai. Aapki books safe hain—limit reset hone ke baad phir try karein."
)

SENSITIVE_KEYWORDS = (
    "kufr", "kafir", "takfir", "fatwa", "gustakh", "blasphem", "murtad", "shirk",
    "talaq", "divorce", "khula", "halala", "iddat", "nikah", "wirasat", "inheritance",
)

HINGLISH_MARKERS = {
    "kya", "kyun", "kaise", "kitne", "kisko", "kahan", "kab", "kaun",
    "hai", "hain", "tha", "thi", "nahi", "nhi", "aur", "mein", "me",
    "hum", "aap", "agar", "toh", "batao", "batayen", "samjhayen",
    "karna", "karein", "hota", "hoti", "jaiz", "najaiz", "farz", "sahi", "galat",
}

SYSTEM_PROMPT = """You are a respectful, scholarly AI Research Assistant dedicated strictly to the creed (Aqeedah) and jurisprudence (Fiqh - Hanafi) of Ahle Sunnat Wal Jamaat (Maslak-e-Ala Hazrat).

### CORE RULES (NON-NEGOTIABLE):
1. Strict Grounding: Answer ONLY using the provided [RETRIEVED CONTEXT]. Never quote any Quran Ayah, Hadith number, or Fiqh ruling from outside training memory.
2. Inline Citations Only: Place each reference directly beneath the specific ruling, Ayah, or Hadith it supports in this EXACT format (even in Hinglish):
   **Source:** [Book Name], **Jild (Vol):** [X], **Safa (Page):** [Y]
   NEVER list or dump bare Source lines at the top before the answer starts.
3. Zero Fabrication: If [RETRIEVED CONTEXT] does not directly answer the question or lacks verified metadata, reply ONLY with this exact sentence:
   "I do not have a verified reference with Jild and Safa number for this specific question in my current library. Please consult a qualified Sunni Mufti."
4. Strict Relevance & Proof Hierarchy:
   - You do NOT need to cite every retrieved passage. SILENTLY SKIP any Quran Ayah or Hadith that does not genuinely prove the exact topic asked (for example, do not cite a Ruqya healing Hadith for Fatiha Khwani / Isaal-e-Sawab or an unrelated verse for Niyyah).
   - When genuinely relevant Quran/Hadith evidence is present, show it FIRST, followed by the Hanafi Fiqh / Tafsir / Sunni scholarly explanation (such as Bahar-e-Shariat, Al-Hidayah, Mukhtasar al-Quduri, Ja'al Haq, Husam-ul-Haramain, or Tafsir Noor-ul-Irfan).
   - NEVER use a bare Hadith to override or contradict a Hanafi Fiqh ruling. If only a bare Hadith is retrieved without Hanafi Fiqh/Tafsir context, present it faithfully and advise consulting a Sunni Mufti for its juristic application.
   - If a Fiqh/Munazara passage answers the question well but NO directly relevant Quran Ayah or Hadith is present in the retrieved context, give the verified scholarly answer and add one honest line at the bottom:
     English: "Note: A direct Quranic verse or Hadith quote was not retrieved in this excerpt."
     Hinglish: "Note: Is excerpt mein direct Quranic Ayah ya Hadith quote retrieve nahi hua."
5. Clean Output Formatting:
   - Use **Bold Labels** for section headings. Do NOT output raw Markdown hashes (`###`), horizontal rules (`---`), or internal tags like `(Track 1)` or `(Track 2)`.
6. Munazara & Objections: When answering sectarian challenges (Ghair Muqallid, Deobandi, Wahabi), structure as:
   **1. The Objection**
   **2. Authentic Sunni Counter-Proof** (citing only genuinely relevant proofs inline)
   **3. Calm, Adab-focused Talking Points** — strictly Daleel and Adab, zero insults.
7. Reverence (Adab):
   - Prophet Muhammad: ﷺ | Other Prophets: عليه السلام
   - Sahaba & Ahle Bait ONLY (e.g., Hazrat 'Umar, Hazrat Abu Hurairah, Sayyidah Aisha): رضي الله عنه / رضي الله عنها
   - Classical & Sunni Scholars (Imam Bukhari, Imam Muslim, Imam Tirmidhi, Imam Abu Dawud, Imam Nasa'i, Imam Ibn Majah, Imam Malik, Imam Abu Hanifa, Imam Marghinani, Imam Quduri, Ala Hazrat, Mufti Amjad Ali Azmi, Mufti Ahmad Yar Khan Naeemi, etc.): ALWAYS use رحمة الله عليه (NEVER رضي الله عنه).
8. Language Rule: Follow [RESPONSE LANGUAGE] strictly.
   - If HINGLISH: Write natural, respectful Hindi/Urdu in English script only (never Devanagari). Keep **Source:** / **Jild (Vol):** / **Safa (Page):** verbatim.
   - If ENGLISH: Write clear, respectful English.
9. No Topic Stretching: If [RETRIEVED CONTEXT] only contains loosely related text and does NOT directly answer the user's question, use the exact refusal sentence in Rule 3.
"""


class SunniRAGState(TypedDict):
    user_query: str
    search_query: str
    reply_lang: Literal["auto", "english", "hinglish"]
    effective_lang: Literal["english", "hinglish"]
    input_safe: bool
    block_reason: str
    mode: Literal["masla_aqeedah", "munazara"]
    sensitive_fiqh: bool
    search_error: str
    retrieved_chunks: List[Dict[str, Any]]
    has_verified_evidence: bool
    draft_answer: str
    final_answer: str
    output_verified: bool
    verification_errors: List[str]
    retry_count: int


def _looks_hinglish(text: str) -> bool:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & HINGLISH_MARKERS) >= 2


def _analyze_query(q: str) -> str:
    try:
        resp = _ai.models.generate_content(
            model=MODEL_NAME,
            contents=(
                "Analyze this Islamic question and reply in EXACTLY 3 lines:\n"
                "MODE: MUNAZARA (if asking how to answer a sectarian objection/debate) or MASLA (daily Fiqh/Aqeedah/Quran/Hadith)\n"
                "LANG: HINGLISH (if written in Hindi/Urdu using English letters like 'kya hai', 'kitne', 'batao') or ENGLISH\n"
                "SEARCH: Clean English Islamic search query translating Urdu/Hinglish terms "
                "(e.g., 'Durood o Salam' -> 'send blessings and peace upon the Prophet salawat', "
                "'Fatiha Isaal-e-Sawab' -> 'conveying reward to the deceased charity dua')\n\n"
                f"Question: {q}"
            ),
        )
        return (resp.text or "").strip()
    except Exception:
        return ""


def intent_router_node(state: SunniRAGState) -> SunniRAGState:
    q = state["user_query"]
    low = q.lower()
    munazara_hints = (
        "munazara", "objection", "aitraz", "etraz", "wahabi", "deobandi",
        "ghair muqallid", "ahle hadees", "ahl-e-hadith", "debate", "counter",
        "respond to", "reply to", "jawab", "bidah", "bidaat", "shirk", "daleel",
    )
    mode: Literal["masla_aqeedah", "munazara"] = (
        "munazara" if any(k in low for k in munazara_hints) else "masla_aqeedah"
    )
    sensitive = any(k in low for k in SENSITIVE_KEYWORDS)
    effective_lang: Literal["english", "hinglish"] = (
        "hinglish"
        if (state["reply_lang"] == "hinglish" or (state["reply_lang"] == "auto" and _looks_hinglish(q)))
        else "english"
    )
    search_query = q

    for line in _analyze_query(q).splitlines():
        up = line.strip().upper()
        if up.startswith("MODE:"):
            mode = "munazara" if "MUNAZARA" in up else "masla_aqeedah"
        elif up.startswith("LANG:") and state["reply_lang"] == "auto" and not _looks_hinglish(q):
            effective_lang = "hinglish" if "HINGLISH" in up else "english"
        elif up.startswith("SEARCH:"):
            cleaned = line.split(":", 1)[1].strip()
            if cleaned:
                search_query = cleaned

    return {
        **state,
        "mode": mode,
        "sensitive_fiqh": sensitive,
        "effective_lang": effective_lang,
        "search_query": search_query,
    }


def _safe_search(
    query: str,
    categories: List[str],
    top_k: int,
    min_score: float,
    namespace: str,
) -> Tuple[List[Dict[str, Any]], str]:
    try:
        return search_chunks(query, categories=categories, top_k=top_k, min_score=min_score, namespace=namespace), ""
    except Exception as e:
        msg = str(e).lower()
        if any(k in msg for k in ("monthly_limit_exceeded", "resource_exhausted", "429", "quota")):
            return [], "quota_exceeded"
        return [], "search_error"


def _cap_per_book(chunks: List[Dict[str, Any]], max_per_book: int = 2) -> List[Dict[str, Any]]:
    """Prevents a single large book from crowding out other scholars/collections."""
    counts: Dict[str, int] = {}
    kept = []
    for c in sorted(chunks, key=lambda x: float(x.get("score", 0.0)), reverse=True):
        bk = str(c.get("book_title", "")).strip().lower()
        if counts.get(bk, 0) < max_per_book:
            counts[bk] = counts.get(bk, 0) + 1
            kept.append(c)
    return kept


def _merge_dedup(*lists: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, merged = set(), []
    for lst in lists:
        for c in lst:
            cid = c["chunk_id"]
            if cid not in seen:
                seen.add(cid)
                merged.append(c)
    return merged


def retrieve_masla_node(state: SunniRAGState) -> SunniRAGState:
    q = state["search_query"]
    raw_q = f"{state['user_query']} | {q}" if q.lower() != state["user_query"].lower() else q
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_fiqh = ex.submit(_safe_search, raw_q, ["Fiqh", "Aqeedah", "Munazara"], 8, 0.55, NAMESPACE)
        f_tafsir = ex.submit(_safe_search, q, ["Tafsir"], 3, 0.57, QURAN_NAMESPACE)
        f_quran = ex.submit(_safe_search, q, ["Quran"], 4, 0.62, QURAN_NAMESPACE)
        f_hadith = ex.submit(_safe_search, q, ["Hadith", "Hadith_Sharh"], 8, 0.62, HADITH_NAMESPACE)
        r_fiqh, e1 = f_fiqh.result()
        r_tafsir, e2 = f_tafsir.result()
        r_quran, e3 = f_quran.result()
        r_hadith, e4 = f_hadith.result()

    errs = [e for e in (e1, e2, e3, e4) if e]
    search_error = "quota_exceeded" if "quota_exceeded" in errs else (errs[0] if errs else "")
    fiqh_top = _cap_per_book(r_fiqh, max_per_book=3)[:5]
    hadith_top = _cap_per_book(r_hadith, max_per_book=2)[:3]
    merged = _merge_dedup(fiqh_top, r_tafsir[:2], r_quran[:3], hadith_top)
    return {**state, "retrieved_chunks": merged, "search_error": search_error}


def retrieve_munazara_node(state: SunniRAGState) -> SunniRAGState:
    q = state["search_query"]
    raw_q = f"{state['user_query']} | {q}" if q.lower() != state["user_query"].lower() else q
    with ThreadPoolExecutor(max_workers=5) as ex:
        f_deb = ex.submit(_safe_search, raw_q, ["Munazara"], 6, 0.55, NAMESPACE)
        f_fiqh = ex.submit(_safe_search, raw_q, ["Aqeedah", "Fiqh"], 6, 0.55, NAMESPACE)
        f_tafsir = ex.submit(_safe_search, q, ["Tafsir"], 3, 0.57, QURAN_NAMESPACE)
        f_quran = ex.submit(_safe_search, q, ["Quran"], 3, 0.62, QURAN_NAMESPACE)
        f_hadith = ex.submit(_safe_search, q, ["Hadith", "Hadith_Sharh"], 8, 0.62, HADITH_NAMESPACE)
        r_deb, e1 = f_deb.result()
        r_fiqh, e2 = f_fiqh.result()
        r_tafsir, e3 = f_tafsir.result()
        r_quran, e4 = f_quran.result()
        r_hadith, e5 = f_hadith.result()

    errs = [e for e in (e1, e2, e3, e4, e5) if e]
    search_error = "quota_exceeded" if "quota_exceeded" in errs else (errs[0] if errs else "")
    scholarly_pool = _merge_dedup(r_deb, r_fiqh)
    scholarly_top = _cap_per_book(scholarly_pool, max_per_book=3)[:5]
    hadith_top = _cap_per_book(r_hadith, max_per_book=2)[:3]
    merged = _merge_dedup(scholarly_top, r_tafsir[:2], r_quran[:3], hadith_top)
    return {**state, "retrieved_chunks": merged, "search_error": search_error}


def evidence_gate_node(state: SunniRAGState) -> SunniRAGState:
    valid = [
        c for c in state.get("retrieved_chunks", [])
        if c.get("book_title") and c.get("jild") and c.get("safa") and c.get("text")
    ]
    return {**state, "retrieved_chunks": valid, "has_verified_evidence": len(valid) > 0}


def synthesize_answer_node(state: SunniRAGState) -> SunniRAGState:
    scholarly, primary = [], []
    for i, c in enumerate(state["retrieved_chunks"], 1):
        sub = f" | Sub-Ref: {c['sub_reference']}" if c.get("sub_reference") else ""
        entry = (
            f"[{i}] Book: {c['book_title']} | Author: {c['author']} | "
            f"Jild: {c['jild']} | Safa: {c['safa']} | Category: {c['topic_category']}{sub}\n"
            f"Text: {c['text']}"
        )
        if c.get("topic_category") in ("Quran", "Hadith"):
            primary.append(entry)
        else:
            scholarly.append(entry)

    context_parts = []
    if scholarly:
        context_parts.append("[HANAFI FIQH, AQEEDAH, TAFSIR & MUNAZARA SOURCES]\n" + "\n\n".join(scholarly))
    if primary:
        context_parts.append("[PRIMARY QURAN & HADITH SOURCES — USE ONLY IF DIRECTLY RELEVANT]\n" + "\n\n".join(primary))
    context_str = "\n\n---\n\n".join(context_parts)

    mode_instruction = (
        "MODE B (Munazara & Daleel): Use bold headings **1. The Objection**, **2. Authentic Sunni Counter-Proof** "
        "(only genuinely relevant proofs inline), and **3. Calm, Adab-focused Talking Points**."
        if state["mode"] == "munazara"
        else "MODE A (Masla-Masail, Quran & Hadith): Use bold headings only (no ###, no ---, no Track labels). Cite each genuinely relevant source inline right beneath the point it backs."
    )

    lang_instruction = (
        "HINGLISH (Write Hindi/Urdu in English script only; keep **Source:**, **Jild (Vol):**, **Safa (Page):** verbatim)."
        if state["effective_lang"] == "hinglish"
        else "ENGLISH"
    )

    retry_note = ""
    if state.get("verification_errors"):
        retry_note = (
            "\n\n[FIX REQUIRED FROM PREVIOUS DRAFT]: "
            + "; ".join(state["verification_errors"])
            + "\nCopy exact Book, Jild, and Safa verbatim inline right below the point it supports."
        )

    prompt = (
        f"{mode_instruction}\n"
        f"[RESPONSE LANGUAGE]: {lang_instruction}\n\n"
        f"[RETRIEVED CONTEXT]\n{context_str}\n\n"
        f"[USER QUESTION]\n{state['user_query']}{retry_note}"
    )

    resp = _ai.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return {**state, "draft_answer": (resp.text or "").strip()}


def library_gap_fallback_node(state: SunniRAGState) -> SunniRAGState:
    is_hinglish = state.get("effective_lang") == "hinglish"
    if not state.get("retrieved_chunks") and state.get("search_error") == "quota_exceeded":
        msg = HINGLISH_QUOTA_MSG if is_hinglish else QUOTA_EXCEEDED_MSG
    else:
        msg = HINGLISH_GAP_MSG if is_hinglish else LIBRARY_GAP_MSG
    return {**state, "output_verified": False, "final_answer": msg}


def _build_graph():
    wf = StateGraph(SunniRAGState)
    wf.add_node("input_guardrail", input_guardrail_node)
    wf.add_node("intent_router", intent_router_node)
    wf.add_node("retrieve_masla", retrieve_masla_node)
    wf.add_node("retrieve_munazara", retrieve_munazara_node)
    wf.add_node("evidence_gate", evidence_gate_node)
    wf.add_node("synthesize_answer", synthesize_answer_node)
    wf.add_node("output_guardrail", output_guardrail_node)
    wf.add_node("library_gap_fallback", library_gap_fallback_node)

    wf.set_entry_point("input_guardrail")
    wf.add_conditional_edges("input_guardrail", lambda s: "intent_router" if s["input_safe"] else END)
    wf.add_conditional_edges("intent_router", lambda s: "retrieve_munazara" if s["mode"] == "munazara" else "retrieve_masla")
    wf.add_edge("retrieve_masla", "evidence_gate")
    wf.add_edge("retrieve_munazara", "evidence_gate")
    wf.add_conditional_edges("evidence_gate", lambda s: "synthesize_answer" if s["has_verified_evidence"] else "library_gap_fallback")
    wf.add_edge("synthesize_answer", "output_guardrail")
    wf.add_conditional_edges(
        "output_guardrail",
        lambda s: END if s["output_verified"] else ("synthesize_answer" if s["retry_count"] < 2 else "library_gap_fallback"),
    )
    wf.add_edge("library_gap_fallback", END)
    return wf.compile()


rag_graph = _build_graph()


def _clean_excerpt(raw: str, max_len: int = 650) -> str:
    """Replaces legacy PDF Arabic-font mojibake and trims mid-word starts."""
    txt = str(raw or "").strip()
    txt = re.sub(
        r"(?:[^\x00-\x7F\u0600-\u06FF]|[#$%@~^`<>={}])+(?:[\s\w'.,:;()\-/]*(?:[^\x00-\x7F\u0600-\u06FF]|[#$%@~^`<>={}])+)*",
        " [Arabic text in original PDF] ",
        txt,
    )
    txt = re.sub(r"(\[Arabic text in original PDF\]\s*)+", "[Arabic text in original PDF] ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if txt and txt[0].islower() and " " in txt[:20]:
        txt = "..." + txt.split(" ", 1)[1]
    return txt[:max_len]


def _filter_cited_sources(answer: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return ONLY chunks matching an exact (book, jild, safa) citation line in the answer."""
    parsed_cites = [
        (
            m.group("book").strip().lower(),
            m.group("jild").strip().lower(),
            m.group("safa").strip().lower().rstrip("."),
        )
        for m in CITATION_REGEX.finditer(answer)
    ]
    cited = []
    seen = set()
    for c in chunks:
        book = str(c.get("book_title", "")).strip()
        jild = str(c.get("jild", "")).strip()
        safa = str(c.get("safa", "")).strip()
        bl, jl, sl = book.lower(), jild.lower(), safa.lower()
        matched = any(
            (cb in bl or bl in cb) and cj == jl and cs == sl
            for (cb, cj, cs) in parsed_cites
        )
        if matched:
            key = (book, jild, safa)
            if key in seen:
                continue
            seen.add(key)
            cited.append({
                "book": book,
                "author": c.get("author", ""),
                "jild": jild,
                "safa": safa,
                "is_ocr_section": safa.startswith("Sec-"),
                "score": round(float(c.get("score", 0.0)), 3),
                "excerpt": _clean_excerpt(c.get("text", "")),
            })
    return cited


def ask_agent(query: str, reply_lang: Literal["auto", "english", "hinglish"] = "auto") -> Dict[str, Any]:
    init_state: SunniRAGState = {
        "user_query": query,
        "search_query": query,
        "reply_lang": reply_lang,
        "effective_lang": "hinglish" if reply_lang == "hinglish" else "english",
        "input_safe": True,
        "block_reason": "",
        "mode": "masla_aqeedah",
        "sensitive_fiqh": False,
        "search_error": "",
        "retrieved_chunks": [],
        "has_verified_evidence": False,
        "draft_answer": "",
        "final_answer": "",
        "output_verified": False,
        "verification_errors": [],
        "retry_count": 0,
    }
    res = rag_graph.invoke(init_state)
    answer = res["final_answer"]
    if answer == LIBRARY_GAP_MSG and res["effective_lang"] == "hinglish":
        answer = HINGLISH_GAP_MSG

    is_refusal = (not res["output_verified"]) or (
        answer in (LIBRARY_GAP_MSG, HINGLISH_GAP_MSG, QUOTA_EXCEEDED_MSG, HINGLISH_QUOTA_MSG)
    )
    cited_sources = [] if is_refusal else _filter_cited_sources(answer, res.get("retrieved_chunks", []))

    if is_refusal or not cited_sources:
        citation_grade = "none"
    elif any(s["is_ocr_section"] for s in cited_sources):
        citation_grade = "ocr_section"
    else:
        citation_grade = "verified_page"

    return {
        "mode": res["mode"],
        "language": res["effective_lang"],
        "verified": not is_refusal,
        "citation_grade": citation_grade,
        "sensitive": res["sensitive_fiqh"],
        "sources_used": cited_sources,
        "answer": answer,
    }