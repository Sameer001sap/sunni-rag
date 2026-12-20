import os
import re
from typing import TypedDict, Literal, List, Dict, Any
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langgraph.graph import StateGraph, END

from db import search_chunks
from guardrails import input_guardrail_node, output_guardrail_node, LIBRARY_GAP_MSG

load_dotenv()

_ai = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL_NAME = "gemini-3.5-flash-lite"

HINGLISH_GAP_MSG = (
    "Mere current verified library mein is sawal ka Jild aur Safa number ke saath "
    "hawala maujood nahi hai. Barah-e-karam kisi mustanad Sunni Mufti se ruju farmayein."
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
1. Strict Grounding: Answer ONLY using the provided [RETRIEVED CONTEXT]. Never rely on outside training data for Islamic rulings (Masail) or Aqeedah.
2. Mandatory Citations: Every ruling, Hadith, or theological point MUST include its exact reference copied verbatim from the context metadata in this EXACT format (even when replying in Hinglish):
   **Source:** [Book Name], **Jild (Vol):** [X], **Safa (Page):** [Y]
   Include Surah/Ayah or Hadith Book & Number if present in the context.
3. Zero Fabrication: If [RETRIEVED CONTEXT] does not answer the question or lacks Jild/Safa, reply ONLY with this exact sentence:
   "I do not have a verified reference with Jild and Safa number for this specific question in my current library. Please consult a qualified Sunni Mufti."
4. Munazara & Objections: When answering theological challenges or differences with Ghair Muqallid (Ahle Hadees), Deobandi, or Wahabi viewpoints, present:
   (a) The exact objection,
   (b) Authentic Sunni counter-proof (Daleel) with exact Source/Jild/Safa citations,
   (c) Calm, dignified, evidence-backed talking points — strictly Daleel and Adab, zero insults.
5. Reverence (Adab): Always use proper honorifics (ﷺ for Prophet Muhammad, عليه السلام for Prophets, رضي الله عنه for Sahaba and Ahle Bait, رحمة الله عليه for Awliya and classical scholars).
6. Language Rule: Follow the [RESPONSE LANGUAGE] instruction strictly.
   - If HINGLISH: Write the full answer in natural, respectful Hindi/Urdu using English script (Roman Hindi/Urdu, e.g., "Hanafi Fiqh ke mutabiq Wuzu mein chaar Farz hain..."). Never use Devanagari script. Keep the citation line in the exact **Source:** / **Jild (Vol):** / **Safa (Page):** format.
   - If ENGLISH: Write in clear, respectful English.
7. No Topic Stretching: If [RETRIEVED CONTEXT] only contains a general virtue, verse, or loosely related remark (for example, a verse about knowledge) and does NOT directly answer the user's specific question, do NOT invent connecting advice—reply ONLY with the exact refusal sentence in Rule 3.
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
                "MODE: MUNAZARA (if asking how to answer a sectarian objection/debate) or MASLA (daily Fiqh/Aqeedah/Tafsir)\n"
                "LANG: HINGLISH (if written in Hindi/Urdu using English letters like 'kya hai', 'kitne', 'batao') or ENGLISH\n"
                "SEARCH: Clean English search query capturing the core Islamic topic\n\n"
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
            if cleaned and cleaned.lower() != low:
                search_query = f"{q} | {cleaned}"

    return {
        **state,
        "mode": mode,
        "sensitive_fiqh": sensitive,
        "effective_lang": effective_lang,
        "search_query": search_query,
    }


def retrieve_masla_node(state: SunniRAGState) -> SunniRAGState:
    chunks = search_chunks(
        state["search_query"],
        categories=["Fiqh", "Aqeedah", "Tafsir"],
        top_k=6,
        min_score=0.55,
    )
    return {**state, "retrieved_chunks": chunks}


def retrieve_munazara_node(state: SunniRAGState) -> SunniRAGState:
    proofs = search_chunks(
        state["search_query"],
        categories=["Aqeedah", "Tafsir", "Fiqh"],
        top_k=4,
        min_score=0.55,
    )
    debates = search_chunks(
        state["search_query"],
        categories=["Munazara"],
        top_k=4,
        min_score=0.55,
    )
    seen, merged = set(), []
    for c in debates + proofs:
        if c["chunk_id"] not in seen:
            seen.add(c["chunk_id"])
            merged.append(c)
    return {**state, "retrieved_chunks": merged}


def evidence_gate_node(state: SunniRAGState) -> SunniRAGState:
    valid = [
        c for c in state.get("retrieved_chunks", [])
        if c.get("book_title") and c.get("jild") and c.get("safa") and c.get("text")
    ]
    return {**state, "retrieved_chunks": valid, "has_verified_evidence": len(valid) > 0}


def synthesize_answer_node(state: SunniRAGState) -> SunniRAGState:
    blocks = []
    for i, c in enumerate(state["retrieved_chunks"], 1):
        sub = f" | Sub-Ref: {c['sub_reference']}" if c.get("sub_reference") else ""
        blocks.append(
            f"[{i}] Book: {c['book_title']} | Author: {c['author']} | "
            f"Jild: {c['jild']} | Safa: {c['safa']} | Category: {c['topic_category']}{sub}\n"
            f"Text: {c['text']}"
        )
    context_str = "\n\n".join(blocks)

    mode_instruction = (
        "MODE B (Munazara & Daleel): Structure your response into (1) The Objection, "
        "(2) Authentic Sunni Counter-Proof with exact citations, and (3) Calm, Adab-focused Talking Points."
        if state["mode"] == "munazara"
        else "MODE A (Masla-Masail & Aqeedah): Give a clear, respectful, step-by-step answer with exact citations."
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
            + "\nCopy the exact Book, Jild, and Safa verbatim from [RETRIEVED CONTEXT]."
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
    msg = HINGLISH_GAP_MSG if state.get("effective_lang") == "hinglish" else LIBRARY_GAP_MSG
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
    """Return ONLY the chunks actually referenced in the answer, with cleaned excerpts."""
    ans_low = answer.lower()
    cited = []
    seen = set()
    for c in chunks:
        book = str(c.get("book_title", "")).strip()
        jild = str(c.get("jild", "")).strip()
        safa = str(c.get("safa", "")).strip()
        if book.lower() in ans_low and safa.lower() in ans_low:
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

    is_refusal = (not res["output_verified"]) or (answer in (LIBRARY_GAP_MSG, HINGLISH_GAP_MSG))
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