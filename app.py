# app.py
"""
LexiScan Mini backend (single-file)
Features:
- POST /upload        : upload .txt (or .pdf if pymupdf installed). Saves extracted text to uploads/<doc_id>.txt
- GET  /document/{id} : returns stored text and word count
- POST /summarize     : returns first N sentences (extractive summarizer)
- GET  /insights/{id} : returns language, simple reading metrics, clause candidates, and rule-based risk scores

Note: install extras for insights:
    pip install langdetect textstat
Optional for PDF support:
    pip install pymupdf
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import os
import uuid
import re

# optional imports
try:
    from langdetect import detect as _langdetect
except Exception:
    _langdetect = None

try:
    import textstat
except Exception:
    textstat = None

# optional PDF lib
try:
    import fitz  # pymupdf
except Exception:
    fitz = None

app = FastAPI(title="LexiScan Mini (Python) - Extended")

# uploads directory
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- request models ---
class SummarizeRequest(BaseModel):
    doc_id: str
    sentences: int = 3

# --- simple sentence splitter (used for summarization & clause scanning) ---
SPLIT_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def split_into_sentences(text: str):
    """Very simple sentence splitter using regex. Good enough for short English text."""
    parts = SPLIT_SENT_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


# --- language detection (fallback to 'en' if langdetect missing or fails) ---
def detect_language(text: str) -> str:
    if _langdetect is None:
        return "en"
    try:
        return _langdetect(text)
    except Exception:
        return "en"


# --- clause detection rules (simple keyword / paragraph-based) ---
CLAUSE_KEYWORDS = {
    "confidentiality": ["confidential", "non-disclosure", "nda", "confidentiality"],
    "liability": ["liability", "liable", "responsibility", "loss", "damage"],
    "termination": ["terminate", "termination", "expiry", "end of term", "terminate this agreement"],
    "indemnity": ["indemnify", "indemnity", "hold harmless"],
    "penalty": ["penalty", "fine", "late fee", "penal"],
    "payment": ["payment", "payable", "invoice", "due", "fees"],
    "jurisdiction": ["jurisdiction", "governing law", "courts", "venue"]
}


def find_clause_candidates(text: str):
    """
    Returns a list of candidate clauses detected by scanning paragraphs and sentences for keywords.
    Each candidate: {"type": <clause_type>, "text": <context_text>}
    """
    candidates = []
    # split into paragraphs (lines separated by blank lines or newline)
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]

    # paragraph-level scan (take paragraph + next paragraph as context)
    for i, p in enumerate(paragraphs):
        low = p.lower()
        for ctype, kws in CLAUSE_KEYWORDS.items():
            for kw in kws:
                if kw in low:
                    context = p
                    if i + 1 < len(paragraphs):
                        context += " " + paragraphs[i + 1]
                    candidates.append({"type": ctype, "text": context})
                    break

    # fallback: sentence-level scan if none found
    if not candidates:
        for s in split_into_sentences(text):
            low = s.lower()
            for ctype, kws in CLAUSE_KEYWORDS.items():
                for kw in kws:
                    if kw in low:
                        candidates.append({"type": ctype, "text": s})
                        break

    return candidates


# --- simple rule-based risk scoring for a clause (0.0 - 1.0) ---
def score_risk_for_clause(clause_text: str, clause_type: str) -> float:
    t = clause_text.lower()
    score = 0.0
    # heuristics per type
    if clause_type == "liability":
        if "not liable" in t or "no liability" in t:
            score += 0.8
        if "limit" in t or "limited liability" in t:
            score += 0.6
    if clause_type == "penalty":
        if any(w in t for w in ["penalty", "fine", "late fee", "penal"]):
            score += 0.8
    if clause_type == "indemnity":
        if "indemnify" in t or "indemnity" in t:
            score += 0.7
    if clause_type == "confidentiality":
        if any(w in t for w in ["confidential", "non-disclosure", "nda"]):
            score += 0.4
    if clause_type == "payment":
        if any(w in t for w in ["payment", "payable", "due", "invoice"]):
            score += 0.3
    # length heuristic: very long/complex clauses get slight increase
    if len(t.split()) > 40:
        score += 0.2
    # clamp
    score = min(1.0, score)
    # round for readability
    return round(score, 2)


# --- document-level insights (uses textstat if available) ---
def document_insights(text: str):
    sentences = split_into_sentences(text)
    words = text.split()
    reading = None
    if textstat is not None:
        try:
            reading = textstat.flesch_reading_ease(text[:5000])
        except Exception:
            reading = None
    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "reading_ease": reading,
    }


# --- PDF extraction helper (if pymupdf installed) ---
def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    if fitz is None:
        raise RuntimeError("pymupdf (fitz) is not installed. Install with: pip install pymupdf")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for page in doc:
        pages.append(page.get_text("text"))
    return "\n".join(pages)


# ---------------------
# Endpoints
# ---------------------

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """
    Upload endpoint.
    - Accepts .txt files.
    - Accepts .pdf files if pymupdf is installed (server will extract text).
    - Saves extracted text to uploads/<doc_id>.txt and returns doc_id.
    """
    filename = file.filename or ""
    lower = filename.lower()
    content = await file.read()

    if lower.endswith(".txt"):
        # decode text
        try:
            text = content.decode("utf-8", errors="ignore")
        except Exception:
            text = str(content)
    elif lower.endswith(".pdf"):
        # require pymupdf
        try:
            text = extract_text_from_pdf_bytes(content)
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"PDF extraction failed: {e}")
    else:
        raise HTTPException(status_code=400, detail="Only .txt or .pdf files are supported in this mini version.")

    # store text
    doc_id = str(uuid.uuid4())
    path = os.path.join(UPLOAD_DIR, f"{doc_id}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    return {"doc_id": doc_id, "filename": filename}


@app.get("/document/{doc_id}")
def get_document(doc_id: str):
    """
    Return stored document text and a simple word-count.
    """
    path = os.path.join(UPLOAD_DIR, f"{doc_id}.txt")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Document not found")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    wc = len(text.split())
    return {"doc_id": doc_id, "word_count": wc, "text": text}


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    """
    Simple extractive summarizer: return first N sentences.
    Body: { "doc_id": "<id>", "sentences": 3 }
    """
    path = os.path.join(UPLOAD_DIR, f"{req.doc_id}.txt")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Document not found")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    sentences = split_into_sentences(text)
    n = max(1, int(req.sentences))
    summary = " ".join(sentences[:n])
    return {"doc_id": req.doc_id, "summary": summary, "sentences_returned": n}


@app.get("/insights/{doc_id}")
def insights(doc_id: str):
    """
    Returns:
    - detected language (simple)
    - document insights: word_count, sentence_count, reading_ease (if textstat installed)
    - clause_candidates: list of {type, text, risk_score}
    """
    path = os.path.join(UPLOAD_DIR, f"{doc_id}.txt")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Document not found")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    lang = detect_language(text)
    meta = document_insights(text)
    candidates = find_clause_candidates(text)
    # add risk score for each candidate
    for c in candidates:
        c["risk_score"] = score_risk_for_clause(c["text"], c["type"])

    return {
        "doc_id": doc_id,
        "language": lang,
        "insights": meta,
        "clause_candidates": candidates,
    }
