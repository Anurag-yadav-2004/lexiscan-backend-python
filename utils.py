# utils.py
import re

# Attempt optional imports safely
try:
    from langdetect import detect
except Exception:
    detect = None

try:
    import textstat
except Exception:
    textstat = None


# -----------------------------
# Clause keyword dictionary
# -----------------------------
CLAUSE_KEYWORDS = {
    "confidentiality": ["confidential", "non-disclosure", "nda", "confidentiality"],
    "liability": ["liability", "liable", "responsibility", "loss", "damage", "liable for"],
    "termination": ["terminate", "termination", "expiry", "end of term"],
    "indemnity": ["indemnify", "indemnity", "hold harmless"],
    "penalty": ["penalty", "fine", "late fee", "penal"],
    "payment": ["payment", "payable", "invoice", "due", "fees"],
    "jurisdiction": ["jurisdiction", "governing law", "courts", "venue"]
}


# -----------------------------
# Simple sentence splitter
# -----------------------------
SPLIT_SENT_RE = re.compile(r'(?<=[.!?])\s+')


def split_into_sentences(text: str):
    """Split text into sentences using simple regex."""
    return [s.strip() for s in SPLIT_SENT_RE.split(text.strip()) if s.strip()]


# -----------------------------
# Language detection
# -----------------------------
def detect_language(text: str) -> str:
    """Detect language, fallback to English."""
    if detect is None:
        return "en"
    try:
        return detect(text)
    except Exception:
        return "en"


# -----------------------------
# Clause candidate detection
# -----------------------------
def find_clause_candidates(text: str):
    """
    Find possible clauses by scanning paragraphs and sentences using keyword rules.
    Returns list of {type, text}.
    """
    candidates = []

    # Paragraph splitting
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]

    # Scan paragraphs
    for i, paragraph in enumerate(paragraphs):
        lower = paragraph.lower()
        for ctype, kws in CLAUSE_KEYWORDS.items():
            if any(kw in lower for kw in kws):
                # include next paragraph for more context
                context = paragraph
                if i + 1 < len(paragraphs):
                    context += " " + paragraphs[i + 1]
                candidates.append({"type": ctype, "text": context})
                break

    # Fallback: sentence-level scanning
    if not candidates:
        for sentence in split_into_sentences(text):
            lower = sentence.lower()
            for ctype, kws in CLAUSE_KEYWORDS.items():
                if any(kw in lower for kw in kws):
                    candidates.append({"type": ctype, "text": sentence})
                    break

    return candidates


# -----------------------------
# Risk scoring (rule-based)
# -----------------------------
def score_risk_for_clause(clause_text: str, clause_type: str) -> float:
    t = clause_text.lower()
    score = 0.0

    # Liability risks
    if clause_type == "liability":
        if "not liable" in t or "no liability" in t or "limited liability" in t:
            score += 0.8
        if "loss" in t or "damage" in t:
            score += 0.3

    # Penalty risks
    if clause_type == "penalty":
        if any(w in t for w in ["penalty", "fine", "late fee", "penal"]):
            score += 0.8

    # Indemnity risks
    if clause_type == "indemnity":
        if "indemnify" in t or "indemnity" in t or "hold harmless" in t:
            score += 0.7

    # Confidentiality risks
    if clause_type == "confidentiality":
        if "confidential" in t:
            score += 0.4

    # Payment risks
    if clause_type == "payment":
        if any(w in t for w in ["payment", "payable", "invoice"]):
            score += 0.3

    # Long/complex clause penalty
    if len(t.split()) > 40:
        score += 0.2

    return round(min(score, 1.0), 2)


# -----------------------------
# Document insights
# -----------------------------
def document_insights(text: str):
    """
    Returns simple readability metrics:
    - word_count
    - sentence_count
    - reading_ease (if textstat installed, else None)
    """
    sentences = split_into_sentences(text)
    words = text.split()

    if textstat is not None:
        try:
            reading = textstat.flesch_reading_ease(text[:5000])
        except Exception:
            reading = None
    else:
        reading = None

    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "reading_ease": reading
    }
