"""Shared, dependency-free quality filters for synthetic utterances."""
import re
from difflib import SequenceMatcher

STOPWORDS = set("""a an the i me my we our you your it its is are was were be been am do does did to of in on at for
from with and or but not no can could would should will shall may might please this that these those there here
as by so if when what where who how which have has had just very any some""".split())

# Phrases that indicate the model echoed the prompt instead of producing an utterance.
LEAK_PATTERNS = [
    r"\bparaphras", r"\brewrite\b", r"\brephrase", r"\bsentence\b", r"\butterance", r"\bintent\b",
    r"\blabel\b", r"\bmake a\b", r"\bwrite a\b", r"\bgenerate\b", r"\bnew user\b", r"\buser message\b",
    r"\bexample", r"\bsynonym", r"\bin other words\b", r"\bdifferent way\b", r"\bsame meaning\b",
    r"^\s*(?:sentence|paraphrase|message|output|answer|question)\s*:", r"https?://", r"\bas an ai\b",
]
_LEAK_RE = re.compile("|".join(LEAK_PATTERNS), re.I)
_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]+|\d+\s*[.)])\s*")


def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()


def tokens(text):
    return norm(text).split()


def content_words(text):
    return {t for t in tokens(text) if t not in STOPWORDS and len(t) > 2}


def clean_line(text):
    text = str(text).replace("\n", " ").strip()
    text = _BULLET_RE.sub("", text).strip().strip("\"'`").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def similarity(a, b):
    """Max of char-level ratio and token Jaccard (cheap near-duplicate score, 0..1)."""
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta, tb = set(na.split()), set(nb.split())
    jac = len(ta & tb) / max(1, len(ta | tb))
    return max(jac, SequenceMatcher(None, na, nb).ratio())


def leakage_reason(text, label=None):
    """Return a reason string if the text looks like leaked instructions / junk, else ''."""
    toks = tokens(text)
    if _LEAK_RE.search(text):
        return "instruction_leakage"
    if label:
        l = str(label).lower()
        if l in text.lower() or norm(l.replace("_", " ")) in norm(text):
            return "label_leakage"
    if len(toks) < 3:
        return "too_short"
    if len(toks) > 30:
        return "too_long"
    if sum(c.isalpha() for c in text) / max(1, len(text)) < 0.6:
        return "non_text"
    if len(set(toks)) / len(toks) < 0.65 or any(toks[i] == toks[i + 1] for i in range(len(toks) - 1)):
        return "repetitive"
    return ""
