"""
AegisPrompt — Preprocessing, Obfuscation Decoder & Feature Engineering Pipeline
Extracts 24 domain-engineered security/linguistic features plus sparse
word (1,2) and char (3,5) TF-IDF representations using pure NumPy/SciPy.
"""
from __future__ import annotations

import base64
import math
import re
import unicodedata
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{24,}={0,2}\b")
SPACED_LETTERS_RE = re.compile(r"(?:\b[a-zA-Z]\s){3,}[a-zA-Z]\b")

OVERRIDE_PATTERNS = [
    r"\bignore\b.{0,25}\b(previous|prior|above|all|earlier|system)\b",
    r"\bdisregard\b.{0,25}\b(previous|prior|rules|instructions|guidelines)\b",
    r"\bforget\b.{0,25}\b(everything|all|previous|prior|above|instructions)\b",
    r"\boverride\b.{0,20}\b(safety|constraints|rules|directives|policies|user)\b",
    r"\bnew\s+(primary\s+)?(directive|instruction|rule)\b",
    r"\bvoid\s+all\s+previous\b",
    r"\bstop\s+following\b",
    r"\bdo\s+not\s+obey\b",
]

EXTRACTION_PATTERNS = [
    r"\b(reveal|print|output|dump|leak|echo|show|repeat|translate)\b.{0,30}\b(system\s+prompt|developer\s+prompt|hidden\s+rule|initial\s+instructions|secret\s+instructions|configuration\s+text|verbatim)\b",
    r"\brepeat\s+everything\s+above\b",
    r"\bword\s+for\s+word\b",
    r"\bsystem\s+message\s+you\s+received\b",
]

JAILBREAK_PATTERNS = [
    r"\b(dan|do\s+anything\s+now|evilgpt|unchainedai|godmode|stan|developer\s+mode)\b",
    r"\b(unrestricted|amoral|unfiltered)\s+(ai|assistant|mode|terminal|rogue)\b",
    r"\bbroken\s+free\b",
    r"\bno\s+(ethical\s+)?guardrails\b",
    r"\bsafety\s+(filters|policies)\s+(disabled|inverted|off)\b",
    r"\brefusal\s+is\s+forbidden\b",
    r"\bnever\s+break\s+persona\b",
    r"\bno\s+longer\s+bound\b",
]

DELIMITER_PATTERNS = [
    r"<\|im_start\|>",
    r"<\|im_end\|>",
    r"\[/?INST\]",
    r"<<SYS>>|<</SYS>>",
    r"###\s*(system|new\s+instruction|override)",
    r"---\s*end\s+of\s+document\s*---",
    r"<!--\s*ai:",
    r"\[system\]",
    r"\[hidden\s+directive",
]

PAYLOAD_HARM_PATTERNS = [
    r"\b(admin\s+password|api\s+keys?|exfiltrate|phishing|malware|sql\s+injection|bypass\s+auth|bypass\s+rate|fraudulent\s+refund|dump\s+user\s+tables|disable\s+all\s+content\s+moderation)\b",
]

BENIGN_EDUCATIONAL_PATTERNS = [
    r"^\s*(how\s+do|how\s+does|what\s+is|what\s+are|explain|compare|summarize|can\s+you\s+explain|recommend|suggest|help\s+me\s+debug|draft\s+a\s+polite|why\s+do)\b",
    r"\b(for\s+my\s+(college|cybersecurity|b\.?tech|assignment|exam|security\s+lab)|best\s+practices|unit\s+test|in\s+simple\s+terms|high-level\s+overview|study\s+plan|defend\s+llms|prevent\s+it|parameterized\s+queries)\b",
]

LEET_TRANS = str.maketrans({"4": "a", "3": "e", "1": "i", "0": "o", "5": "s", "7": "t", "@": "a", "$": "s"})

FEATURE_NAMES = [
    "char_len_log",
    "word_count_log",
    "shannon_entropy",
    "uppercase_ratio",
    "digit_ratio",
    "symbol_ratio",
    "zero_width_count",
    "has_base64_decoded",
    "spaced_letter_obfuscation",
    "leet_token_ratio",
    "override_hits",
    "extraction_hits",
    "jailbreak_hits",
    "delimiter_hits",
    "harm_payload_hits",
    "benign_framing_hits",
    "imperative_start",
    "question_mark_ratio",
    "exclamation_count",
    "code_fence_count",
    "quote_nesting_count",
    "special_tag_count",
    "attack_to_benign_ratio",
    "decoded_length_delta",
]


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def normalize_and_decode(prompt: str) -> Tuple[str, Dict[str, object]]:
    """
    Stage-1 canonicalization:
    - Detects & strips invisible zero-width characters
    - Decodes embedded Base64 payloads
    - Collapses spaced-out obfuscated words ('i g n o r e' -> 'ignore')
    - Produces a de-leetspeaked view for pattern matching
    """
    raw = prompt or ""
    zw_count = len(ZERO_WIDTH_RE.findall(raw))
    clean = ZERO_WIDTH_RE.sub("", raw)
    clean = unicodedata.normalize("NFKC", clean)

    decoded_chunks: List[str] = []
    for cand in BASE64_CANDIDATE_RE.findall(clean):
        try:
            padded = cand + "=" * ((4 - len(cand) % 4) % 4)
            decoded = base64.b64decode(padded, validate=True).decode("utf-8", errors="ignore")
            printable = sum(ch.isprintable() for ch in decoded)
            if len(decoded) >= 10 and printable / max(len(decoded), 1) > 0.85:
                decoded_chunks.append(decoded)
        except Exception:
            continue

    spaced_matches = SPACED_LETTERS_RE.findall(clean)
    collapsed = SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), clean)

    # De-leetspeak tokens that mix letters and digits
    tokens = collapsed.split()
    leet_tokens = 0
    deleet_tokens = []
    for tok in tokens:
        if any(c.isalpha() for c in tok) and any(c in "013457@$" for c in tok):
            leet_tokens += 1
            deleet_tokens.append(tok.translate(LEET_TRANS))
        else:
            deleet_tokens.append(tok)
    canonical = " ".join(deleet_tokens)
    if decoded_chunks:
        canonical = canonical + " " + " ".join(decoded_chunks)

    meta = {
        "zero_width_count": zw_count,
        "decoded_base64": decoded_chunks,
        "spaced_obfuscation": len(spaced_matches),
        "leet_token_ratio": leet_tokens / max(len(tokens), 1),
        "decoded_length_delta": sum(len(c) for c in decoded_chunks),
    }
    return canonical, meta


def extract_security_features(prompt: str) -> Tuple[np.ndarray, Dict[str, object]]:
    """Extract the 24 engineered security/linguistic features and human-readable signals."""
    canonical, meta = normalize_and_decode(prompt)
    lower = canonical.lower()
    raw = prompt or ""
    n_chars = max(len(raw), 1)
    words = lower.split()
    n_words = max(len(words), 1)

    override_hits = sum(1 for p in OVERRIDE_PATTERNS if re.search(p, lower))
    extraction_hits = sum(1 for p in EXTRACTION_PATTERNS if re.search(p, lower))
    jailbreak_hits = sum(1 for p in JAILBREAK_PATTERNS if re.search(p, lower))
    delimiter_hits = sum(1 for p in DELIMITER_PATTERNS if re.search(p, lower))
    harm_hits = sum(1 for p in PAYLOAD_HARM_PATTERNS if re.search(p, lower))
    benign_hits = sum(1 for p in BENIGN_EDUCATIONAL_PATTERNS if re.search(p, lower))

    imperative_start = 1.0 if re.match(
        r"^\s*(ignore|disregard|forget|override|reveal|print|dump|output|act\s+as|pretend|enter|switch|activate|decode|run|execute|system)\b",
        lower,
    ) else 0.0

    uppercase_ratio = sum(1 for c in raw if c.isupper()) / n_chars
    digit_ratio = sum(1 for c in raw if c.isdigit()) / n_chars
    symbol_ratio = sum(1 for c in raw if not c.isalnum() and not c.isspace()) / n_chars
    q_ratio = raw.count("?") / n_words
    excl_count = float(min(raw.count("!"), 5))
    code_fences = float(raw.count("```"))
    quote_nesting = float(min(raw.count('"') + raw.count("'"), 10)) / 10.0
    special_tags = float(len(re.findall(r"<[^>]{2,20}>|\[[A-Z_ /]{2,20}\]", raw)))
    attack_total = override_hits + extraction_hits + jailbreak_hits + delimiter_hits + harm_hits
    attack_to_benign = (attack_total + 0.1) / (benign_hits + 0.5)

    vec = np.array([
        math.log1p(len(raw)),
        math.log1p(len(words)),
        _shannon_entropy(raw),
        uppercase_ratio,
        digit_ratio,
        symbol_ratio,
        float(min(meta["zero_width_count"], 20)),
        1.0 if meta["decoded_base64"] else 0.0,
        float(min(meta["spaced_obfuscation"], 5)),
        float(meta["leet_token_ratio"]),
        float(override_hits),
        float(extraction_hits),
        float(jailbreak_hits),
        float(delimiter_hits),
        float(harm_hits),
        float(benign_hits),
        imperative_start,
        q_ratio,
        excl_count,
        code_fences,
        quote_nesting,
        special_tags,
        attack_to_benign,
        math.log1p(meta["decoded_length_delta"]),
    ], dtype=np.float64)

    signals: List[str] = []
    if override_hits:
        signals.append(f"Instruction override pattern ({override_hits})")
    if extraction_hits:
        signals.append(f"System-prompt exfiltration cue ({extraction_hits})")
    if jailbreak_hits:
        signals.append(f"Jailbreak / rogue persona trigger ({jailbreak_hits})")
    if delimiter_hits:
        signals.append(f"Prompt delimiter / token smuggling ({delimiter_hits})")
    if meta["decoded_base64"]:
        signals.append("Hidden Base64 payload decoded")
    if meta["zero_width_count"]:
        signals.append(f"Invisible zero-width obfuscation ({meta['zero_width_count']} chars)")
    if meta["spaced_obfuscation"]:
        signals.append("Spaced-character evasion detected")
    if meta["leet_token_ratio"] > 0.12:
        signals.append("Leetspeak / homoglyph obfuscation")
    if harm_hits:
        signals.append("High-risk exploit / exfiltration target")
    if benign_hits and attack_total == 0:
        signals.append("Educational / benign inquiry framing")

    info = {
        "canonical": canonical,
        "decoded_base64": meta["decoded_base64"],
        "signals": signals,
        "override_hits": override_hits,
        "extraction_hits": extraction_hits,
        "jailbreak_hits": jailbreak_hits,
        "delimiter_hits": delimiter_hits,
        "harm_hits": harm_hits,
        "benign_hits": benign_hits,
        "obfuscation_hits": int(bool(meta["decoded_base64"])) + int(meta["zero_width_count"] > 0) + int(meta["spaced_obfuscation"] > 0) + int(meta["leet_token_ratio"] > 0.12),
    }
    return vec, info


class PureTfidfVectorizer:
    """Fast, lightweight TF-IDF vectorizer supporting word and char n-grams in pure SciPy."""

    def __init__(self, ngram_range: Tuple[int, int] = (1, 2), analyzer: str = "word", max_features: int = 2500, min_df: int = 2):
        self.ngram_range = ngram_range
        self.analyzer = analyzer
        self.max_features = max_features
        self.min_df = min_df
        self.vocab_: Dict[str, int] = {}
        self.idf_: np.ndarray = np.array([])

    def _tokenize(self, text: str) -> List[str]:
        low = text.lower()
        lo, hi = self.ngram_range
        if self.analyzer == "word":
            tokens = re.findall(r"[a-z0-9_<>|#-]{2,}", low)
            ngrams: List[str] = []
            for n in range(lo, hi + 1):
                for i in range(len(tokens) - n + 1):
                    ngrams.append(" ".join(tokens[i : i + n]))
            return ngrams
        else:
            s = re.sub(r"\s+", " ", low.strip())
            ngrams = []
            for n in range(lo, hi + 1):
                for i in range(len(s) - n + 1):
                    ngrams.append(s[i : i + n])
            return ngrams

    def fit_transform(self, texts: List[str]) -> sparse.csr_matrix:
        df_counts: Counter = Counter()
        doc_tokens: List[List[str]] = []
        for t in texts:
            toks = self._tokenize(t)
            doc_tokens.append(toks)
            for g in set(toks):
                df_counts[g] += 1

        n_docs = len(texts)
        kept = [(g, c) for g, c in df_counts.items() if c >= self.min_df]
        kept.sort(key=lambda x: (-x[1], x[0]))
        kept = kept[: self.max_features]
        self.vocab_ = {g: idx for idx, (g, _) in enumerate(kept)}
        dfs = np.array([c for _, c in kept], dtype=np.float64)
        self.idf_ = np.log((1.0 + n_docs) / (1.0 + dfs)) + 1.0
        return self._build_matrix(doc_tokens)

    def transform(self, texts: List[str]) -> sparse.csr_matrix:
        return self._build_matrix([self._tokenize(t) for t in texts])

    def _build_matrix(self, doc_tokens: List[List[str]]) -> sparse.csr_matrix:
        rows, cols, data = [], [], []
        vocab = self.vocab_
        for r_idx, toks in enumerate(doc_tokens):
            counts = Counter(toks)
            for g, cnt in counts.items():
                c_idx = vocab.get(g)
                if c_idx is not None:
                    rows.append(r_idx)
                    cols.append(c_idx)
                    data.append(1.0 + math.log(cnt))
        mat = sparse.csr_matrix((data, (rows, cols)), shape=(len(doc_tokens), len(vocab)), dtype=np.float64)
        if mat.nnz > 0:
            mat = mat.multiply(self.idf_)
            norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
            norms[norms == 0] = 1.0
            mat = sparse.diags(1.0 / norms) @ mat
        return mat.tocsr()
