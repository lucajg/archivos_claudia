"""Spanish genealogical, phonetic, and cursive-paleographic couple matcher."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Sequence

from rapidfuzz.distance import Indel, Levenshtein

# Common Spanish first names, surnames, and archival glue words (lower prior IDF)
COMMON_SPANISH_TOKENS = frozenset(
    {
        "maria",
        "jose",
        "juan",
        "pedro",
        "luis",
        "carlos",
        "manuel",
        "francisco",
        "antonio",
        "ramon",
        "miguel",
        "rafael",
        "angel",
        "julio",
        "victor",
        "jorge",
        "enrique",
        "rosa",
        "ana",
        "carmen",
        "luisa",
        "elena",
        "teresa",
        "isabel",
        "juana",
        "altagracia",
        "mercedes",
        "dolores",
        "concepcion",
        "perez",
        "garcia",
        "rodriguez",
        "martinez",
        "lopez",
        "gonzalez",
        "hernandez",
        "sanchez",
        "ramirez",
        "cruz",
        "gomez",
        "diaz",
        "dias",
        "delgado",
        "castro",
        "valdez",
        "valdes",
        "guerrero",
        "reyes",
        "morales",
        "jimenez",
        "torres",
        "flores",
        "rivera",
        "vargas",
        "mendez",
        "castillo",
        "ortiz",
        "romero",
        "santos",
        "santo",
        "domingo",
        "santana",
        "medina",
        "rosario",
        "nunez",
        "pena",
        "batista",
        "cabrera",
        "de",
        "del",
        "la",
        "las",
        "los",
        "el",
        "y",
        "e",
        "o",
        "u",
        "en",
        "por",
        "con",
        "sin",
        "su",
        "sus",
    }
)

MODERATE_SPANISH_TOKENS = frozenset(
    {
        "alba",
        "alva",
        "mario",
        "plaza",
        "ponte",
        "emilio",
        "alberto",
        "fernando",
        "andres",
        "eduardo",
        "ernesto",
        "felipe",
        "arturo",
        "pablo",
        "diego",
        "clara",
        "julia",
        "laura",
        "marta",
        "sofia",
        "beatriz",
        "silvia",
        "susana",
    }
)

GLUE_WORDS = frozenset({"de", "del", "la", "las", "los", "el", "y", "e"})

# Common Spanish archival boilerplate / prepositions that are never personal names
NON_NAME_STOPWORDS = frozenset(
    {
        "para",
        "pero",
        "como",
        "esta",
        "este",
        "estos",
        "estas",
        "ese",
        "esa",
        "eso",
        "ciudad",
        "comun",
        "estado",
        "civil",
        "acta",
        "folio",
        "libro",
        "numero",
        "ano",
        "anos",
        "mes",
        "meses",
        "dia",
        "edad",
        "ante",
        "bajo",
        "entre",
        "hacia",
        "hasta",
        "sobre",
        "desde",
        "donde",
        "cuando",
        "quien",
        "cual",
        "ambos",
        "mismo",
        "misma",
        "dicho",
        "dicha",
        "presente",
        "presentes",
        "contraer",
        "celebrar",
        "firmar",
        "firman",
        "firma",
        "oficial",
        "oficialia",
        "republica",
        "dominicana",
        "legitimo",
        "legitima",
        "legitimos",
        "naturales",
        "residente",
        "residentes",
        "profesion",
        "oficio",
        "que",
        "por",
        "sin",
        "sus",
        "son",
        "fue",
        "ser",
        "han",
        "hay",
        "una",
        "uno",
        "unos",
        "unas",
    }
)

# Words that separate distinct people in Spanish civil-registry acts (never bridge one person across these)
PERSON_BOUNDARY_WORDS = frozenset(
    {
        "y",
        "con",
        "casado",
        "casada",
        "casados",
        "casadas",
        "esposo",
        "esposa",
        "esposos",
        "esposas",
        "matrimonio",
        "contrayente",
        "contrayentes",
        "hijo",
        "hija",
        "hijos",
        "hijas",
        "padres",
        "testigo",
        "testigos",
        "vecino",
        "vecina",
        "vecinos",
        "natural",
        "domiciliado",
        "domiciliada",
        "soltero",
        "soltera",
        "viudo",
        "viuda",
        "comparecio",
        "comparecieron",
    }
)

# Common Spanish opposite-gender given-name pairs that look close in edit distance but are distinct people
OPPOSITE_GENDER_PAIRS = frozenset(
    {
        ("maria", "mario"),
        ("mario", "maria"),
        ("juana", "juan"),
        ("juan", "juana"),
        ("luisa", "luis"),
        ("luis", "luisa"),
        ("antonia", "antonio"),
        ("antonio", "antonia"),
        ("francisca", "francisco"),
        ("francisco", "francisca"),
        ("emilia", "emilio"),
        ("emilio", "emilia"),
        ("julio", "julia"),
        ("julia", "julio"),
        ("ramona", "ramon"),
        ("ramon", "ramona"),
    }
)

HONORIFICS_RE = re.compile(
    r"\b(?:don|dona|sr|sra|srs|sres|senor|senora|senores|senorita|ciudadano|ciudadana|dr|dra|lic|licdo|licda|da)\b\.?",
    re.IGNORECASE,
)

MARITAL_CONTEXT_RE = re.compile(
    r"\b(?:casad[oa]s?|espos[oa]s?|contrayentes?|matrimoni[oa]s?|nupcias|conyuges?|viud[oa]\s+de|padres\s+de|hijos?\s+legitim[oa]s?)\b|(?:—|\s-\s|\s+y\s+)",
    re.IGNORECASE,
)

TOKEN_RE = re.compile(r"[a-z]+")

# Cursive-confusable character groups (half substitution penalty = 0.5)
_CURSIVE_CONFUSABLE_GROUPS = (
    frozenset("oae"),
    frozenset("rsnl"),
    frozenset("pfmb"),
    frozenset("tl"),
    frozenset("iej"),
    frozenset("unvm"),
    frozenset("cer"),
    frozenset("cie"),
    frozenset("szc"),
    frozenset("bv"),
)

_CONFUSABLE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    (a, b)
    for grp in _CURSIVE_CONFUSABLE_GROUPS
    for a in grp
    for b in grp
    if a != b
)


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def dehyphenate_and_normalize(text: str) -> str:
    """De-hyphenate line wraps, strip accents, lowercase, expand Spanish abbreviations, and remove honorifics."""
    if not text:
        return ""
    cleaned = re.sub(r"-\s*\n\s*", "", text)
    cleaned = re.sub(r"\bm[ªa]\.", " maria ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bmª\b", " maria ", cleaned, flags=re.IGNORECASE)
    cleaned = strip_accents(cleaned).lower()
    cleaned = re.sub(r"\bma\.\s*", "maria ", cleaned)
    cleaned = re.sub(r"\bfco\.?\b", "francisco", cleaned)
    cleaned = HONORIFICS_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", cleaned)
    return cleaned.strip()


def tokenize_normalized(text: str) -> list[str]:
    norm = dehyphenate_and_normalize(text)
    return TOKEN_RE.findall(norm)


def tokenize_query(name: str) -> list[str]:
    return [t for t in tokenize_normalized(name) if t not in GLUE_WORDS and len(t) >= 2]


@lru_cache(maxsize=32768)
def spanish_paleo_key(token: str) -> str:
    """Spanish archival phonetic key (seseo, betacismo, yeismo, silent h, c/qu->k, g(e,i)->j)."""
    t = strip_accents(token).lower()
    t = re.sub(r"[^a-z]", "", t)
    if not t:
        return ""
    t = t.replace("ch", "\x01")
    t = t.replace("qu", "k")
    t = re.sub(r"c([ei])", r"s\1", t)
    t = t.replace("c", "k")
    t = re.sub(r"g([ei])", r"j\1", t)
    t = t.replace("z", "s")
    t = t.replace("v", "b")
    t = t.replace("ll", "y")
    t = t.replace("h", "")
    t = t.replace("\x01", "ch")
    t = re.sub(r"(.)\1+", r"\1", t)
    return t


@lru_cache(maxsize=65536)
def cursive_confusable_similarity(a: str, b: str) -> float:
    """Weighted edit similarity giving half substitution cost (0.5) to cursive-confusable strokes and ri/ni/n."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    def _weighted_dist(s1: str, s2: str) -> float:
        m, n = len(s1), len(s2)
        prev = [float(j) for j in range(n + 1)]
        curr = [0.0] * (n + 1)
        for i in range(1, m + 1):
            curr[0] = float(i)
            c1 = s1[i - 1]
            for j in range(1, n + 1):
                c2 = s2[j - 1]
                if c1 == c2:
                    sub_cost = 0.0
                elif (c1, c2) in _CONFUSABLE_PAIRS:
                    sub_cost = 0.5
                else:
                    sub_cost = 1.0
                curr[j] = min(prev[j] + 1.0, curr[j - 1] + 1.0, prev[j - 1] + sub_cost)
            prev, curr = curr, prev
        return prev[n]

    max_len = max(len(a), len(b))
    sim_raw = max(0.0, 1.0 - _weighted_dist(a, b) / max_len)

    # Also evaluate with cursive ri/ni <-> n digraph collapse
    a_c = re.sub(r"(?:ri|ni)", "n", a)
    b_c = re.sub(r"(?:ri|ni)", "n", b)
    if a_c != a or b_c != b:
        sim_c = max(0.0, 1.0 - (_weighted_dist(a_c, b_c) + 0.35) / max_len)
        return max(sim_raw, sim_c)
    return sim_raw


@lru_cache(maxsize=65536)
def token_similarity(cand: str, query: str) -> float:
    """Blended Spanish + cursive paleographic similarity in [0, 1]."""
    c = strip_accents(cand).lower().strip()
    q = strip_accents(query).lower().strip()
    if not c or not q:
        return 0.0
    if c == q:
        return 1.0
    if (c, q) in OPPOSITE_GENDER_PAIRS:
        return 0.35

    len_c, len_q = len(c), len(q)
    if min(len_c, len_q) / max(len_c, len_q) < 0.42:
        return 0.0

    # Signal 1 (0.50): RapidFuzz normalized Levenshtein/Indel similarity
    s_lev = Levenshtein.normalized_similarity(c, q)
    # Fast early exit if raw edit distance is too far even for phonetic/cursive rescue
    if s_lev < 0.35 and abs(len_c - len_q) > 2:
        return 0.0
    s_raw = max(s_lev, Indel.normalized_similarity(c, q))

    # Signal 2 (0.30): Spanish paleographic phonetic key similarity
    pk_c = spanish_paleo_key(c)
    pk_q = spanish_paleo_key(q)
    s_phon = Levenshtein.normalized_similarity(pk_c, pk_q) if (pk_c and pk_q) else 0.0

    # Signal 3 (0.20): Cursive-confusable skeleton similarity
    s_curs = cursive_confusable_similarity(c, q)

    score = 0.50 * s_raw + 0.30 * s_phon + 0.20 * s_curs

    # When every letter difference is a classic cursive stroke confusion (e.g. astori <-> ortori),
    # allow the cursive skeleton signal to lift the blended score slightly.
    if s_curs >= 0.82 and (s_curs - s_raw) >= 0.14:
        score = max(score, 0.88 * s_curs)

    # Spanish diminutive / stem prefix match (e.g. "rosa" <-> "rosina"/"rosalina", "mario" <-> "mariano")
    short, long_ = (c, q) if len_c <= len_q else (q, c)
    if len(short) >= 4 and long_.startswith(short[:4]) and len(short) / len(long_) >= 0.5:
        prefix_sim = 0.55 + 0.30 * (len(short) / len(long_))
        score = max(score, min(0.84, prefix_sim))

    return min(1.0, max(0.0, score))


def prior_token_weight(token: str) -> float:
    t = strip_accents(token).lower()
    if t in COMMON_SPANISH_TOKENS:
        return 0.90
    if t in MODERATE_SPANISH_TOKENS:
        return 1.45
    return 2.60


def is_common_token(token: str, corpus_df: dict[str, int] | None = None, corpus_size: int = 0) -> bool:
    t = strip_accents(token).lower()
    if t in COMMON_SPANISH_TOKENS:
        return True
    if corpus_df and corpus_size >= 25:
        if corpus_df.get(t, 0) / float(corpus_size) >= 0.12:
            return True
    return False


def compute_query_weights(
    query_tokens: Sequence[str],
    corpus_df: dict[str, int] | None = None,
    corpus_size: int = 0,
) -> list[float]:
    weights: list[float] = []
    for qt in query_tokens:
        prior = prior_token_weight(qt)
        if corpus_df and corpus_size >= 15:
            df = corpus_df.get(qt, 0)
            emp_idf = math.log((corpus_size + 1.0) / (df + 1.0)) + 0.75
            w = 0.55 * prior + 0.45 * min(3.2, emp_idf)
        else:
            w = prior
        weights.append(w)
    return weights


@dataclass
class SpanMatch:
    score: float
    start_idx: int
    end_idx: int  # exclusive
    matched_text: str
    token_scores: dict[str, tuple[str, float]] = field(default_factory=dict)


@dataclass
class SearchHit:
    tier: int  # 1 = Probable Couple, 2 = Remotely Similar, 3 = Rare Single-Anchor
    tier_label: str
    joint_score: float
    score_a: float
    score_b: float
    page_id: int
    book_id: str
    seq_index: int
    page_num: int | None
    rel_path: str
    folio_str: str
    page_type: str
    is_cross_page: bool = False
    second_page_id: int | None = None
    second_rel_path: str | None = None
    second_folio_str: str | None = None
    has_marital_context: bool = False
    is_married_surname_bridge: bool = False
    matched_span_a: str = ""
    matched_span_b: str = ""
    snippet: str = ""
    window_source: str = ""
    review_verdict: str | None = None
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "tier_label": self.tier_label,
            "joint_score": round(self.joint_score, 4),
            "score_a": round(self.score_a, 4),
            "score_b": round(self.score_b, 4),
            "page_id": self.page_id,
            "book_id": self.book_id,
            "seq_index": self.seq_index,
            "page_num": self.page_num,
            "rel_path": self.rel_path,
            "folio_str": self.folio_str,
            "page_type": self.page_type,
            "is_cross_page": self.is_cross_page,
            "second_page_id": self.second_page_id,
            "second_rel_path": self.second_rel_path,
            "second_folio_str": self.second_folio_str,
            "has_marital_context": self.has_marital_context,
            "is_married_surname_bridge": self.is_married_surname_bridge,
            "matched_span_a": self.matched_span_a,
            "matched_span_b": self.matched_span_b,
            "snippet": self.snippet,
            "window_source": self.window_source,
            "review_verdict": self.review_verdict,
            "verified": self.verified,
        }


def _optimal_bipartite_assign(sim_matrix: list[list[float]], weights: Sequence[float]) -> list[tuple[int, int, float]]:
    """Optimal one-to-one assignment of query tokens (rows) to span words (cols)."""
    n_q = len(sim_matrix)
    n_c = len(sim_matrix[0]) if n_q else 0
    if n_q == 0 or n_c == 0:
        return []

    if n_c <= 10:
        memo: dict[tuple[int, int], tuple[float, list[tuple[int, int, float]]]] = {}

        def dp(qi: int, mask: int) -> tuple[float, list[tuple[int, int, float]]]:
            if qi == n_q:
                return 0.0, []
            key = (qi, mask)
            if key in memo:
                return memo[key]
            best_val, best_pairs = dp(qi + 1, mask)
            row = sim_matrix[qi]
            w = weights[qi]
            for ci in range(n_c):
                if mask & (1 << ci):
                    continue
                s = row[ci]
                if s < 0.55:
                    continue
                val, pairs = dp(qi + 1, mask | (1 << ci))
                cand_val = val + s * w
                if cand_val > best_val:
                    best_val = cand_val
                    best_pairs = [(qi, ci, s)] + pairs
            memo[key] = (best_val, best_pairs)
            return best_val, best_pairs

        return dp(0, 0)[1]

    used_q: set[int] = set()
    used_c: set[int] = set()
    triples = [
        (sim_matrix[qi][ci] * weights[qi], qi, ci, sim_matrix[qi][ci])
        for qi in range(n_q)
        for ci in range(n_c)
        if sim_matrix[qi][ci] >= 0.55
    ]
    triples.sort(reverse=True)
    out: list[tuple[int, int, float]] = []
    for _, qi, ci, s in triples:
        if qi not in used_q and ci not in used_c:
            used_q.add(qi)
            used_c.add(ci)
            out.append((qi, ci, s))
    return out


def _build_token_sims(
    tokens: Sequence[str],
    query_tokens: Sequence[str],
    forbidden: set[int],
) -> tuple[list[list[float]], list[int]]:
    n_q = len(query_tokens)
    token_sims: list[list[float]] = []
    candidate_positions: list[int] = []
    for idx, tok in enumerate(tokens):
        if idx in forbidden or tok in GLUE_WORDS or tok in PERSON_BOUNDARY_WORDS or len(tok) < 2:
            token_sims.append([0.0] * n_q)
            continue
        row = [token_similarity(tok, qt) for qt in query_tokens]
        best_sim = max(row) if row else 0.0
        # Safeguard: never zero out a NON_NAME_STOPWORDS token if it closely matches a query token (>= 0.78)
        if tok in NON_NAME_STOPWORDS and best_sim < 0.78:
            token_sims.append([0.0] * n_q)
            continue
        token_sims.append(row)
        if best_sim >= 0.62:
            candidate_positions.append(idx)
    return token_sims, candidate_positions


def score_person_in_tokens(
    tokens: Sequence[str],
    query_tokens: Sequence[str],
    query_weights: Sequence[float],
    *,
    forbidden_indices: set[int] | None = None,
    corpus_df: dict[str, int] | None = None,
    corpus_size: int = 0,
    precomputed: tuple[list[list[float]], list[int]] | None = None,
) -> SpanMatch | None:
    """Find the best 1..7 word non-boundary-crossing span in `tokens` matching `query_tokens`."""
    n = len(tokens)
    n_q = len(query_tokens)
    if n == 0 or n_q == 0:
        return None
    forbidden = forbidden_indices or set()

    if precomputed is not None and not forbidden:
        token_sims, candidate_positions = precomputed
    else:
        token_sims, candidate_positions = _build_token_sims(tokens, query_tokens, forbidden)

    if not candidate_positions:
        return None

    total_all_weight = sum(query_weights)
    sorted_q_weights = sorted(query_weights, reverse=True)
    top2_ref_weights = sorted_q_weights[: min(2, n_q)]
    query_has_distinctive = any(not is_common_token(qt, corpus_df, corpus_size) for qt in query_tokens)

    # Group candidate_positions into contiguous segments that do not cross PERSON_BOUNDARY_WORDS or forbidden
    clusters: list[tuple[int, int]] = []
    max_span_len = min(7, max(4, n_q + 3))
    i = 0
    while i < len(candidate_positions):
        seg_start = candidate_positions[i]
        seg_end = seg_start + 1
        j = i + 1
        while j < len(candidate_positions):
            nxt = candidate_positions[j]
            if nxt - seg_start >= max_span_len:
                break
            # Check for boundary/forbidden token between seg_end and nxt
            if any((tokens[k] in PERSON_BOUNDARY_WORDS or k in forbidden) for k in range(seg_end, nxt)):
                break
            seg_end = nxt + 1
            j += 1
        clusters.append((seg_start, seg_end))
        i = j

    # Also allow single-anchor subwindows if a cluster had > 1 candidate and we want exact optimal sub-span
    candidate_windows: list[tuple[int, int]] = list(clusters)
    for pos in candidate_positions:
        candidate_windows.append((pos, pos + 1))

    best_match: SpanMatch | None = None
    seen_spans: set[tuple[int, int]] = set()

    for start, end in candidate_windows:
        if (start, end) in seen_spans:
            continue
        seen_spans.add((start, end))

        span_indices = [
            k
            for k in range(start, end)
            if k not in forbidden
            and tokens[k] not in GLUE_WORDS
            and tokens[k] not in PERSON_BOUNDARY_WORDS
            and len(tokens[k]) >= 2
        ]
        if not span_indices:
            continue

        sim_matrix = [[token_sims[ci][qi] for ci in span_indices] for qi in range(n_q)]
        assignments = _optimal_bipartite_assign(sim_matrix, query_weights)
        if not assignments:
            continue

        q_matched_score = [0.0] * n_q
        matched_details: dict[str, tuple[str, float]] = {}
        used_tok_positions: list[int] = []
        for qi, local_ci, s in assignments:
            q_matched_score[qi] = s
            abs_ci = span_indices[local_ci]
            used_tok_positions.append(abs_ci)
            matched_details[query_tokens[qi]] = (tokens[abs_ci], s)

        all_mean = sum(q_matched_score[idx] * query_weights[idx] for idx in range(n_q)) / total_all_weight

        paired = sorted(
            [(q_matched_score[idx], query_weights[idx]) for idx in range(n_q)],
            key=lambda x: x[0] * x[1],
            reverse=True,
        )
        k_top = min(2, n_q)
        strong_matches = [idx for idx in range(n_q) if q_matched_score[idx] >= 0.45]
        top_num = sum(s * w for s, w in paired[:k_top])
        top_den = sum(w for _, w in paired[:k_top])
        if len(strong_matches) < k_top:
            top_den = max(top_den, sum(top2_ref_weights))
        top2_mean = top_num / top_den if top_den > 0 else 0.0

        score = 0.65 * top2_mean + 0.35 * all_mean

        tight_start = min(used_tok_positions)
        tight_end = max(used_tok_positions) + 1
        if len(strong_matches) >= 2 and (tight_end - tight_start) <= len(strong_matches) + 2:
            score = min(1.0, score + 0.03)

        # PRECISION GUARD:
        # 1. Single-token-only matches on multi-token person queries
        if n_q >= 2 and len(strong_matches) == 1:
            only_qi = strong_matches[0]
            only_qtok = query_tokens[only_qi]
            if is_common_token(only_qtok, corpus_df, corpus_size) or (
                matched_details[only_qtok][0] in COMMON_SPANISH_TOKENS
            ):
                score = min(score, 0.35)
            elif query_weights[only_qi] < 2.0:
                score = min(score, 0.35)
            else:
                score = min(score, 0.54)
        # 2. If query has distinctive tokens, cap spans where EVERY matched candidate token is common
        elif n_q >= 2 and query_has_distinctive and strong_matches:
            if all(
                is_common_token(matched_details[query_tokens[qi]][0], corpus_df, corpus_size)
                for qi in strong_matches
            ):
                score = min(score, 0.35)

        if best_match is None or score > best_match.score:
            best_match = SpanMatch(
                score=score,
                start_idx=tight_start,
                end_idx=tight_end,
                matched_text=" ".join(tokens[tight_start:tight_end]),
                token_scores=matched_details,
            )
    return best_match


def _check_married_surname_bridge(
    tokens: Sequence[str],
    span_a: SpanMatch | None,
    query_b_tokens: Sequence[str],
) -> tuple[float, str]:
    """Detect Spanish married-surname constructions like 'Rosina Ortori de Plaza' or 'Ortori de Ponte'."""
    if span_a is None or span_a.score < 0.50 or not query_b_tokens:
        return 0.0, ""

    surname_indices = list(range(1, len(query_b_tokens))) if len(query_b_tokens) >= 2 else [0]
    best_bridge_score = 0.0
    best_bridge_text = ""

    look_start = span_a.start_idx
    look_end = min(len(tokens), span_a.end_idx + 5)
    for idx in range(look_start, look_end):
        if tokens[idx] in ("de", "del", "vda", "viuda") and idx + 1 < len(tokens):
            for offset in (1, 2):
                if idx + offset >= len(tokens):
                    break
                cand = tokens[idx + offset]
                if cand in GLUE_WORDS:
                    continue
                for qi in surname_indices:
                    qtok = query_b_tokens[qi]
                    if is_common_token(qtok):
                        continue
                    sim = token_similarity(cand, qtok)
                    if sim >= 0.78 and sim > best_bridge_score:
                        best_bridge_score = sim
                        best_bridge_text = " ".join(tokens[idx : idx + offset + 1])
    return best_bridge_score, best_bridge_text


def _check_rare_single_anchor(
    tokens: Sequence[str],
    query_a_tokens: Sequence[str],
    query_a_weights: Sequence[float],
    query_b_tokens: Sequence[str],
    query_b_weights: Sequence[float],
) -> tuple[float, str, str]:
    """Tier 3 safety net: rare single anchor (e.g. 'ortori' >= 0.76) OR compound surnames ('plaza'+'ponte' >= 0.74)."""
    best_score = 0.0
    best_span_a = ""
    best_span_b = ""

    rare_a = [qt for qt, w in zip(query_a_tokens, query_a_weights) if w >= 2.2]
    rare_b = [qt for qt, w in zip(query_b_tokens, query_b_weights) if w >= 2.2]

    for tok in tokens:
        if tok in GLUE_WORDS or tok in PERSON_BOUNDARY_WORDS or len(tok) < 4:
            continue
        for rq in rare_a:
            sim = token_similarity(tok, rq)
            if sim >= 0.76 and sim > best_score:
                best_score = sim
                best_span_a = tok
        for rq in rare_b:
            sim = token_similarity(tok, rq)
            if sim >= 0.76 and sim > best_score:
                best_score = sim
                best_span_b = tok

    # Compound distinctive surnames co-occurring within 6 tokens (e.g. 'plaza' + 'ponte' >= 0.74)
    for label, q_tokens, q_weights in (("a", query_a_tokens, query_a_weights), ("b", query_b_tokens, query_b_weights)):
        distinctive = [qt for qt, w in zip(q_tokens, q_weights) if w >= 1.30]
        if len(distinctive) < 2:
            continue
        for i in range(len(distinctive)):
            for j in range(i + 1, len(distinctive)):
                t1, t2 = distinctive[i], distinctive[j]
                pos1 = [
                    (idx, token_similarity(tok, t1))
                    for idx, tok in enumerate(tokens)
                    if len(tok) >= 4 and token_similarity(tok, t1) >= 0.74
                ]
                if not pos1:
                    continue
                pos2 = [
                    (idx, token_similarity(tok, t2))
                    for idx, tok in enumerate(tokens)
                    if len(tok) >= 4 and token_similarity(tok, t2) >= 0.74
                ]
                for p1, s1 in pos1:
                    for p2, s2 in pos2:
                        if p1 != p2 and abs(p1 - p2) <= 6:
                            pair_score = 0.5 * (s1 + s2)
                            if pair_score > best_score:
                                best_score = pair_score
                                lo, hi = min(p1, p2), max(p1, p2) + 1
                                span_txt = " ".join(tokens[lo:hi])
                                if label == "a":
                                    best_span_a = span_txt
                                else:
                                    best_span_b = span_txt

    return best_score, best_span_a, best_span_b


def evaluate_couple_window(
    window_text: str,
    query_a_tokens: Sequence[str],
    query_a_weights: Sequence[float],
    query_b_tokens: Sequence[str],
    query_b_weights: Sequence[float],
    *,
    corpus_df: dict[str, int] | None = None,
    corpus_size: int = 0,
    tokens: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """Evaluate a single text window for a couple match (Tier 1/2/3)."""
    if tokens is None:
        if not window_text or not window_text.strip():
            return None
        tokens = tokenize_normalized(window_text)
    if not tokens:
        return None

    # Fast pre-scan: compute candidate positions for A and B once
    pre_a = _build_token_sims(tokens, query_a_tokens, set())
    pre_b = _build_token_sims(tokens, query_b_tokens, set())
    has_a = bool(pre_a[1])
    has_b = bool(pre_b[1])
    if not has_a and not has_b:
        return None

    has_marital = bool(MARITAL_CONTEXT_RE.search(window_text))
    marital_boost = 0.08 if has_marital else 0.0

    def _eval_order(first_is_a: bool) -> tuple[float, SpanMatch | None, SpanMatch | None]:
        if first_is_a:
            ma = score_person_in_tokens(
                tokens, query_a_tokens, query_a_weights, corpus_df=corpus_df, corpus_size=corpus_size, precomputed=pre_a
            ) if has_a else None
            forb = set(range(ma.start_idx, ma.end_idx)) if ma else set()
            mb = score_person_in_tokens(
                tokens, query_b_tokens, query_b_weights, forbidden_indices=forb, corpus_df=corpus_df, corpus_size=corpus_size,
                precomputed=None if forb else pre_b,
            ) if has_b else None
        else:
            mb = score_person_in_tokens(
                tokens, query_b_tokens, query_b_weights, corpus_df=corpus_df, corpus_size=corpus_size, precomputed=pre_b
            ) if has_b else None
            forb = set(range(mb.start_idx, mb.end_idx)) if mb else set()
            ma = score_person_in_tokens(
                tokens, query_a_tokens, query_a_weights, forbidden_indices=forb, corpus_df=corpus_df, corpus_size=corpus_size,
                precomputed=None if forb else pre_a,
            ) if has_a else None

        sa = ma.score if ma else 0.0
        sb = mb.score if mb else 0.0
        if sa > 0.0 and sb > 0.0:
            geom = math.sqrt(sa * sb)
            arith = 0.5 * (sa + sb)
            base = 0.55 * geom + 0.45 * arith
            boost = marital_boost if (min(sa, sb) >= 0.36 and max(sa, sb) >= 0.50) else 0.0
            joint = min(1.0, base + boost)
        else:
            joint = 0.0
        return joint, ma, mb

    j1, ma1, mb1 = _eval_order(True)
    if has_a and has_b:
        j2, ma2, mb2 = _eval_order(False)
        if j2 > j1:
            joint_score, span_a, span_b = j2, ma2, mb2
        else:
            joint_score, span_a, span_b = j1, ma1, mb1
    else:
        joint_score, span_a, span_b = j1, ma1, mb1

    sa = span_a.score if span_a else 0.0
    sb = span_b.score if span_b else 0.0
    matched_a = span_a.matched_text if span_a else ""
    matched_b = span_b.matched_text if span_b else ""
    is_bridge = False

    # Married-Surname Bridge ("Rosina Ortori de Plaza" / "Ortori de Ponte")
    bridge_sim, bridge_text = _check_married_surname_bridge(tokens, span_a, query_b_tokens)
    if bridge_sim >= 0.78 and sa >= 0.55:
        bridge_joint = min(1.0, 0.55 * sa + 0.35 * bridge_sim + 0.10 + (0.04 if has_marital else 0.0))
        if bridge_joint > joint_score:
            joint_score = bridge_joint
            sb = max(sb, bridge_sim * 0.85)
            matched_b = bridge_text
            is_bridge = True

    tier = 0
    tier_label = ""
    if joint_score >= 0.62 and sa >= 0.48 and sb >= 0.48:
        tier = 1
        tier_label = "Probable Couple Match"
    elif joint_score >= 0.46 and min(sa, sb) >= 0.36 and max(sa, sb) >= 0.52:
        tier = 2
        tier_label = "Remotely Similar Couple Candidate"
    else:
        anchor_score, anc_a, anc_b = _check_rare_single_anchor(
            tokens, query_a_tokens, query_a_weights, query_b_tokens, query_b_weights
        )
        if anchor_score >= 0.74:
            tier = 3
            tier_label = "Rare Single-Anchor Safety Net"
            joint_score = max(joint_score, round(anchor_score * 0.58, 4))
            if anc_a and not matched_a:
                matched_a = anc_a
                sa = max(sa, anchor_score)
            if anc_b and not matched_b:
                matched_b = anc_b
                sb = max(sb, anchor_score)

    if tier == 0:
        return None

    return {
        "tier": tier,
        "tier_label": tier_label,
        "joint_score": joint_score,
        "score_a": sa,
        "score_b": sb,
        "has_marital_context": has_marital,
        "is_married_surname_bridge": is_bridge,
        "matched_span_a": matched_a,
        "matched_span_b": matched_b,
        "snippet": window_text.strip()[:500],
    }


def _sliding_windows(text: str, size: int = 600, stride: int = 200) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= size:
        return [clean]
    windows: list[str] = []
    pos = 0
    while pos < len(clean):
        windows.append(clean[pos : pos + size])
        if pos + size >= len(clean):
            break
        pos += stride
    return windows


TRANSCRIPCION_HEADER_RE = re.compile(
    r"(?:^|\n)\s*\*{0,2}TRANSCRIPCI[ÓO]N\*{0,2}\s*:\s*\*{0,2}\s*",
    re.IGNORECASE,
)


def _extract_transcription_body(page: dict[str, Any], fallback_text: str) -> str:
    """Return normalized body text after TRANSCRIPCION: in raw_vlm_output, falling back to fallback_text."""
    raw = page.get("raw_vlm_output")
    if raw:
        m = TRANSCRIPCION_HEADER_RE.search(str(raw))
        if m:
            body = str(raw)[m.end() :].strip()
            if body:
                return dehyphenate_and_normalize(body)
    return fallback_text


def _page_searchable_text(page: dict[str, Any]) -> str:
    parts: list[str] = []
    # normalized_text is already normalized at scan time; fall back to raw fields if absent
    if page.get("normalized_text"):
        parts.append(str(page["normalized_text"]).strip())
    else:
        for key in ("margin_text", "vertical_margin_text", "raw_vlm_output"):
            val = page.get(key)
            if val and str(val).strip():
                parts.append(str(val).strip())
    if page.get("highres_transcription"):
        parts.append(str(page["highres_transcription"]).strip())
    return "\n".join(parts)


def search_pages(
    pages: Sequence[dict[str, Any]],
    person_a: str,
    person_b: str,
    *,
    sensitivity: str = "remotely_similar",
    include_cross_page: bool = True,
) -> list[SearchHit]:
    """Search indexed pages (intra-page + cross-page N/N+1) in < 50 ms on CPU."""
    qa_tokens = tokenize_query(person_a)
    qb_tokens = tokenize_query(person_b)
    if not qa_tokens or not qb_tokens:
        return []

    corpus_size = len(pages)
    # Single-pass pre-extraction of searchable text and token lists for speed (< 50 ms over 881 pages)
    page_texts: dict[int, str] = {}
    page_tokens: dict[int, list[str]] = {}
    corpus_df: dict[str, int] = {}

    for page in pages:
        pid = page["id"]
        txt = _page_searchable_text(page)
        page_texts[pid] = txt
        toks = TOKEN_RE.findall(txt) if page.get("normalized_text") and not page.get("highres_transcription") else tokenize_normalized(txt)
        page_tokens[pid] = toks
        if corpus_size >= 15:
            for tok in set(toks):
                corpus_df[tok] = corpus_df.get(tok, 0) + 1

    qa_weights = compute_query_weights(qa_tokens, corpus_df if corpus_size >= 15 else None, corpus_size)
    qb_weights = compute_query_weights(qb_tokens, corpus_df if corpus_size >= 15 else None, corpus_size)
    all_q_tokens = tuple(dict.fromkeys(qa_tokens + qb_tokens))

    sens = sensitivity.strip().lower()
    allowed_tiers = {1} if sens == "strict" else ({1, 2} if sens == "balanced" else {1, 2, 3})
    best_by_key: dict[tuple[int, int | None], SearchHit] = {}

    def _record_hit(hit: SearchHit) -> None:
        if hit.tier not in allowed_tiers:
            return
        key = (hit.page_id, hit.second_page_id)
        prev = best_by_key.get(key)
        if prev is None or (hit.tier < prev.tier) or (hit.tier == prev.tier and hit.joint_score > prev.joint_score):
            best_by_key[key] = hit

    def _build_matching_vocab() -> set[str]:
        vocab_source = corpus_df.keys() if corpus_size >= 15 else {
            tok for toks in page_tokens.values() for tok in toks
        }
        matched: set[str] = set()
        for tok in vocab_source:
            if tok in GLUE_WORDS or tok in PERSON_BOUNDARY_WORDS or len(tok) < 2:
                continue
            min_thresh = 0.78 if tok in NON_NAME_STOPWORDS else 0.62
            for qt in all_q_tokens:
                if token_similarity(tok, qt) >= min_thresh:
                    matched.add(tok)
                    break
        return matched

    matching_vocab = _build_matching_vocab()
    page_has_signal: dict[int, bool] = {}

    # 1. Intra-page evaluation
    for page in pages:
        pid = page["id"]
        toks = page_tokens[pid]
        has_sig = bool(matching_vocab) and any(t in matching_vocab for t in toks)
        page_has_signal[pid] = has_sig
        if not has_sig:
            continue

        windows: list[tuple[str, str, Sequence[str] | None]] = []
        if page.get("margin_text"):
            windows.append(("margin", str(page["margin_text"]), None))
        if page.get("vertical_margin_text"):
            windows.append(("vertical_margin", str(page["vertical_margin_text"]), None))
        for entry in page.get("entries", []):
            span = entry.get("raw_span") if isinstance(entry, dict) else str(entry)
            if span and span.strip():
                etype = entry.get("entry_type", "registro") if isinstance(entry, dict) else "registro"
                windows.append((f"entry:{etype}", span, None))

        full_text = page_texts[pid]
        slides = _sliding_windows(full_text, size=600, stride=200)
        for idx, win in enumerate(slides):
            windows.append((f"window:{idx}", win, toks if len(slides) == 1 else None))

        for source, win_text, pre_toks in windows:
            res = evaluate_couple_window(
                win_text,
                qa_tokens,
                qa_weights,
                qb_tokens,
                qb_weights,
                corpus_df=corpus_df if corpus_size >= 15 else None,
                corpus_size=corpus_size,
                tokens=pre_toks,
            )
            if res is None:
                continue
            _record_hit(
                SearchHit(
                    tier=res["tier"],
                    tier_label=res["tier_label"],
                    joint_score=res["joint_score"],
                    score_a=res["score_a"],
                    score_b=res["score_b"],
                    page_id=pid,
                    book_id=page["book_id"],
                    seq_index=page["seq_index"],
                    page_num=page.get("page_num"),
                    rel_path=page["rel_path"],
                    folio_str=page.get("folio_str") or "",
                    page_type=page.get("page_type") or "",
                    is_cross_page=False,
                    has_marital_context=res["has_marital_context"],
                    is_married_surname_bridge=res["is_married_surname_bridge"],
                    matched_span_a=res["matched_span_a"],
                    matched_span_b=res["matched_span_b"],
                    snippet=res["snippet"],
                    window_source=source,
                    review_verdict=page.get("review_verdict"),
                    verified=bool(page.get("verified_at")),
                )
            )

    # 2. Cross-page boundary windows for consecutive seq_index in the same book_id
    if include_cross_page and len(pages) >= 2:
        sorted_pages = sorted(pages, key=lambda p: (p["book_id"], p["seq_index"], p.get("frame_idx", 0)))
        for i in range(len(sorted_pages) - 1):
            p1 = sorted_pages[i]
            p2 = sorted_pages[i + 1]
            if p1["book_id"] != p2["book_id"] or (p2["seq_index"] - p1["seq_index"]) > 1:
                continue
            # Fast skip if neither page has any candidate token
            if not (page_has_signal.get(p1["id"]) or page_has_signal.get(p2["id"])):
                continue
            t1 = page_texts[p1["id"]]
            t2 = page_texts[p2["id"]]
            if not t1 or not t2:
                continue
            body1 = _extract_transcription_body(p1, t1)
            body2 = _extract_transcription_body(p2, t2)
            margin2 = dehyphenate_and_normalize(str(p2.get("margin_text") or ""))[:250]
            boundary_parts = [body1[-800:]]
            if margin2:
                boundary_parts.append(margin2)
            boundary_parts.append(body2[:800])
            boundary = "\n".join(part for part in boundary_parts if part)
            res = evaluate_couple_window(
                boundary,
                qa_tokens,
                qa_weights,
                qb_tokens,
                qb_weights,
                corpus_df=corpus_df if corpus_size >= 15 else None,
                corpus_size=corpus_size,
            )
            if res is None:
                continue
            single1 = best_by_key.get((p1["id"], None))
            single2 = best_by_key.get((p2["id"], None))
            best_single_score = max(
                single1.joint_score if single1 and single1.tier <= 2 else 0.0,
                single2.joint_score if single2 and single2.tier <= 2 else 0.0,
            )
            if res["tier"] <= 2 and res["joint_score"] > best_single_score + 0.03:
                _record_hit(
                    SearchHit(
                        tier=res["tier"],
                        tier_label=res["tier_label"],
                        joint_score=res["joint_score"],
                        score_a=res["score_a"],
                        score_b=res["score_b"],
                        page_id=p1["id"],
                        book_id=p1["book_id"],
                        seq_index=p1["seq_index"],
                        page_num=p1.get("page_num"),
                        rel_path=p1["rel_path"],
                        folio_str=p1.get("folio_str") or "",
                        page_type=p1.get("page_type") or "",
                        is_cross_page=True,
                        second_page_id=p2["id"],
                        second_rel_path=p2["rel_path"],
                        second_folio_str=p2.get("folio_str") or "",
                        has_marital_context=res["has_marital_context"],
                        is_married_surname_bridge=res["is_married_surname_bridge"],
                        matched_span_a=res["matched_span_a"],
                        matched_span_b=res["matched_span_b"],
                        snippet=res["snippet"],
                        window_source="cross_page",
                        review_verdict=p1.get("review_verdict"),
                        verified=bool(p1.get("verified_at")),
                    )
                )

    hits = list(best_by_key.values())
    hits.sort(key=lambda h: (h.tier, -h.joint_score, h.book_id, h.seq_index))
    return hits
