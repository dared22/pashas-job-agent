"""Deterministic truthfulness, provenance, and anti-slop verification gate."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence

from job_crawler.documents.ats_check import _build_synonym_lookup, _canonical_keyword, _contains_term
from job_crawler.documents.models import RenderBullet, RenderCVData
from job_crawler.models.application import PostingSnapshot
from job_crawler.models.dossier import CandidateDossier, ExperienceEntry, ProjectEntry, VerifiedBullet
from job_crawler.models.tailor import (
    MatchReport,
    TailoredCVPlan,
    TailoredCoverLetter,
    VerificationIssue,
    VerificationReport,
)

# Captures currency-prefixed numbers, percentages, multipliers, unit-suffixed numbers, years, and plain numbers.
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<!\w)"
    r"(?:(?:NOK|EUR|USD|GBP|SEK|DKK|CHF)\s*|[€$£])?"
    r"\d+(?:[.,]\d+)*"
    r"(?:\s*(?:%|x|×|k|K|M|B|ms|s|GB|TB|MB|KB|kr|NOK|EUR|USD|\+))?"
    r"(?!\w)",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"(?:\.NET|[0-9A-Za-zÀ-ÖØ-öø-ÿ][0-9A-Za-zÀ-ÖØ-öø-ÿ+#.-]*)")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "as", "at", "by", "for", "from", "in", "into",
        "of", "on", "or", "the", "to", "with", "via", "using", "across",
    }
)

_DEFAULT_CLICHES: tuple[str, ...] = (
    "spearheaded",
    "orchestrated",
    "synergies",
    "synergy",
    "leveraged",
    "cutting-edge",
    "results-driven",
    "passionate self-starter",
    "delve",
    "testament to",
    "dynamic landscape",
    "pivotal",
    "tapestry",
    "revolutionized",
    "game-changer",
    "thought leader",
    "hit the ground running",
    # High-precision unslop / humanizer tells
    "underscore",
    "underscores",
    "underscoring",
    "showcase",
    "showcases",
    "showcasing",
    "vibrant",
    "meticulous",
    "meticulously",
    "intricate",
    "fostering",
    "serves as",
    "stands as",
    "boasts",
    "flywheel",
    "north star",
    # High-precision Norwegian AI tells
    "brenner for",
    "lidenskap for",
    "resultatorientert",
    "dynamisk miljø",
    "umiddelbar verdi",
    "fremragende resultater",
    "ideell kandidat",
    "med stor entusiasme",
    "uttrykke min dype interesse",
)

_CONTRAST_SLOP_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bnot\s+(?:just|only|merely)\b[^.!?\n]{1,120}\bbut(?:\s+also)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bit(?:'s|\s+is)\s+not\b[^.!?\n]{1,80},\s*(?:it(?:'s|\s+is)|but)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bthis\s+(?:does\s+not|doesn't)\s+mean\b[^.!?\n]{1,90}\.\s*it\s+means\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bikke\s+bare\b[^.!?\n]{1,120}\bmen(?:\s+også)?\b",
        re.IGNORECASE,
    ),
)

_STAGED_APHORISM_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("staged aphorism", re.compile(r"\bat its core\b", re.IGNORECASE)),
    ("staged aphorism", re.compile(r"\bwhat really matters\b", re.IGNORECASE)),
    (
        "staged aphorism",
        re.compile(r"\bthe real (?:question|challenge|win|issue) is\b", re.IGNORECASE),
    ),
    (
        "staged aphorism",
        re.compile(r"\bis the (?:currency|language|architecture) of\b", re.IGNORECASE),
    ),
    ("staged run-up", re.compile(r"\bhere(?:'s| is) the thing\b", re.IGNORECASE)),
    ("staged run-up", re.compile(r"\blet(?:'s| us) be honest\b", re.IGNORECASE)),
    ("staged closer", re.compile(r"\bthat distinction matters\b", re.IGNORECASE)),
    ("staged manifesto", re.compile(r"\bmy rule is that\b", re.IGNORECASE)),
)

_SHALLOW_ING_TAIL_RE = re.compile(
    r",\s+(?:highlighting|underscoring|emphasizing|ensuring|reflecting|showcasing|fostering|cultivating|demonstrating|enabling)\b",
    re.IGNORECASE,
)

_FORMAL_TRANSITION_START_RE = re.compile(
    r"^(?:Furthermore|Moreover|Additionally|Consequently|Ultimately|Overall|To that end|Dessuten|Videre|Avslutningsvis)\b",
    re.IGNORECASE,
)

_MAGNITUDE_WORD_RE = re.compile(
    r"\b(?:millions?|billions?|thousands?|hundreds of thousands|tens of thousands|million(?:er)?|milliard(?:er)?|tusen(?:er)?)\b",
    re.IGNORECASE,
)

_URL_OR_TIME_COLON_RE = re.compile(r"https?://\S+|\b\d{1,2}:\d{2}\b", re.IGNORECASE)
_PROSE_EN_DASH_OR_DOUBLE_HYPHEN_RE = re.compile(r"(?:\s\u2013\s|\s--\s)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÆØÅ])")

_SMALL_NUM_WORDS: dict[str, str] = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "twelve": "12",
    "sixteen": "16",
    "ett": "1",
    "to": "2",
    "tre": "3",
    "fire": "4",
    "fem": "5",
    "seks": "6",
}
_SPELLED_QTY_RE = re.compile(
    r"\b("
    + "|".join(sorted(_SMALL_NUM_WORDS.keys(), key=len, reverse=True))
    + r")\s+(years?|months?|weeks?|days?|teams?|people|person|engineers?|students?|papers?|models?|projects?|datasets?|proposals?|år|måneder|uker|team)\b",
    re.IGNORECASE,
)

_PRONOUN_I_FORMS = frozenset({"i", "i'm", "i've", "i'd", "i'll", "i’m", "i’ve", "i’d", "i’ll"})

_TECH_TOKEN_LEXICON = frozenset(
    {
        "python", "java", "javascript", "typescript", "golang", "rust", "ruby", "scala",
        "swift", "kotlin", "elixir", "perl", "php", "bash", "shell", "sql", "nosql",
        "html", "css", "matlab", "julia", "fortran", "haskell", "ocaml", "clojure",
        "zig", "solidity", "git", "linux", "unix", "terraform", "kubernetes", "k8s",
        "docker", "ansible", "jenkins", "kafka", "airflow", "snowflake", "databricks",
        "redshift", "bigquery", "spark", "pyspark", "hadoop", "react", "angular", "vue",
        "svelte", "nextjs", "django", "flask", "fastapi", "pytorch", "tensorflow",
        "keras", "xgboost", "lightgbm", "catboost", "langchain", "llamaindex", "numpy",
        "pandas", "scipy", "scikit-learn", "sklearn", "transformers", "mongodb", "redis",
        "elasticsearch", "graphql", "grpc", "aws", "azure", "gcp", "helm", "istio",
        "prometheus", "grafana", "dbt", "looker", "tableau", "powerbi", "supabase",
        "postgres", "postgresql", "mysql", "sqlite", "mlflow", "kubeflow", "ray", "dask",
        "polars", "triton", "onnx", "cuda", "vllm", "huggingface", "streamlit", "heroku",
        "vercel", "cloudflare", "pydantic", "pytest", "vitest", "playwright", "leaflet",
        "threejs", "blender", "typst", "latex", "openai", "anthropic", "faiss", "duckdb",
        "clickhouse", "cassandra", "neo4j", "rabbitmq", "celery", "nginx", "sqlalchemy",
    }
)

_MID_SENTENCE_CAP_RE = re.compile(
    r"(?<![0-9A-Za-zÀ-ÖØ-öø-ÿ_])[A-ZÀ-ÖØ-Þ][0-9A-Za-zÀ-ÖØ-öø-ÿ+#.-]*(?![0-9A-Za-zÀ-ÖØ-öø-ÿ_+#])"
)
_MIXED_OR_ACRONYM_TECH_RE = re.compile(
    r"(?<![0-9A-Za-zÀ-ÖØ-öø-ÿ_])"
    r"(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[0-9]*|[A-Za-z](?:\+\+|#)|\.NET)"
    r"(?![0-9A-Za-zÀ-ÖØ-öø-ÿ_+#])"
)

_COMMON_SENTENCE_STARTERS = frozenset(
    {
        "a", "an", "the", "this", "that", "these", "those", "my", "our", "your", "their", "its", "his", "her",
        "i", "we", "you", "they", "he", "she", "it", "there", "here", "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "in", "at", "on", "for", "from", "with", "without", "before", "after", "during", "while", "whereas", "since", "until", "unless", "once", "by", "to", "of", "over", "under", "above", "below", "through", "throughout", "across", "between", "among", "alongside", "outside", "inside", "beyond", "within", "around", "about", "against", "toward", "towards", "near", "via", "into", "onto", "upon", "despite", "besides", "plus", "per", "like", "unlike",
        "and", "but", "or", "so", "yet", "if", "as", "because", "although", "though", "whether", "neither", "either", "not", "no", "yes",
        "more", "most", "some", "many", "few", "several", "each", "every", "both", "all", "another", "other", "such", "part", "half", "none", "zero",
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "first", "second", "third", "last", "next", "final",
        "earlier", "later", "recently", "now", "then", "still", "also", "too", "even", "just", "only", "together", "instead", "however", "meanwhile", "moreover", "furthermore", "additionally", "consequently", "finally", "overall", "mostly", "primarily", "mainly", "often", "sometimes", "always", "never", "usually", "typically",
        "good", "strong", "clear", "plain", "real", "small", "large", "new", "old", "current", "recent", "past", "future", "similar", "different", "direct", "solid", "practical", "technical", "applied", "offline", "online", "daily", "weekly", "monthly", "annual", "exact",
        "people", "team", "teams", "user", "users", "client", "clients", "customer", "customers", "engineer", "engineers", "analyst", "analysts", "student", "students", "researcher", "researchers", "colleague", "colleagues", "mentor", "mentors",
        "project", "projects", "internship", "internships", "study", "studies", "course", "courses", "coursework", "thesis", "paper", "papers", "benchmark", "benchmarks", "dataset", "datasets", "metric", "metrics", "score", "scores", "number", "numbers", "result", "results",
        "model", "models", "pipeline", "pipelines", "system", "systems", "service", "services", "tool", "tools", "product", "products", "platform", "platforms", "application", "applications", "app", "apps", "software", "code", "work", "experience", "experiences", "background", "education", "research", "search", "data",
        "accuracy", "precision", "recall", "latency", "throughput", "quality", "scale", "scope", "speed", "cost", "costs", "time", "value", "impact", "focus", "goal", "role", "roles", "position", "positions", "job", "chance", "step", "side", "way", "reason", "question", "problem", "problems", "challenge", "challenges", "task", "tasks", "decision", "decisions", "change", "changes", "failure", "failures", "error", "errors", "bug", "bugs", "issue", "issues", "feature", "features", "update", "updates", "version", "versions", "run", "runs", "test", "tests", "check", "checks", "review", "reviews", "plan", "plans", "draft", "idea", "ideas", "skill", "skills", "knowledge", "practice", "habit", "habits", "mindset", "approach", "method", "methods", "technique", "techniques", "setup", "architecture", "design", "structure", "output", "outputs", "input", "inputs", "feedback", "support", "guidance", "mentorship", "ownership", "patience", "discipline", "interest", "given",
        "jeg", "vi", "du", "dere", "de", "det", "den", "dette", "disse", "min", "mitt", "mine", "vår", "vårt", "våre", "deres",
        "forrige", "tidligere", "etter", "før", "under", "ved", "hos", "med", "på", "til", "fra", "om", "som", "når", "hvis", "fordi", "samtidig", "derfor", "her", "der", "gjennom", "utenfor", "blant", "også", "både", "hver", "alle", "flere", "mange", "noen", "andre", "slike", "første", "siste",
        "prosjektet", "arbeidet", "erfaringen", "stillingen", "teamet", "målet", "resultatet", "modellen", "systemet", "løsningen", "oppgavene", "studiene", "bakgrunnen",
    }
)

_NON_ENTITY_STARTER_SUFFIXES = ("ing", "tion", "sion", "ment", "ness", "ity", "ly", "het", "else")

_CLAUSE_BOUNDARY_RE = re.compile(
    r"[,;:]|\b(?:while|when|where|that|which|and|but|or|across|for|with|from|during|since|after|before|on|in|at|into|over|under|to|of|as|by|than|relevant|related|focused|using|deployed|published|accepted|combining|covering|serving|targeting|med|på|til|fra|hos|ved|og|men|som|mens|etter|før)\b",
    re.IGNORECASE,
)

_GENERIC_METRIC_VERBS = frozenset(
    {
        "cut", "cuts", "cutting", "reduced", "reduce", "reducing", "lowered", "lower", "lowering",
        "trimmed", "trim", "dropped", "drop", "improved", "improve", "improving", "increased",
        "increase", "increasing", "boosted", "boost", "grew", "grow", "reached", "reach",
        "achieved", "achieve", "hit", "delivered", "deliver", "built", "build", "made", "make",
        "saved", "save", "ran", "run", "running", "processed", "process", "processing", "handled",
        "handle", "handling", "served", "serve", "serving", "evaluated", "evaluate", "evaluating",
        "checked", "check", "tested", "test", "compared", "compare", "over", "under", "about",
        "around", "nearly", "almost", "more", "than", "less", "past", "also", "while", "only",
        "reduserte", "økte", "nådde", "bygde", "kjørte", "behandlet",
    }
)

_MAGNITUDE_SCALE_MAP: dict[str, str] = {
    "thousand": "thousand",
    "thousands": "thousand",
    "tens of thousands": "tens_of_thousands",
    "hundreds of thousands": "hundreds_of_thousands",
    "million": "million",
    "millions": "million",
    "billion": "billion",
    "billions": "billion",
    "tusen": "thousand",
    "tusener": "thousand",
    "millioner": "million",
    "milliard": "billion",
    "milliarder": "billion",
}
_MAGNITUDE_PHRASE_RE = re.compile(
    r"(?:(?<!\w)(\d+(?:[.,]\d+)*|"
    + "|".join(sorted(_SMALL_NUM_WORDS.keys(), key=len, reverse=True))
    + r")\s+)?"
    r"\b(hundreds of thousands|tens of thousands|millions?|billions?|thousands?|million(?:er)?|milliard(?:er)?|tusen(?:er)?)\b"
    r"(?:\s+(?:of\s+)?([^.!?\n,;:\d]+))?",
    re.IGNORECASE,
)

_BOLD_LEAD_BULLET_RE = re.compile(r"^\s*\*\*[^*\n]{1,40}:?\*\*\s*")

_CANNED_COVER_LETTER_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "canned opener",
        re.compile(r"\bi am writing to express my (?:keen |strong |sincere )?interest\b", re.IGNORECASE),
    ),
    (
        "canned opener",
        re.compile(r"\bi am (?:thrilled|excited|delighted) to (?:apply|submit my application)\b", re.IGNORECASE),
    ),
    (
        "canned opener",
        re.compile(r"\bplease accept this (?:letter|application) as\b", re.IGNORECASE),
    ),
    (
        "canned opener",
        re.compile(r"\bwith this letter,?\s+i (?:wish|am writing) to apply\b", re.IGNORECASE),
    ),
    (
        "canned opener",
        re.compile(
            r"\bjeg skriver for å (?:uttrykke min (?:store )?interesse|søke på stillingen)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "formulaic bridge",
        re.compile(
            r"\bmake(?:s)? me the (?:perfect|ideal) (?:fit|candidate) for this (?:position|role)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "generic flattery",
        re.compile(r"\byour (?:esteemed|prestigious) (?:company|organization)\b", re.IGNORECASE),
    ),
    (
        "generic flattery",
        re.compile(r"\b(?:is|as) an? industry leader\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\boverall,\s+my unique blend\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\bi believe my unique combination of\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\bi would be thrilled to bring my passion\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\bthank you for your time and consideration\b", re.IGNORECASE),
    ),
    (
        "canned closer",
        re.compile(r"\btakk for din tid og vurdering\b", re.IGNORECASE),
    ),
)

_COMPANY_LEGAL_SUFFIX_RE = re.compile(
    r"(?:,?\s+(?:as|asa|ab|oy|aps|a/s|inc\.?|llc|ltd\.?|limited|corp\.?|corporation|gmbh|bv|s\.a\.?))+\s*$",
    re.IGNORECASE,
)

_SAFE_PROSE_NUMBERS = frozenset({"1", "2", "3"})
_MAX_EM_DASHES = 2
_MAX_COVER_LETTER_DASHES = 0
_MIN_VERBATIM_BULLET_WORDS = 8


def _normalize_prose(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).rstrip(".!?;:").casefold()


def _company_mentioned(company: str, text: str) -> bool:
    cleaned = company.strip()
    if not cleaned:
        return True
    candidates = [cleaned]
    core = _COMPANY_LEGAL_SUFFIX_RE.sub("", cleaned).strip()
    if len(core) >= 2 and core.casefold() != cleaned.casefold():
        candidates.append(core)
    return any(
        re.search(rf"(?<!\w){re.escape(cand)}(?!\w)", text, re.IGNORECASE) is not None
        for cand in candidates
    )


def _normalize_numeric_token(raw: str) -> str:
    cleaned = re.sub(r"\s+", "", raw.strip()).replace(",", "").replace("×", "x")
    return cleaned.casefold()


def _extract_numeric_tokens(text: str) -> set[str]:
    return {_normalize_numeric_token(m.group(0)) for m in _NUMERIC_TOKEN_RE.finditer(text) if m.group(0).strip()}


def _expand_allowed_numeric_tokens(tokens: Iterable[str]) -> set[str]:
    """Expand verified source numeric tokens with strictly truthful equivalent notations.

    - Dropping a trailing ``+`` (e.g. ``5000+`` -> ``5000``) is conservative and never inflates a claim.
    - Exact ``k`` / ``m`` magnitude equivalents (e.g. ``5000`` <-> ``5k``, ``1.5m`` <-> ``1500000``)
      are allowed while preserving the ``+`` constraint (never adding ``+`` if the source lacked it).
    """
    expanded: set[str] = set()
    for raw_tok in tokens:
        tok = raw_tok.strip().casefold()
        if not tok:
            continue
        expanded.add(tok)
        has_plus = tok.endswith("+")
        base = tok[:-1] if has_plus else tok
        if has_plus and base:
            expanded.add(base)

        def _add_equiv(val: str) -> None:
            expanded.add(val)
            if has_plus:
                expanded.add(f"{val}+")

        # Pure integer -> compact k / m form (e.g. 5000 -> 5k, 2000000 -> 2m)
        if base.isdigit() and len(base) <= 18:
            try:
                num = int(base)
            except ValueError:
                continue
            if num >= 1_000_000 and num % 1_000_000 == 0:
                _add_equiv(f"{num // 1_000_000}m")
            elif num >= 1_000 and num % 1_000 == 0:
                _add_equiv(f"{num // 1_000}k")
        # Compact k / m form -> expanded integer form (e.g. 5k -> 5000, 1.5m -> 1500000)
        elif 2 <= len(base) <= 18 and base[-1] in ("k", "m"):
            prefix = base[:-1]
            try:
                val = float(prefix)
            except ValueError:
                continue
            mult = 1_000 if base[-1] == "k" else 1_000_000
            scaled = val * mult
            if scaled > 0 and scaled < 1e18 and scaled.is_integer():
                _add_equiv(str(int(scaled)))
    return expanded


def _content_words(text: str) -> set[str]:
    return {
        tok.casefold().strip(".,;:-")
        for tok in _WORD_RE.findall(text)
        if len(tok) >= 2 and tok.casefold() not in _STOPWORDS
    }


def _iter_dossier_factual_texts(dossier: CandidateDossier) -> list[str]:
    """Collect every verified factual text field in the dossier shared across grounding checks."""
    texts: list[str] = [
        dossier.profile_summary,
        *dossier.additional,
        dossier.qa_bank.earliest_start,
        dossier.qa_bank.graduation_date,
        dossier.qa_bank.salary_expectation,
        dossier.qa_bank.notice_period,
    ]
    for exp in dossier.experiences:
        texts.extend((exp.role, exp.organization, exp.location, exp.start_date, exp.end_date))
        for b in exp.bullets:
            texts.append(b.text)
            texts.extend(b.metrics)
    for proj in dossier.projects:
        texts.extend((proj.name, proj.tagline, proj.start_date, proj.end_date))
        for b in proj.bullets:
            texts.append(b.text)
            texts.extend(b.metrics)
    for edu in dossier.education:
        texts.extend(
            (
                edu.degree,
                edu.institution,
                edu.location,
                edu.start_date,
                edu.end_date,
                edu.gpa,
                edu.thesis,
                edu.supervisors,
                *edu.highlights,
            )
        )
    for pub in dossier.publications:
        texts.extend((pub.title, pub.venue, pub.date, pub.status))
    return [t for t in texts if t]


def _collect_dossier_numeric_tokens(dossier: CandidateDossier) -> set[str]:
    tokens: set[str] = set()
    for text in _iter_dossier_factual_texts(dossier):
        tokens.update(_extract_numeric_tokens(text))
    return _expand_allowed_numeric_tokens(tokens)


def _bullet_parent_map(dossier: CandidateDossier) -> dict[str, tuple[VerifiedBullet, ExperienceEntry | ProjectEntry]]:
    mapping: dict[str, tuple[VerifiedBullet, ExperienceEntry | ProjectEntry]] = {}
    for entry in (*dossier.experiences, *dossier.projects):
        for bullet in entry.bullets:
            mapping[bullet.id] = (bullet, entry)
    return mapping


def _allowed_tokens_for_bullet(bullet: VerifiedBullet, parent: ExperienceEntry | ProjectEntry) -> set[str]:
    parts: list[str] = [bullet.text, *bullet.metrics, parent.start_date, parent.end_date]
    if isinstance(parent, ExperienceEntry):
        parts.extend((parent.role, parent.organization))
    else:
        parts.extend((parent.name, parent.tagline))
    tokens: set[str] = set()
    for part in parts:
        if part:
            tokens.update(_extract_numeric_tokens(part))
    return _expand_allowed_numeric_tokens(tokens)


def _allowed_skill_keys(dossier: CandidateDossier) -> set[str]:
    synonym_lookup = _build_synonym_lookup(dossier.alias_map())
    allowed: set[str] = set()

    def _add_with_synonyms(term: str) -> None:
        key = _canonical_keyword(term)
        if not key:
            return
        allowed.add(key)
        allowed.update(synonym_lookup.get(key, ()))

    for skill in dossier.all_skills():
        _add_with_synonyms(skill)
    for canonical, aliases in dossier.alias_map().items():
        _add_with_synonyms(canonical)
        for alias in aliases:
            _add_with_synonyms(alias)
    return allowed


def _compile_phrase_patterns(phrases: Iterable[str]) -> tuple[tuple[str, re.Pattern[str]], ...]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    seen: set[str] = set()
    for raw in phrases:
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        escaped = re.escape(cleaned).replace(r"\ ", r"\s+")
        patterns.append((cleaned, re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)))
    return tuple(patterns)


def _format_dates(start: str, end: str) -> str:
    s = start.strip()
    e = end.strip()
    if s and e:
        return f"{s} – {e}"
    return s or e


def _check_bullet_integrity(
    expected_bullets: Sequence[VerifiedBullet],
    rendered_bullets: Sequence[RenderBullet],
    *,
    location: str,
    entry_kind: str,
    entry_id: str,
    issues: list[VerificationIssue],
) -> None:
    expected_ids = [b.id for b in expected_bullets]
    expected_set = set(expected_ids)
    rendered_ids = [b.id for b in rendered_bullets]
    rendered_set = set(rendered_ids)

    missing = [bid for bid in expected_ids if bid not in rendered_set]
    if missing:
        issues.append(
            VerificationIssue(
                category="structure",
                location=location,
                detail=(
                    f"{entry_kind} {entry_id!r} is missing bullet(s) {', '.join(repr(bid) for bid in missing)}; "
                    "bullets must never be deleted."
                ),
                severity="error",
            )
        )

    extra = [bid for bid in rendered_ids if bid not in expected_set]
    if extra:
        issues.append(
            VerificationIssue(
                category="structure",
                location=location,
                detail=(
                    f"{entry_kind} {entry_id!r} contains unexpected bullet(s) {', '.join(repr(bid) for bid in extra)} "
                    "not belonging to this dossier entry."
                ),
                severity="error",
            )
        )

    if len(rendered_ids) != len(rendered_set):
        issues.append(
            VerificationIssue(
                category="structure",
                location=location,
                detail=f"{entry_kind} {entry_id!r} contains duplicate bullet IDs.",
                severity="error",
            )
        )

    for bullet in rendered_bullets:
        if not bullet.text.strip():
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=location,
                    detail=(
                        f"{entry_kind} {entry_id!r} has blank text for bullet {bullet.id!r}; "
                        "bullets must never be deleted or emptied."
                    ),
                    severity="error",
                )
            )


def _lint_ai_tells(
    text: str,
    location: str,
    phrase_patterns: tuple[tuple[str, re.Pattern[str]], ...],
    issues: list[VerificationIssue],
    *,
    check_bold_lead: bool = False,
    check_canned_letter: bool = False,
) -> None:
    if not text.strip():
        return

    for phrase, pattern in phrase_patterns:
        if pattern.search(text):
            issues.append(
                VerificationIssue(
                    category="ai_slop",
                    location=location,
                    detail=f"Blocked cliché or banned phrase detected: {phrase!r}.",
                    severity="error",
                )
            )

    for contrast_re in _CONTRAST_SLOP_RES:
        if match := contrast_re.search(text):
            issues.append(
                VerificationIssue(
                    category="ai_slop",
                    location=location,
                    detail=f"AI contrast-slop pattern detected: {match.group(0)!r}.",
                    severity="error",
                )
            )
            break

    if check_bold_lead and _BOLD_LEAD_BULLET_RE.search(text):
        issues.append(
            VerificationIssue(
                category="ai_slop",
                location=location,
                detail="Bold-lead bullet prefix (e.g. '**Impact:**') is disallowed.",
                severity="error",
            )
        )

    if check_canned_letter:
        for label, pattern in _CANNED_COVER_LETTER_RES:
            if match := pattern.search(text):
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location=location,
                        detail=f"Canned cover-letter {label} detected: {match.group(0)!r}.",
                        severity="error",
                    )
                )
        for label, pattern in _STAGED_APHORISM_RES:
            if match := pattern.search(text):
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location=location,
                        detail=f"Staged cover-letter {label} detected: {match.group(0)!r}.",
                        severity="error",
                    )
                )


def verify_tailored_content(
    dossier: CandidateDossier,
    plan: TailoredCVPlan,
    cv_data: RenderCVData,
    cover_letter: TailoredCoverLetter | None = None,
    *,
    snapshot: PostingSnapshot | None = None,
) -> VerificationReport:
    """Run deterministic truthfulness, provenance, edit-guard, and anti-slop checks."""
    issues: list[VerificationIssue] = []

    bullet_parents = _bullet_parent_map(dossier)
    dossier_numbers = _collect_dossier_numeric_tokens(dossier)
    allowed_skills = _allowed_skill_keys(dossier)
    phrase_patterns = _compile_phrase_patterns((*_DEFAULT_CLICHES, *dossier.style.banned_phrases))

    # 1. Entity & structural provenance locks on plan IDs and rendered identity
    valid_exp_ids = {e.id for e in dossier.experiences}
    for eid in plan.experience_ids:
        if eid not in valid_exp_ids:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"plan.experience_ids[{eid}]",
                    detail=f"Unknown experience_id not present in dossier: {eid!r}.",
                )
            )

    valid_proj_ids = {p.id for p in dossier.projects}
    for pid in plan.project_ids:
        if pid not in valid_proj_ids:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"plan.project_ids[{pid}]",
                    detail=f"Unknown project_id not present in dossier: {pid!r}.",
                )
            )

    valid_pub_ids = {p.id for p in dossier.publications}
    for pub_id in plan.publication_ids:
        if pub_id not in valid_pub_ids:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"plan.publication_ids[{pub_id}]",
                    detail=f"Unknown publication_id not present in dossier: {pub_id!r}.",
                )
            )

    if cv_data.name != dossier.identity.name:
        issues.append(
            VerificationIssue(
                category="entity_lock",
                location="cv_data.name",
                detail=f"Rendered CV name {cv_data.name!r} does not match dossier identity {dossier.identity.name!r}.",
            )
        )
    if cv_data.email != dossier.identity.email:
        issues.append(
            VerificationIssue(
                category="entity_lock",
                location="cv_data.email",
                detail=f"Rendered CV email {cv_data.email!r} does not match dossier identity {dossier.identity.email!r}.",
            )
        )

    valid_exp_triples = {(e.organization, e.role) for e in dossier.experiences}
    for idx, exp in enumerate(cv_data.experiences):
        if (exp.organization, exp.role) not in valid_exp_triples:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv_data.experiences[{idx}]",
                    detail=f"Experience ({exp.role!r} at {exp.organization!r}) does not match any verified dossier entry.",
                )
            )

    valid_edu_pairs = {(e.institution, e.degree) for e in dossier.education}
    for idx, edu in enumerate(cv_data.education):
        if (edu.institution, edu.degree) not in valid_edu_pairs:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv_data.education[{idx}]",
                    detail=f"Education ({edu.degree!r} at {edu.institution!r}) does not match any verified dossier entry.",
                )
            )

    valid_proj_names = {p.name for p in dossier.projects}
    for idx, proj in enumerate(cv_data.projects):
        if proj.name not in valid_proj_names:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv_data.projects[{idx}]",
                    detail=f"Project {proj.name!r} does not match any verified dossier entry.",
                )
            )

    valid_pub_titles = {p.title for p in dossier.publications}
    for idx, pub in enumerate(cv_data.publications):
        if pub.title not in valid_pub_titles:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv_data.publications[{idx}]",
                    detail=f"Publication {pub.title!r} does not match any verified dossier entry.",
                )
            )

    # 1b. Structural preservation locks: never delete experiences/bullets; enforce project slot count & project bullets
    unmatched_rendered_exp_indices = list(range(len(cv_data.experiences)))
    for exp in dossier.experiences:
        exp_dates = _format_dates(exp.start_date, exp.end_date)
        exp_bullet_ids = {b.id for b in exp.bullets}
        matched_exp_idx: int | None = None
        best_exp_score = -1

        for r_idx in unmatched_rendered_exp_indices:
            r_exp = cv_data.experiences[r_idx]
            if (r_exp.organization, r_exp.role) != (exp.organization, exp.role):
                continue
            r_bullet_ids = {b.id for b in r_exp.bullets}
            score = 0
            if exp_bullet_ids and (exp_bullet_ids & r_bullet_ids):
                score += 100 + len(exp_bullet_ids & r_bullet_ids)
            if r_exp.dates == exp_dates:
                score += 10
            if r_exp.location == exp.location:
                score += 1
            if score > best_exp_score:
                best_exp_score = score
                matched_exp_idx = r_idx

        if matched_exp_idx is None:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv_data.experiences[{exp.id}]",
                    detail=(
                        f"Missing experience {exp.id!r} ({exp.role!r} at {exp.organization!r}) in rendered CV; "
                        "experiences must never be deleted."
                    ),
                    severity="error",
                )
            )
            continue

        unmatched_rendered_exp_indices.remove(matched_exp_idx)
        _check_bullet_integrity(
            exp.bullets,
            cv_data.experiences[matched_exp_idx].bullets,
            location=f"cv_data.experiences[{exp.id}]",
            entry_kind="Experience",
            entry_id=exp.id,
            issues=issues,
        )

    for r_idx in unmatched_rendered_exp_indices:
        r_exp = cv_data.experiences[r_idx]
        if (r_exp.organization, r_exp.role) in valid_exp_triples:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv_data.experiences[{r_idx}]",
                    detail=(
                        f"Duplicate rendered experience ({r_exp.role!r} at {r_exp.organization!r}); "
                        f"expected {len(dossier.experiences)} experience(s), got {len(cv_data.experiences)}."
                    ),
                    severity="error",
                )
            )

    expected_project_slots = min(dossier.style.project_slots, len(dossier.projects))
    if len(cv_data.projects) != expected_project_slots:
        issues.append(
            VerificationIssue(
                category="structure",
                location="cv_data.projects",
                detail=(
                    f"Rendered CV has {len(cv_data.projects)} project(s), expected exactly "
                    f"{expected_project_slots} (style.project_slots={dossier.style.project_slots}, "
                    f"pool_size={len(dossier.projects)})."
                ),
                severity="error",
            )
        )

    required_plan_proj_ids = tuple(
        dict.fromkeys(pid for pid in plan.project_ids if pid in valid_proj_ids)
    )[:expected_project_slots]
    required_plan_proj_set = set(required_plan_proj_ids)

    unmatched_dossier_proj_indices = list(range(len(dossier.projects)))
    rendered_matched_proj_ids: set[str] = set()
    for r_idx, r_proj in enumerate(cv_data.projects):
        if r_proj.name not in valid_proj_names:
            continue
        r_bullet_ids = {b.id for b in r_proj.bullets}
        matched_proj_idx: int | None = None
        best_proj_score = -1

        for p_idx in unmatched_dossier_proj_indices:
            proj = dossier.projects[p_idx]
            if proj.name != r_proj.name:
                continue
            proj_bullet_ids = {b.id for b in proj.bullets}
            score = 0
            if proj_bullet_ids and (proj_bullet_ids & r_bullet_ids):
                score += 100 + len(proj_bullet_ids & r_bullet_ids)
            if proj.id in required_plan_proj_set:
                score += 20
            if r_proj.tagline == proj.tagline:
                score += 10
            if r_proj.dates == _format_dates(proj.start_date, proj.end_date):
                score += 5
            if score > best_proj_score:
                best_proj_score = score
                matched_proj_idx = p_idx

        if matched_proj_idx is None:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv_data.projects[{r_idx}]",
                    detail=f"Duplicate rendered project {r_proj.name!r}; each selected project must be unique.",
                    severity="error",
                )
            )
            continue

        unmatched_dossier_proj_indices.remove(matched_proj_idx)
        matched_proj = dossier.projects[matched_proj_idx]
        rendered_matched_proj_ids.add(matched_proj.id)
        _check_bullet_integrity(
            matched_proj.bullets,
            r_proj.bullets,
            location=f"cv_data.projects[{matched_proj.id}]",
            entry_kind="Project",
            entry_id=matched_proj.id,
            issues=issues,
        )

    for req_pid in required_plan_proj_ids:
        if req_pid not in rendered_matched_proj_ids:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv_data.projects[{req_pid}]",
                    detail=(
                        f"Selected project {req_pid!r} from plan.project_ids is missing from rendered CV; "
                        "rendered projects must include the plan's selected pool projects."
                    ),
                    severity="error",
                )
            )

    # 2. Profile summary numeric lock + anti-slop
    if plan.profile_summary:
        for tok in sorted(_extract_numeric_tokens(plan.profile_summary) - dossier_numbers):
            issues.append(
                VerificationIssue(
                    category="numeric_lock",
                    location="cv.profile_summary",
                    detail=f"Unverified numeric token {tok!r} in profile_summary not found in dossier.",
                )
            )
        _lint_ai_tells(plan.profile_summary, "cv.profile_summary", phrase_patterns, issues)

    # 3. Bullet edits: entity lock, duplicate check, numeric lock, edit-distance guard, anti-slop
    seen_edit_ids: set[str] = set()
    for edit in plan.bullet_edits:
        if edit.bullet_id in seen_edit_ids:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location=f"cv.bullet[{edit.bullet_id}]",
                    detail=f"Duplicate bullet edit for bullet_id {edit.bullet_id!r}.",
                )
            )
            continue
        seen_edit_ids.add(edit.bullet_id)

        entry_pair = bullet_parents.get(edit.bullet_id)
        if entry_pair is None:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location=f"cv.bullet[{edit.bullet_id}]",
                    detail=f"Bullet edit references unknown bullet_id {edit.bullet_id!r}.",
                )
            )
            continue

        source_bullet, parent_entry = entry_pair
        allowed_nums = _allowed_tokens_for_bullet(source_bullet, parent_entry)
        invented_nums = sorted(_extract_numeric_tokens(edit.text) - allowed_nums)
        for tok in invented_nums:
            issues.append(
                VerificationIssue(
                    category="numeric_lock",
                    location=f"cv.bullet[{edit.bullet_id}]",
                    detail=f"Invented or altered numeric token {tok!r} not present in source bullet {edit.bullet_id!r}.",
                )
            )

        # Edit-distance / token-overlap guard
        src_words = _content_words(source_bullet.text)
        edit_words = _content_words(edit.text)
        if src_words and edit_words:
            overlap = len(src_words & edit_words)
            recall = overlap / len(src_words)
            jaccard = overlap / len(src_words | edit_words)
            if recall < 0.35 or jaccard < 0.25:
                issues.append(
                    VerificationIssue(
                        category="edit_guard",
                        location=f"cv.bullet[{edit.bullet_id}]",
                        detail=(
                            f"Extreme rewrite of source bullet {edit.bullet_id!r} "
                            f"(token recall={recall:.2f}, jaccard={jaccard:.2f}); keep edits surgical."
                        ),
                        severity="error",
                    )
                )
            elif recall < 0.55 or jaccard < 0.40:
                issues.append(
                    VerificationIssue(
                        category="edit_guard",
                        location=f"cv.bullet[{edit.bullet_id}]",
                        detail=(
                            f"Heavy rewrite of source bullet {edit.bullet_id!r} "
                            f"(token recall={recall:.2f}, jaccard={jaccard:.2f}); prefer minimal edits."
                        ),
                        severity="warning",
                    )
                )

        _lint_ai_tells(
            edit.text,
            f"cv.bullet[{edit.bullet_id}]",
            phrase_patterns,
            issues,
            check_bold_lead=True,
        )

    # 4. Skill provenance lock
    for group in plan.skill_groups:
        for item in group.items:
            if _canonical_keyword(item) not in allowed_skills:
                issues.append(
                    VerificationIssue(
                        category="skill_lock",
                        location=f"cv.skill_groups[{group.category}]",
                        detail=f"Skill {item!r} is not present in dossier.all_skills() or dossier.alias_map().",
                    )
                )

    # 5. CV-wide em-dash overuse check (profile_summary + all rendered bullets)
    cv_em_dash_text = "\n".join(
        [
            cv_data.profile_summary,
            *(b.text for exp in cv_data.experiences for b in exp.bullets),
            *(b.text for proj in cv_data.projects for b in proj.bullets),
        ]
    )
    cv_em_dashes = cv_em_dash_text.count("\u2014")
    if cv_em_dashes > _MAX_EM_DASHES:
        issues.append(
            VerificationIssue(
                category="ai_slop",
                location="cv",
                detail=f"Em-dash overuse in CV ({cv_em_dashes} em-dashes; max {_MAX_EM_DASHES}).",
                severity="error",
            )
        )

    # 6. Cover letter verification (numeric lock, structure, anti-slop, em-dash overuse)
    if cover_letter is not None:
        if not cover_letter.paragraphs:
            issues.append(
                VerificationIssue(
                    category="structure",
                    location="cover_letter",
                    detail="Cover letter must contain at least one non-empty paragraph.",
                    severity="error",
                )
            )
        else:
            allowed_letter_nums = set(dossier_numbers) | _SAFE_PROSE_NUMBERS
            if snapshot is not None:
                for snap_text in (
                    snapshot.title,
                    snapshot.company,
                    snapshot.description,
                    snapshot.requirements,
                    snapshot.compensation or "",
                    snapshot.deadline or "",
                ):
                    if snap_text:
                        allowed_letter_nums.update(_expand_allowed_numeric_tokens(_extract_numeric_tokens(snap_text)))

            verbatim_bullets = [
                (bid, _normalize_prose(bullet.text))
                for bid, (bullet, _) in bullet_parents.items()
                if len(_WORD_RE.findall(bullet.text)) >= _MIN_VERBATIM_BULLET_WORDS
            ]
            flagged_verbatim_ids: set[str] = set()

            for field_name, field_text in (
                ("cover_letter.salutation", cover_letter.salutation),
                ("cover_letter.sign_off", cover_letter.sign_off),
            ):
                if field_text:
                    for tok in sorted(_extract_numeric_tokens(field_text) - allowed_letter_nums):
                        issues.append(
                            VerificationIssue(
                                category="numeric_lock",
                                location=field_name,
                                detail=f"Unverified numeric token {tok!r} in {field_name} not found in dossier or posting.",
                            )
                        )

            for idx, para in enumerate(cover_letter.paragraphs):
                loc = f"cover_letter.paragraphs[{idx}]"
                for tok in sorted(_extract_numeric_tokens(para) - allowed_letter_nums):
                    issues.append(
                        VerificationIssue(
                            category="numeric_lock",
                            location=loc,
                            detail=f"Unverified numeric token {tok!r} in cover letter not found in dossier or posting.",
                        )
                    )
                _lint_ai_tells(
                    para,
                    loc,
                    phrase_patterns,
                    issues,
                    check_canned_letter=True,
                )
                norm_para = _normalize_prose(para)
                for bid, norm_bullet in verbatim_bullets:
                    if bid not in flagged_verbatim_ids and norm_bullet and norm_bullet in norm_para:
                        flagged_verbatim_ids.add(bid)
                        issues.append(
                            VerificationIssue(
                                category="structure",
                                location=loc,
                                detail=(
                                    f"Cover letter reproduces dossier bullet {bid!r} verbatim; "
                                    "reframe as a narrative proof story (theme -> context -> action -> why it matters) "
                                    "instead of regurgitating the CV."
                                ),
                                severity="warning",
                            )
                        )

            letter_full = "\n".join((cover_letter.salutation, *cover_letter.paragraphs, cover_letter.sign_off))
            letter_body = "\n".join(cover_letter.paragraphs)
            letter_em_dashes = letter_full.count("\u2014")
            letter_prose_dashes = len(_PROSE_EN_DASH_OR_DOUBLE_HYPHEN_RE.findall(letter_body))
            if letter_em_dashes > _MAX_COVER_LETTER_DASHES:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail=(
                            f"Em-dash overuse in cover letter ({letter_em_dashes} em-dashes; "
                            f"max {_MAX_COVER_LETTER_DASHES}). Use plain periods or commas."
                        ),
                        severity="error",
                    )
                )
            elif letter_prose_dashes > _MAX_COVER_LETTER_DASHES:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail=(
                            f"Prose dash connector overuse in cover letter ({letter_prose_dashes} en-dash/double-hyphen "
                            "connectors). Use plain periods or commas."
                        ),
                        severity="error",
                    )
                )

            # Rhetorical colons in cover letter body (exclude URLs and clock times)
            colon_count = _URL_OR_TIME_COLON_RE.sub("", letter_body).count(":")
            if colon_count >= 2:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail=(
                            f"Rhetorical colon overuse in cover letter body ({colon_count} colons). "
                            "Rewrite colon clauses as plain declarative sentences."
                        ),
                        severity="error",
                    )
                )
            elif colon_count == 1:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail="Avoid rhetorical mid-sentence colons in cover letter prose; prefer a period or comma.",
                        severity="warning",
                    )
                )

            # Semicolons in cover letter body
            semicolon_count = letter_body.count(";")
            if semicolon_count >= 2:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail=(
                            f"Semicolon overuse in cover letter body ({semicolon_count} semicolons). "
                            "Split into plain sentences matching the candidate's voice."
                        ),
                        severity="error",
                    )
                )
            elif semicolon_count == 1:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail="Semicolon in cover letter prose; prefer plain periods or commas.",
                        severity="warning",
                    )
                )

            # Shallow -ing participial tails
            ing_matches = [m.group(0).strip() for m in _SHALLOW_ING_TAIL_RE.finditer(letter_body)]
            if len(ing_matches) >= 2:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail=(
                            f"Repeated shallow '-ing' participial tails ({', '.join(ing_matches[:3])}); "
                            "replace with concrete finite verbs."
                        ),
                        severity="error",
                    )
                )
            elif len(ing_matches) == 1:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail=f"Shallow '-ing' participial tail detected ({ing_matches[0]!r}); state the concrete fact directly.",
                        severity="warning",
                    )
                )

            # Spelled-out magnitude grounding guard (catches ungrounded "millions", "billions", etc.)
            if snapshot is not None:
                grounding_corpus = "\n".join(
                    (
                        *_iter_dossier_factual_texts(dossier),
                        snapshot.title,
                        snapshot.company,
                        snapshot.description,
                        snapshot.requirements,
                    )
                ).casefold()
                for mag_match in _MAGNITUDE_WORD_RE.finditer(letter_body):
                    mag_word = mag_match.group(0).casefold()
                    if mag_word not in grounding_corpus:
                        issues.append(
                            VerificationIssue(
                                category="numeric_lock",
                                location="cover_letter",
                                detail=(
                                    f"Ungrounded magnitude term {mag_match.group(0)!r} in cover letter "
                                    "not present in dossier or posting snapshot."
                                ),
                                severity="error",
                            )
                        )
                        break

            # Sentence-level rhythm, formal transition density, and repeated openings
            sentences: list[str] = []
            for para in cover_letter.paragraphs:
                for sent in _SENTENCE_SPLIT_RE.split(para.strip()):
                    cleaned_sent = sent.strip()
                    if cleaned_sent:
                        sentences.append(cleaned_sent)

            formal_transitions = [
                s.split()[0]
                for s in sentences
                if _FORMAL_TRANSITION_START_RE.search(s)
            ]
            if len(formal_transitions) >= 2:
                issues.append(
                    VerificationIssue(
                        category="ai_slop",
                        location="cover_letter",
                        detail=(
                            f"Heavy formal transition density ({', '.join(formal_transitions[:4])}); "
                            "let paragraphs flow naturally without stock transition glue."
                        ),
                        severity="warning",
                    )
                )

            sent_word_counts = [len(re.findall(r"\b\w+\b", s)) for s in sentences]
            if len(sent_word_counts) >= 6:
                mean_len = statistics.mean(sent_word_counts)
                stdev_len = statistics.pstdev(sent_word_counts)
                cv = (stdev_len / mean_len) if mean_len > 0 else 0.0
                if cv < 0.28:
                    issues.append(
                        VerificationIssue(
                            category="ai_slop",
                            location="cover_letter",
                            detail=(
                                f"Uniform AI-like sentence rhythm (CV={cv:.2f} across {len(sent_word_counts)} sentences); "
                                "mix shorter 8-14 word sentences with longer technical ones."
                            ),
                            severity="warning",
                        )
                    )
                if mean_len > 26.0:
                    issues.append(
                        VerificationIssue(
                            category="ai_slop",
                            location="cover_letter",
                            detail=(
                                f"Dense average sentence length ({mean_len:.1f} words); "
                                "split packed clauses closer to ~18-22 words per sentence."
                            ),
                            severity="warning",
                        )
                    )

            # 3+ consecutive sentences starting with the exact same word (e.g. "I ... I ... I ...")
            first_words = [
                m.group(0).casefold()
                for s in sentences
                if (m := re.match(r"[A-Za-zÆØÅæøå]+", s))
            ]
            for i in range(len(first_words) - 2):
                if first_words[i] == first_words[i + 1] == first_words[i + 2]:
                    issues.append(
                        VerificationIssue(
                            category="ai_slop",
                            location="cover_letter",
                            detail=(
                                f"Three consecutive sentences open with {first_words[i]!r}; "
                                "vary sentence openings."
                            ),
                            severity="warning",
                        )
                    )
                    break

            # Duplicate signature check inside sign_off
            if dossier.identity.name.strip() and re.search(
                rf"(?<!\w){re.escape(dossier.identity.name.strip())}(?!\w)",
                cover_letter.sign_off,
                re.IGNORECASE,
            ):
                issues.append(
                    VerificationIssue(
                        category="structure",
                        location="cover_letter.sign_off",
                        detail=(
                            f"sign_off should contain only the closing phrase, not candidate name "
                            f"{dossier.identity.name!r} (printed separately by template)."
                        ),
                        severity="warning",
                    )
                )

            if snapshot is not None and snapshot.company.strip():
                if not _company_mentioned(snapshot.company, letter_full):
                    issues.append(
                        VerificationIssue(
                            category="structure",
                            location="cover_letter",
                            detail=(
                                f"Cover letter never mentions target company {snapshot.company!r}; "
                                "anchor the hook and 'Why this company?' paragraph in specific company context."
                            ),
                            severity="warning",
                        )
                    )

            word_count = len(re.findall(r"\b\w+\b", " ".join(cover_letter.paragraphs)))
            if word_count < 120 or word_count > 480:
                issues.append(
                    VerificationIssue(
                        category="structure",
                        location="cover_letter",
                        detail=f"Cover letter body word count ({word_count}) is outside the recommended 120-480 word range.",
                        severity="warning",
                    )
                )

            para_count = len(cover_letter.paragraphs)
            if (para_count == 1 and word_count >= 120) or para_count > 6:
                issues.append(
                    VerificationIssue(
                        category="structure",
                        location="cover_letter",
                        detail=(
                            f"Cover letter has {para_count} paragraph(s); aim for 3-5 focused, scannable paragraphs "
                            "(hook + summary, top 2 evidence stories, why this company, crisp closer)."
                        ),
                        severity="warning",
                    )
                )

    passed = not any(issue.severity == "error" for issue in issues)
    return VerificationReport(passed=passed, issues=tuple(issues))


def _singularize_unit(word: str) -> str:
    w = word.casefold().strip(".,;:-")
    if len(w) > 3 and w.endswith("es") and w[-3] in ("s", "x", "z", "h"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _extract_numeric_occurrences(
    text: str,
) -> list[tuple[str, frozenset[str], frozenset[str], frozenset[str]]]:
    """Return ``(normalized_num, primary_metric_anchors, local_neighbor_words, sentence_content_words)``."""
    occurrences: list[tuple[str, frozenset[str], frozenset[str], frozenset[str]]] = []
    for para in text.splitlines():
        for sent in _SENTENCE_SPLIT_RE.split(para.strip()):
            cleaned = sent.strip()
            if not cleaned:
                continue
            sent_words = frozenset(_content_words(cleaned))
            matches = [m for m in _NUMERIC_TOKEN_RE.finditer(cleaned) if m.group(0).strip()]
            for idx, m in enumerate(matches):
                norm = _normalize_numeric_token(m.group(0))
                left_bound = matches[idx - 1].end() if idx > 0 else 0
                right_bound = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
                left_raw = cleaned[left_bound:m.start()]
                right_raw = cleaned[m.end():right_bound]

                left_tokens = [
                    w.casefold().strip(".,;:-")
                    for w in _WORD_RE.findall(left_raw)
                    if len(w) >= 2 and w.casefold() not in _STOPWORDS and not w[0].isdigit()
                ]
                right_tokens = [
                    w.casefold().strip(".,;:-")
                    for w in _WORD_RE.findall(right_raw)
                    if len(w) >= 2 and w.casefold() not in _STOPWORDS and not w[0].isdigit()
                ]
                neighbors = frozenset((*left_tokens[-3:], *right_tokens[:3]))

                right_clause = _CLAUSE_BOUNDARY_RE.split(right_raw, maxsplit=1)[0]
                right_np = [
                    w.casefold().strip(".,;:-")
                    for w in _WORD_RE.findall(right_clause)
                    if len(w) >= 2 and w.casefold() not in _STOPWORDS and not w[0].isdigit()
                ]
                pre_noun_candidates = [w for w in left_tokens if w not in _GENERIC_METRIC_VERBS]
                if right_np:
                    primary = frozenset((_singularize_unit(right_np[-1]), right_np[-1]))
                elif pre_noun_candidates:
                    head = pre_noun_candidates[-1]
                    primary = frozenset((_singularize_unit(head), head))
                else:
                    primary = frozenset()
                occurrences.append((norm, primary, neighbors, sent_words))
    return occurrences


def _extract_spelled_qty_counts(text: str) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for m in _SPELLED_QTY_RE.finditer(text):
        num = _SMALL_NUM_WORDS.get(m.group(1).casefold(), m.group(1).casefold())
        unit = m.group(2).casefold().rstrip("s")
        counts[(num, unit)] += 1
    return counts


def _extract_magnitude_occurrences(text: str) -> list[tuple[str, str, str]]:
    """Return ``(normalized_coeff, normalized_scale, head_unit_noun)`` for each magnitude occurrence."""
    occurrences: list[tuple[str, str, str]] = []
    for m in _MAGNITUDE_PHRASE_RE.finditer(text):
        raw_coeff = (m.group(1) or "").strip().casefold()
        if not raw_coeff:
            coeff = ""
        elif raw_coeff in _SMALL_NUM_WORDS:
            coeff = _SMALL_NUM_WORDS[raw_coeff]
        else:
            coeff = _normalize_numeric_token(raw_coeff)
        raw_scale = re.sub(r"\s+", " ", m.group(2).strip().casefold())
        scale = _MAGNITUDE_SCALE_MAP.get(raw_scale, raw_scale)
        raw_tail = m.group(3) or ""
        tail_np = _CLAUSE_BOUNDARY_RE.split(raw_tail, maxsplit=1)[0]
        np_words = [
            w.casefold().strip(".,;:-")
            for w in _WORD_RE.findall(tail_np)
            if len(w) >= 2 and w.casefold() not in _STOPWORDS and not w[0].isdigit()
        ]
        head_unit = _singularize_unit(np_words[-1]) if np_words else ""
        occurrences.append((coeff, scale, head_unit))
    return occurrences


def _extract_proper_and_tech_tokens(text: str) -> set[str]:
    """Collect mid-sentence proper nouns, mixed-case/acronym/symbol tech tokens, known tools, and sentence-initial entities."""
    found: set[str] = set()
    # 1. Known technical tool lexicon anywhere (case-insensitive)
    for word in _WORD_RE.findall(text):
        low = word.casefold().strip(".,;:-")
        if low in _TECH_TOKEN_LEXICON:
            found.add(low)
    # 2. Mixed-case or all-caps/symbol technical tokens anywhere (e.g. PyTorch, AWS, C++, C#, .NET)
    for m in _MIXED_OR_ACRONYM_TECH_RE.finditer(text):
        tok = m.group(0).strip(".,;:-")
        if len(tok) >= 2:
            found.add(tok.casefold())
    # 3. Sentence-initial entity candidates (independent of verb vocabulary) + mid-sentence proper nouns.
    for para in text.splitlines():
        for sent in _SENTENCE_SPLIT_RE.split(para.strip()):
            cleaned = sent.strip()
            if not cleaned:
                continue
            first_match = re.match(r"^\s*[\"'“«(\[]*([0-9A-Za-zÀ-ÖØ-öø-ÿ+#.-]+)", cleaned)
            if first_match:
                first_tok = first_match.group(1).strip(".,;:-")
                first_low = first_tok.casefold()
                if (
                    len(first_tok) >= 2
                    and first_tok[0].isupper()
                    and not first_tok[0].isdigit()
                    and first_low not in _COMMON_SENTENCE_STARTERS
                    and first_low not in _PRONOUN_I_FORMS
                    and not first_low.endswith(_NON_ENTITY_STARTER_SUFFIXES)
                ):
                    found.add(first_low)
                body_after_first = cleaned[first_match.end():]
            else:
                body_after_first = cleaned
            for m in _MID_SENTENCE_CAP_RE.finditer(body_after_first):
                tok = m.group(0).strip(".,;:-")
                low = tok.casefold()
                if not tok or low in _PRONOUN_I_FORMS:
                    continue
                found.add(low)
    return found


def verify_humanizer_fact_preservation(
    draft: TailoredCoverLetter,
    polished: TailoredCoverLetter,
    dossier: CandidateDossier,
    match_report: MatchReport,
    *,
    snapshot: PostingSnapshot | None = None,
) -> tuple[VerificationIssue, ...]:
    """Ensure Stage 2 humanizer preserves Stage 1 facts without metric swaps, entity drift, or gap claims."""
    issues: list[VerificationIssue] = []
    draft_body = "\n".join(draft.paragraphs)
    polished_body = "\n".join(polished.paragraphs)
    draft_all_rendered = "\n".join(p for p in (draft.salutation, draft_body, draft.sign_off) if p.strip())
    polished_all_rendered = "\n".join(p for p in (polished.salutation, polished_body, polished.sign_off) if p.strip())

    if not polished_body.strip():
        return (
            VerificationIssue(
                category="structure",
                location="cover_letter",
                detail="Humanized cover letter is empty.",
                severity="error",
            ),
        )

    # 0. Freeze salutation and sign_off against factual/entity injections outside body paragraphs
    if polished.salutation.strip() != draft.salutation.strip():
        issues.append(
            VerificationIssue(
                category="entity_lock",
                location="cover_letter.salutation",
                detail=(
                    f"Humanizer altered salutation from {draft.salutation!r} to {polished.salutation!r}; "
                    "salutation must remain frozen from draft."
                ),
                severity="error",
            )
        )
    if polished.sign_off.strip() != draft.sign_off.strip():
        issues.append(
            VerificationIssue(
                category="entity_lock",
                location="cover_letter.sign_off",
                detail=(
                    f"Humanizer altered sign_off from {draft.sign_off!r} to {polished.sign_off!r}; "
                    "sign_off must remain frozen from draft."
                ),
                severity="error",
            )
        )

    # 1. Exact numeric & date preservation (ALL numbers including small durations + metric-noun anchor binding)
    draft_occ = _extract_numeric_occurrences(draft_all_rendered)
    polished_occ = _extract_numeric_occurrences(polished_all_rendered)

    draft_nums_all = {tok for tok, _, _, _ in draft_occ}
    polished_nums_all = {tok for tok, _, _, _ in polished_occ}
    allowed_from_draft = _expand_allowed_numeric_tokens(draft_nums_all)
    polished_expanded = _expand_allowed_numeric_tokens(polished_nums_all)

    for tok in sorted(polished_nums_all - allowed_from_draft):
        issues.append(
            VerificationIssue(
                category="numeric_lock",
                location="cover_letter",
                detail=f"Humanizer introduced or altered numeric token {tok!r} not present in draft.",
                severity="error",
            )
        )
    for tok in sorted(draft_nums_all):
        if not (_expand_allowed_numeric_tokens((tok,)) & polished_expanded):
            issues.append(
                VerificationIssue(
                    category="numeric_lock",
                    location="cover_letter",
                    detail=f"Humanizer dropped draft numeric token {tok!r}.",
                    severity="error",
                )
            )

    # Bind each draft numeric occurrence to a unique matching polished occurrence sharing its
    # attached metric/unit head noun (independent of verbs like "slashed"/"decreased").
    if not issues and (draft_occ or polished_occ):
        used_polished: set[int] = set()
        for d_tok, d_primary, d_neighbors, d_sent in draft_occ:
            d_equivs = _expand_allowed_numeric_tokens((d_tok,))
            best_idx: int | None = None
            best_score = -1
            for p_idx, (p_tok, p_primary, p_neighbors, p_sent) in enumerate(polished_occ):
                if p_idx in used_polished:
                    continue
                if not (d_equivs & _expand_allowed_numeric_tokens((p_tok,))):
                    continue
                primary_overlap = len(d_primary & p_primary)
                neighbor_overlap = len(d_neighbors & p_neighbors)
                sent_overlap = len(d_sent & p_sent)
                if d_primary and primary_overlap == 0:
                    continue
                if not d_primary and d_neighbors and neighbor_overlap == 0:
                    continue
                if not d_primary and not d_neighbors and d_sent and sent_overlap == 0:
                    continue
                score = primary_overlap * 100 + neighbor_overlap * 10 + sent_overlap
                if score > best_score:
                    best_score = score
                    best_idx = p_idx
            if best_idx is None:
                issues.append(
                    VerificationIssue(
                        category="numeric_lock",
                        location="cover_letter",
                        detail=(
                            f"Humanizer detached or swapped numeric claim {d_tok!r} "
                            "from its original metric/unit anchor in draft."
                        ),
                        severity="error",
                    )
                )
            else:
                used_polished.add(best_idx)

        # Reject extra unmatched polished numeric occurrences (e.g. reusing "38%" in a fabricated second claim)
        for p_idx, (p_tok, _, _, _) in enumerate(polished_occ):
            if p_idx not in used_polished:
                issues.append(
                    VerificationIssue(
                        category="numeric_lock",
                        location="cover_letter",
                        detail=(
                            f"Humanizer duplicated or reused numeric token {p_tok!r} "
                            "in an additional claim not present in draft."
                        ),
                        severity="error",
                    )
                )

    # Spelled-out small quantity multiset preservation (catches duplicates, alterations, and drops)
    draft_qty_counts = _extract_spelled_qty_counts(draft_all_rendered)
    polished_qty_counts = _extract_spelled_qty_counts(polished_all_rendered)
    for qty, p_cnt in sorted(polished_qty_counts.items()):
        d_cnt = draft_qty_counts.get(qty, 0)
        if p_cnt > d_cnt:
            issues.append(
                VerificationIssue(
                    category="numeric_lock",
                    location="cover_letter",
                    detail=(
                        f"Humanizer introduced or duplicated spelled quantity {qty!r} "
                        f"(draft={d_cnt}, polished={p_cnt})."
                    ),
                    severity="error",
                )
            )
    for qty, d_cnt in sorted(draft_qty_counts.items()):
        p_cnt = polished_qty_counts.get(qty, 0)
        if p_cnt < d_cnt:
            issues.append(
                VerificationIssue(
                    category="numeric_lock",
                    location="cover_letter",
                    detail=(
                        f"Humanizer dropped spelled quantity {qty!r} from draft "
                        f"(draft={d_cnt}, polished={p_cnt})."
                    ),
                    severity="error",
                )
            )

    # 2. Exact occurrence-level magnitude preservation (binding coefficient + scale + exact head unit noun)
    draft_mag_occ = _extract_magnitude_occurrences(draft_all_rendered)
    polished_mag_occ = _extract_magnitude_occurrences(polished_all_rendered)
    used_mag_polished: set[int] = set()
    for d_coeff, d_scale, d_head in draft_mag_occ:
        matched_idx: int | None = None
        for p_idx, (p_coeff, p_scale, p_head) in enumerate(polished_mag_occ):
            if p_idx in used_mag_polished:
                continue
            if p_scale == d_scale and p_coeff == d_coeff and p_head == d_head:
                matched_idx = p_idx
                break
        if matched_idx is None:
            issues.append(
                VerificationIssue(
                    category="numeric_lock",
                    location="cover_letter",
                    detail=(
                        f"Humanizer altered or dropped magnitude claim "
                        f"{' '.join(p for p in (d_coeff, d_scale, d_head) if p)!r} from draft."
                    ),
                    severity="error",
                )
            )
        else:
            used_mag_polished.add(matched_idx)

    for p_idx, (p_coeff, p_scale, p_head) in enumerate(polished_mag_occ):
        if p_idx not in used_mag_polished:
            issues.append(
                VerificationIssue(
                    category="numeric_lock",
                    location="cover_letter",
                    detail=(
                        f"Humanizer introduced or duplicated magnitude claim "
                        f"{' '.join(p for p in (p_coeff, p_scale, p_head) if p)!r} not in draft."
                    ),
                    severity="error",
                )
            )

    # 3. True-gap and unverified posting-skill lock
    allowed_skills = _allowed_skill_keys(dossier)
    unsupported_terms: list[str] = list(match_report.true_gaps)
    if snapshot is not None:
        for skill in snapshot.skills:
            if _canonical_keyword(skill) not in allowed_skills:
                unsupported_terms.append(skill)
    seen_gap_keys: set[str] = set()
    for term in unsupported_terms:
        key = term.strip().casefold()
        if not key or key in seen_gap_keys:
            continue
        seen_gap_keys.add(key)
        if _contains_term(polished_all_rendered, term) and not _contains_term(draft_all_rendered, term):
            issues.append(
                VerificationIssue(
                    category="skill_lock",
                    location="cover_letter",
                    detail=f"Humanizer introduced unsupported skill/gap {term!r} not present in draft.",
                    severity="error",
                )
            )

    # 4. Unknown employer, organization, proper-noun, and technical-tool injection lock
    # Uses Unicode-aware tokenization symmetrically on both draft and polished (preserves Æ, Ø, Å, C++, C#, .NET).
    draft_all_tokens = {
        tok.casefold().strip(".,;:-")
        for tok in _WORD_RE.findall(draft_all_rendered)
        if tok.strip(".,;:-")
    }
    polished_proper_or_tech = _extract_proper_and_tech_tokens(polished_all_rendered)
    for tok in sorted(polished_proper_or_tech - draft_all_tokens):
        issues.append(
            VerificationIssue(
                category="entity_lock",
                location="cover_letter",
                detail=(
                    f"Humanizer introduced proper noun or technical tool {tok!r} "
                    "not present in draft."
                ),
                severity="error",
            )
        )

    # 5. Dossier entity preservation (no dropped or newly injected organizations/institutions/projects)
    entity_names = tuple(
        dict.fromkeys(
            name.strip()
            for name in (
                *(e.organization for e in dossier.experiences),
                *(e.institution for e in dossier.education),
                *(p.name for p in dossier.projects),
            )
            if name and len(name.strip()) >= 3
        )
    )
    for entity in entity_names:
        in_draft = _company_mentioned(entity, draft_body)
        in_polished = _company_mentioned(entity, polished_body)
        if in_polished and not in_draft:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location="cover_letter",
                    detail=f"Humanizer introduced dossier entity {entity!r} not present in draft.",
                    severity="error",
                )
            )
        elif in_draft and not in_polished:
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location="cover_letter",
                    detail=f"Humanizer dropped draft dossier entity {entity!r}.",
                    severity="error",
                )
            )

    # 6. Target company preservation
    if snapshot is not None and snapshot.company.strip():
        draft_full = "\n".join((draft.salutation, draft_body))
        polished_full = "\n".join((polished.salutation, polished_body))
        if _company_mentioned(snapshot.company, draft_full) and not _company_mentioned(snapshot.company, polished_full):
            issues.append(
                VerificationIssue(
                    category="entity_lock",
                    location="cover_letter",
                    detail=f"Humanizer dropped target company {snapshot.company!r} present in draft.",
                    severity="error",
                )
            )

    # 7. Prevent heavy evidence erasure (keep at least 50% of draft content words)
    draft_words = _content_words(draft_body)
    polished_words = _content_words(polished_body)
    if len(draft_words) >= 20:
        recall = len(draft_words & polished_words) / len(draft_words)
        if recall < 0.50:
            issues.append(
                VerificationIssue(
                    category="edit_guard",
                    location="cover_letter",
                    detail=f"Humanizer dropped too much draft substance (content recall={recall:.2f} < 0.50).",
                    severity="error",
                )
            )

    return tuple(issues)


__all__ = ["verify_humanizer_fact_preservation", "verify_tailored_content"]
