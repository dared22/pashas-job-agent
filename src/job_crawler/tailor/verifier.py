"""Deterministic truthfulness, provenance, and anti-slop verification gate."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence

from job_crawler.documents.ats_check import (
    _build_synonym_lookup,
    _canonical_keyword,
    _contains_term,
)
from job_crawler.documents.models import RenderBullet, RenderCVData
from job_crawler.models import (
    MatchReport,
    PostingSnapshot,
    TailoredCoverLetter,
    TailoredCVPlan,
    VerificationCategory,
    VerificationIssue,
    VerificationReport,
    VerificationSeverity,
)
from job_crawler.models.dossier import (
    CandidateDossier,
    ExperienceEntry,
    ProjectEntry,
    VerifiedBullet,
)
from job_crawler.tailor.matching import _format_dates

_NUMERIC_TOKEN_RE = re.compile(
    r"(?<!\w)(?:(?:NOK|EUR|USD|GBP|SEK|DKK|CHF)\s*|[€$£])?\d+(?:[.,]\d+)*"
    r"(?:\s*(?:%|x|×|k|K|M|B|ms|s|GB|TB|MB|KB|kr|NOK|EUR|USD|\+))?(?!\w)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"(?:\.NET|[0-9A-Za-zÀ-ÖØ-öø-ÿ][0-9A-Za-zÀ-ÖØ-öø-ÿ+#.-]*)")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
        "via",
        "using",
        "across",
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
    "underscoring",
    "showcasing",
    "vibrant",
    "meticulously",
    "fostering",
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

_MAGNITUDE_WORD_RE = re.compile(
    r"\b(?:millions?|billions?|thousands?|hundreds of thousands|tens of thousands|million(?:er)?|milliard(?:er)?|tusen(?:er)?)\b",
    re.IGNORECASE,
)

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
        "python",
        "java",
        "javascript",
        "typescript",
        "golang",
        "rust",
        "ruby",
        "scala",
        "swift",
        "kotlin",
        "elixir",
        "perl",
        "php",
        "bash",
        "shell",
        "sql",
        "nosql",
        "html",
        "css",
        "matlab",
        "julia",
        "fortran",
        "haskell",
        "ocaml",
        "clojure",
        "zig",
        "solidity",
        "git",
        "linux",
        "unix",
        "terraform",
        "kubernetes",
        "k8s",
        "docker",
        "ansible",
        "jenkins",
        "kafka",
        "airflow",
        "snowflake",
        "databricks",
        "redshift",
        "bigquery",
        "spark",
        "pyspark",
        "hadoop",
        "react",
        "angular",
        "vue",
        "svelte",
        "nextjs",
        "django",
        "flask",
        "fastapi",
        "pytorch",
        "tensorflow",
        "keras",
        "xgboost",
        "lightgbm",
        "catboost",
        "langchain",
        "llamaindex",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "sklearn",
        "transformers",
        "mongodb",
        "redis",
        "elasticsearch",
        "graphql",
        "grpc",
        "aws",
        "azure",
        "gcp",
        "helm",
        "istio",
        "prometheus",
        "grafana",
        "dbt",
        "looker",
        "tableau",
        "powerbi",
        "supabase",
        "postgres",
        "postgresql",
        "mysql",
        "sqlite",
        "mlflow",
        "kubeflow",
        "ray",
        "dask",
        "polars",
        "triton",
        "onnx",
        "cuda",
        "vllm",
        "huggingface",
        "streamlit",
        "heroku",
        "vercel",
        "cloudflare",
        "pydantic",
        "pytest",
        "vitest",
        "playwright",
        "leaflet",
        "threejs",
        "blender",
        "typst",
        "latex",
        "openai",
        "anthropic",
        "faiss",
        "duckdb",
        "clickhouse",
        "cassandra",
        "neo4j",
        "rabbitmq",
        "celery",
        "nginx",
        "sqlalchemy",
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
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "my",
        "our",
        "your",
        "their",
        "its",
        "his",
        "her",
        "i",
        "we",
        "you",
        "they",
        "he",
        "she",
        "it",
        "there",
        "here",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "why",
        "how",
        "in",
        "at",
        "on",
        "for",
        "from",
        "with",
        "without",
        "before",
        "after",
        "during",
        "while",
        "whereas",
        "since",
        "until",
        "unless",
        "once",
        "by",
        "to",
        "of",
        "over",
        "under",
        "above",
        "below",
        "through",
        "throughout",
        "across",
        "between",
        "among",
        "alongside",
        "outside",
        "inside",
        "beyond",
        "within",
        "around",
        "about",
        "against",
        "toward",
        "towards",
        "near",
        "via",
        "into",
        "onto",
        "upon",
        "despite",
        "besides",
        "plus",
        "per",
        "like",
        "unlike",
        "and",
        "but",
        "or",
        "so",
        "yet",
        "if",
        "as",
        "because",
        "although",
        "though",
        "whether",
        "neither",
        "either",
        "not",
        "no",
        "yes",
        "more",
        "most",
        "some",
        "many",
        "few",
        "several",
        "each",
        "every",
        "both",
        "all",
        "another",
        "other",
        "such",
        "part",
        "half",
        "none",
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "first",
        "second",
        "third",
        "last",
        "next",
        "final",
        "earlier",
        "later",
        "recently",
        "now",
        "then",
        "still",
        "also",
        "too",
        "even",
        "just",
        "only",
        "together",
        "instead",
        "however",
        "meanwhile",
        "moreover",
        "furthermore",
        "additionally",
        "consequently",
        "finally",
        "overall",
        "mostly",
        "primarily",
        "mainly",
        "often",
        "sometimes",
        "always",
        "never",
        "usually",
        "typically",
        "good",
        "strong",
        "clear",
        "plain",
        "real",
        "small",
        "large",
        "new",
        "old",
        "current",
        "recent",
        "past",
        "future",
        "similar",
        "different",
        "direct",
        "solid",
        "practical",
        "technical",
        "applied",
        "offline",
        "online",
        "daily",
        "weekly",
        "monthly",
        "annual",
        "exact",
        "people",
        "team",
        "teams",
        "user",
        "users",
        "client",
        "clients",
        "customer",
        "customers",
        "engineer",
        "engineers",
        "analyst",
        "analysts",
        "student",
        "students",
        "researcher",
        "researchers",
        "colleague",
        "colleagues",
        "mentor",
        "mentors",
        "project",
        "projects",
        "internship",
        "internships",
        "study",
        "studies",
        "course",
        "courses",
        "coursework",
        "thesis",
        "paper",
        "papers",
        "benchmark",
        "benchmarks",
        "dataset",
        "datasets",
        "metric",
        "metrics",
        "score",
        "scores",
        "number",
        "numbers",
        "result",
        "results",
        "model",
        "models",
        "pipeline",
        "pipelines",
        "system",
        "systems",
        "service",
        "services",
        "tool",
        "tools",
        "product",
        "products",
        "platform",
        "platforms",
        "application",
        "applications",
        "app",
        "apps",
        "software",
        "code",
        "work",
        "experience",
        "experiences",
        "background",
        "education",
        "research",
        "search",
        "data",
        "accuracy",
        "precision",
        "recall",
        "latency",
        "throughput",
        "quality",
        "scale",
        "scope",
        "speed",
        "cost",
        "costs",
        "time",
        "value",
        "impact",
        "focus",
        "goal",
        "role",
        "roles",
        "position",
        "positions",
        "job",
        "chance",
        "step",
        "side",
        "way",
        "reason",
        "question",
        "problem",
        "problems",
        "challenge",
        "challenges",
        "task",
        "tasks",
        "decision",
        "decisions",
        "change",
        "changes",
        "failure",
        "failures",
        "error",
        "errors",
        "bug",
        "bugs",
        "issue",
        "issues",
        "feature",
        "features",
        "update",
        "updates",
        "version",
        "versions",
        "run",
        "runs",
        "test",
        "tests",
        "check",
        "checks",
        "review",
        "reviews",
        "plan",
        "plans",
        "draft",
        "idea",
        "ideas",
        "skill",
        "skills",
        "knowledge",
        "practice",
        "habit",
        "habits",
        "mindset",
        "approach",
        "method",
        "methods",
        "technique",
        "techniques",
        "setup",
        "architecture",
        "design",
        "structure",
        "output",
        "outputs",
        "input",
        "inputs",
        "feedback",
        "support",
        "guidance",
        "mentorship",
        "ownership",
        "patience",
        "discipline",
        "interest",
        "given",
        "jeg",
        "vi",
        "du",
        "dere",
        "de",
        "det",
        "den",
        "dette",
        "disse",
        "min",
        "mitt",
        "mine",
        "vår",
        "vårt",
        "våre",
        "deres",
        "forrige",
        "tidligere",
        "etter",
        "før",
        "under",
        "ved",
        "hos",
        "med",
        "på",
        "til",
        "fra",
        "om",
        "som",
        "når",
        "hvis",
        "fordi",
        "samtidig",
        "derfor",
        "her",
        "der",
        "gjennom",
        "utenfor",
        "blant",
        "også",
        "både",
        "hver",
        "alle",
        "flere",
        "mange",
        "noen",
        "andre",
        "slike",
        "første",
        "siste",
        "prosjektet",
        "arbeidet",
        "erfaringen",
        "stillingen",
        "teamet",
        "målet",
        "resultatet",
        "modellen",
        "systemet",
        "løsningen",
        "oppgavene",
        "studiene",
        "bakgrunnen",
    }
)

_NON_ENTITY_STARTER_SUFFIXES = ("ing", "tion", "sion", "ment", "ness", "ity", "ly", "het", "else")

_CLAUSE_BOUNDARY_RE = re.compile(
    r"[,;:]|\b(?:while|when|where|that|which|and|but|or|across|for|with|from|during|since|after|before|on|in|at|into|over|under|to|of|as|by|than|relevant|related|focused|using|deployed|published|accepted|combining|covering|serving|targeting|med|på|til|fra|hos|ved|og|men|som|mens|etter|før)\b",
    re.IGNORECASE,
)

_GENERIC_METRIC_VERBS = frozenset(
    {
        "cut",
        "cuts",
        "cutting",
        "reduced",
        "reduce",
        "reducing",
        "lowered",
        "lower",
        "lowering",
        "trimmed",
        "trim",
        "dropped",
        "drop",
        "improved",
        "improve",
        "improving",
        "increased",
        "increase",
        "increasing",
        "boosted",
        "boost",
        "grew",
        "grow",
        "reached",
        "reach",
        "achieved",
        "achieve",
        "hit",
        "delivered",
        "deliver",
        "built",
        "build",
        "made",
        "make",
        "saved",
        "save",
        "ran",
        "run",
        "running",
        "processed",
        "process",
        "processing",
        "handled",
        "handle",
        "handling",
        "served",
        "serve",
        "serving",
        "evaluated",
        "evaluate",
        "evaluating",
        "checked",
        "check",
        "tested",
        "test",
        "compared",
        "compare",
        "over",
        "under",
        "about",
        "around",
        "nearly",
        "almost",
        "more",
        "than",
        "less",
        "past",
        "also",
        "while",
        "only",
        "reduserte",
        "økte",
        "nådde",
        "bygde",
        "kjørte",
        "behandlet",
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
_CANNED_COVER_LETTER_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pat, re.IGNORECASE))
    for label, pat in (
        (
            "canned opener",
            r"\bi am writing to express my (?:keen |strong |sincere )?interest\b|\bi am (?:thrilled|excited|delighted) to (?:apply|submit my application)\b|\bplease accept this (?:letter|application) as\b|\bwith this letter,?\s+i (?:wish|am writing) to apply\b|\bjeg skriver for å (?:uttrykke min (?:store )?interesse|søke på stillingen)\b",
        ),
        (
            "formulaic bridge",
            r"\bmake(?:s)? me the (?:perfect|ideal) (?:fit|candidate) for this (?:position|role)\b",
        ),
        (
            "generic flattery",
            r"\byour (?:esteemed|prestigious) (?:company|organization)\b|\b(?:is|as) an? industry leader\b",
        ),
        (
            "canned closer",
            r"\boverall,\s+my unique blend\b|\bi believe my unique combination of\b|\bi would be thrilled to bring my passion\b|\bthank you for your time and consideration\b|\btakk for din tid og vurdering\b",
        ),
    )
)
_COMPANY_SUFFIX_RE = re.compile(
    r"(?:,?\s+(?:as|asa|ab|oy|aps|a/s|inc\.?|llc|ltd\.?|limited|corp\.?|corporation|gmbh|bv|s\.a\.?))+\s*$",
    re.IGNORECASE,
)
_SAFE_PROSE_NUMBERS = frozenset({"1", "2", "3"})
_MAX_EM_DASHES, _MIN_VERBATIM_WORDS = 2, 8


def _norm_prose(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).rstrip(".!?;:").casefold()


def _normalize_numeric_token(raw: str) -> str:
    cleaned = re.sub(r"\s+", "", raw.strip()).replace(",", "").replace("×", "x")
    return cleaned.casefold()


def _extract_nums(text: str) -> set[str]:
    return {
        _normalize_numeric_token(m.group(0))
        for m in _NUMERIC_TOKEN_RE.finditer(text)
        if m.group(0).strip()
    }


def _expand_nums(tokens: Iterable[str]) -> set[str]:
    """Expand source numeric tokens with truthful equivalents (dropping '+', exact k/m scaling)."""
    expanded: set[str] = set()
    for raw in tokens:
        if not (tok := raw.strip().casefold()):
            continue
        expanded.add(tok)
        has_plus = tok.endswith("+")
        base = tok[:-1] if has_plus else tok
        if has_plus and base:
            expanded.add(base)
        if base.isdigit() and len(base) <= 18:
            try:
                num = int(base)
            except ValueError:
                continue
            eq = (
                f"{num // 1_000_000}m"
                if (num >= 1_000_000 and num % 1_000_000 == 0)
                else (f"{num // 1_000}k" if (num >= 1_000 and num % 1_000 == 0) else "")
            )
            if eq:
                expanded.update((eq, f"{eq}+") if has_plus else (eq,))
        elif 2 <= len(base) <= 18 and base[-1] in ("k", "m"):
            try:
                scaled = float(base[:-1]) * (1_000 if base[-1] == "k" else 1_000_000)
            except ValueError:
                continue
            if 0 < scaled < 1e18 and scaled.is_integer():
                eq = str(int(scaled))
                expanded.update((eq, f"{eq}+") if has_plus else (eq,))
    return expanded


def _best_match(indices: Sequence[int], score_fn: Callable[[int], int | None]) -> int | None:
    best_idx, best_score = None, -1
    for idx in indices:
        if (sc := score_fn(idx)) is not None and sc > best_score:
            best_idx, best_score = idx, sc
    return best_idx


def _company_mentioned(company: str, text: str) -> bool:
    cleaned = company.strip()
    if not cleaned:
        return True
    core = _COMPANY_SUFFIX_RE.sub("", cleaned).strip()
    cands = (
        [cleaned, core] if len(core) >= 2 and core.casefold() != cleaned.casefold() else [cleaned]
    )
    return any(re.search(rf"(?<!\w){re.escape(c)}(?!\w)", text, re.IGNORECASE) for c in cands)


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
        *dossier.qa_bank.application_preferences().values(),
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


def verify_tailored_content(
    dossier: CandidateDossier,
    plan: TailoredCVPlan,
    cv_data: RenderCVData,
    cover_letter: TailoredCoverLetter | None = None,
    *,
    snapshot: PostingSnapshot | None = None,
    extra_grounding_text: str = "",
) -> VerificationReport:
    """Run deterministic truthfulness, provenance, edit-guard, and anti-slop checks."""
    issues: list[VerificationIssue] = []

    def _add(
        cat: VerificationCategory, loc: str, detail: str, sev: VerificationSeverity = "error"
    ) -> None:
        issues.append(VerificationIssue(category=cat, location=loc, detail=detail, severity=sev))

    def _check_bullets(
        expected: Sequence[VerifiedBullet],
        rendered: Sequence[RenderBullet],
        loc: str,
        kind: str,
        eid: str,
    ) -> None:
        exp_ids, ren_ids = [b.id for b in expected], [b.id for b in rendered]
        exp_set, ren_set = set(exp_ids), set(ren_ids)
        if missing := [bid for bid in exp_ids if bid not in ren_set]:
            _add(
                "structure",
                loc,
                f"{kind} {eid!r} is missing bullet(s) {', '.join(repr(x) for x in missing)}; bullets must never be deleted.",
            )
        if extra := [bid for bid in ren_ids if bid not in exp_set]:
            _add(
                "structure",
                loc,
                f"{kind} {eid!r} contains unexpected bullet(s) {', '.join(repr(x) for x in extra)} not belonging to this dossier entry.",
            )
        if len(ren_ids) != len(ren_set):
            _add("structure", loc, f"{kind} {eid!r} contains duplicate bullet IDs.")
        for b in rendered:
            if not b.text.strip():
                _add(
                    "structure",
                    loc,
                    f"{kind} {eid!r} has blank text for bullet {b.id!r}; bullets must never be deleted or emptied.",
                )

    def _lint(text: str, loc: str, *, bold_lead: bool = False, canned_letter: bool = False) -> None:
        if not text.strip():
            return
        for phrase, pat in phrase_patterns:
            if pat.search(text):
                _add("ai_slop", loc, f"Blocked cliché or banned phrase detected: {phrase!r}.")
        for pattern in _CONTRAST_SLOP_RES:
            if match := pattern.search(text):
                _add("ai_slop", loc, f"AI contrast-slop pattern detected: {match.group(0)!r}.")
                break
        if bold_lead and _BOLD_LEAD_BULLET_RE.search(text):
            _add("ai_slop", loc, "Bold-lead bullet prefix (e.g. '**Impact:**') is disallowed.")
        if canned_letter:
            for label, pat in _CANNED_COVER_LETTER_RES:
                if m := pat.search(text):
                    _add("ai_slop", loc, f"Canned cover-letter {label} detected: {m.group(0)!r}.")
            for label, pattern in _STAGED_APHORISM_RES:
                if match := pattern.search(text):
                    _add(
                        "ai_slop",
                        loc,
                        f"Staged cover-letter {label} detected: {match.group(0)!r}.",
                    )

    bullet_parents: dict[str, tuple[VerifiedBullet, ExperienceEntry | ProjectEntry]] = {
        b.id: (b, entry)
        for entry in (*dossier.experiences, *dossier.projects)
        for b in entry.bullets
    }
    dossier_texts = _iter_dossier_factual_texts(dossier)
    dossier_numbers = _expand_nums(tok for t in dossier_texts if t for tok in _extract_nums(t))
    allowed_skills = _allowed_skill_keys(dossier)
    seen_p: set[str] = set()
    phrase_patterns = tuple(
        (c, re.compile(rf"(?<!\w){re.escape(c).replace(r'\ ', r'\s+')}(?!\w)", re.IGNORECASE))
        for raw in (*_DEFAULT_CLICHES, *dossier.style.banned_phrases)
        if (c := raw.strip()) and (k := c.casefold()) not in seen_p and not seen_p.add(k)
    )

    # 1. Entity & provenance locks
    valid_exp_ids, valid_proj_ids, valid_pub_ids = (
        {e.id for e in dossier.experiences},
        {p.id for p in dossier.projects},
        {p.id for p in dossier.publications},
    )
    for field, ids, valid, label in (
        ("experience_ids", plan.experience_ids, valid_exp_ids, "experience_id"),
        ("project_ids", plan.project_ids, valid_proj_ids, "project_id"),
        ("publication_ids", plan.publication_ids, valid_pub_ids, "publication_id"),
    ):
        for item_id in ids:
            if item_id not in valid:
                _add(
                    "entity_lock",
                    f"plan.{field}[{item_id}]",
                    f"Unknown {label} not present in dossier: {item_id!r}.",
                )

    for attr, label in (("name", "name"), ("email", "email")):
        if getattr(cv_data, attr) != getattr(dossier.identity, attr):
            _add(
                "entity_lock",
                f"cv_data.{attr}",
                f"Rendered CV {label} {getattr(cv_data, attr)!r} does not match dossier identity {getattr(dossier.identity, attr)!r}.",
            )

    valid_exp_pairs, valid_edu_pairs = (
        {(e.organization, e.role) for e in dossier.experiences},
        {(e.institution, e.degree) for e in dossier.education},
    )
    valid_proj_names, valid_pub_titles = (
        {p.name for p in dossier.projects},
        {p.title for p in dossier.publications},
    )
    for loc, ok, msg in (
        *(
            (
                f"cv_data.experiences[{i}]",
                (e.organization, e.role) in valid_exp_pairs,
                f"Experience ({e.role!r} at {e.organization!r}) does not match any verified dossier entry.",
            )
            for i, e in enumerate(cv_data.experiences)
        ),
        *(
            (
                f"cv_data.education[{i}]",
                (ed.institution, ed.degree) in valid_edu_pairs,
                f"Education ({ed.degree!r} at {ed.institution!r}) does not match any verified dossier entry.",
            )
            for i, ed in enumerate(cv_data.education)
        ),
        *(
            (
                f"cv_data.projects[{i}]",
                p.name in valid_proj_names,
                f"Project {p.name!r} does not match any verified dossier entry.",
            )
            for i, p in enumerate(cv_data.projects)
        ),
        *(
            (
                f"cv_data.publications[{i}]",
                pub.title in valid_pub_titles,
                f"Publication {pub.title!r} does not match any verified dossier entry.",
            )
            for i, pub in enumerate(cv_data.publications)
        ),
    ):
        if not ok:
            _add("entity_lock", loc, msg)

    # 1b. Structural preservation locks (experiences + project slots + all bullets)
    unmatched_exps = list(range(len(cv_data.experiences)))
    for exp in dossier.experiences:
        exp_dates, exp_bids = (
            _format_dates(exp.start_date, exp.end_date),
            {b.id for b in exp.bullets},
        )
        best_idx = _best_match(
            unmatched_exps,
            lambda r_idx, e=exp, ed=exp_dates, eb=exp_bids: (
                None
                if (cv_data.experiences[r_idx].organization, cv_data.experiences[r_idx].role)
                != (e.organization, e.role)
                else (
                    100 + ov
                    if (ov := len(eb & {b.id for b in cv_data.experiences[r_idx].bullets}))
                    else 0
                )
                + (10 if cv_data.experiences[r_idx].dates == ed else 0)
                + (1 if cv_data.experiences[r_idx].location == e.location else 0)
            ),
        )
        if best_idx is None:
            _add(
                "structure",
                f"cv_data.experiences[{exp.id}]",
                f"Missing experience {exp.id!r} ({exp.role!r} at {exp.organization!r}) in rendered CV; experiences must never be deleted.",
            )
            continue
        unmatched_exps.remove(best_idx)
        _check_bullets(
            exp.bullets,
            cv_data.experiences[best_idx].bullets,
            f"cv_data.experiences[{exp.id}]",
            "Experience",
            exp.id,
        )

    for r_idx in unmatched_exps:
        rexp = cv_data.experiences[r_idx]
        if (rexp.organization, rexp.role) in valid_exp_pairs:
            _add(
                "structure",
                f"cv_data.experiences[{r_idx}]",
                f"Duplicate rendered experience ({rexp.role!r} at {rexp.organization!r}); expected {len(dossier.experiences)} experience(s), got {len(cv_data.experiences)}.",
            )

    expected_slots = min(dossier.style.project_slots, len(dossier.projects))
    if len(cv_data.projects) != expected_slots:
        _add(
            "structure",
            "cv_data.projects",
            f"Rendered CV has {len(cv_data.projects)} project(s), expected exactly {expected_slots} (style.project_slots={dossier.style.project_slots}, pool_size={len(dossier.projects)}).",
        )

    req_pids = tuple(dict.fromkeys(pid for pid in plan.project_ids if pid in valid_proj_ids))[
        :expected_slots
    ]
    req_pset, unmatched_projs, matched_pids = (
        set(req_pids),
        list(range(len(dossier.projects))),
        set(),
    )
    for r_idx, rp in enumerate(cv_data.projects):
        if rp.name not in valid_proj_names:
            continue
        r_bids = {b.id for b in rp.bullets}
        best_idx = _best_match(
            unmatched_projs,
            lambda p_idx, r=rp, rb=r_bids: (
                None
                if dossier.projects[p_idx].name != r.name
                else (
                    100 + ov
                    if (ov := len({b.id for b in dossier.projects[p_idx].bullets} & rb))
                    else 0
                )
                + (20 if dossier.projects[p_idx].id in req_pset else 0)
                + (10 if r.tagline == dossier.projects[p_idx].tagline else 0)
                + (
                    5
                    if r.dates
                    == _format_dates(
                        dossier.projects[p_idx].start_date, dossier.projects[p_idx].end_date
                    )
                    else 0
                )
            ),
        )
        if best_idx is None:
            _add(
                "structure",
                f"cv_data.projects[{r_idx}]",
                f"Duplicate rendered project {rp.name!r}; each selected project must be unique.",
            )
            continue
        unmatched_projs.remove(best_idx)
        mp = dossier.projects[best_idx]
        matched_pids.add(mp.id)
        _check_bullets(mp.bullets, rp.bullets, f"cv_data.projects[{mp.id}]", "Project", mp.id)

    for req_pid in req_pids:
        if req_pid not in matched_pids:
            _add(
                "structure",
                f"cv_data.projects[{req_pid}]",
                f"Selected project {req_pid!r} from plan.project_ids is missing from rendered CV; rendered projects must include the plan's selected pool projects.",
            )

    # 2. Profile summary & 3. Bullet edits & 4. Skills & 5. Em-dashes
    if plan.profile_summary:
        for tok in sorted(_extract_nums(plan.profile_summary) - dossier_numbers):
            _add(
                "numeric_lock",
                "cv.profile_summary",
                f"Unverified numeric token {tok!r} in profile_summary not found in dossier.",
            )
        _lint(plan.profile_summary, "cv.profile_summary")

    seen_edits: set[str] = set()
    for edit in plan.bullet_edits:
        loc = f"cv.bullet[{edit.bullet_id}]"
        if edit.bullet_id in seen_edits:
            _add("structure", loc, f"Duplicate bullet edit for bullet_id {edit.bullet_id!r}.")
            continue
        seen_edits.add(edit.bullet_id)
        if (pair := bullet_parents.get(edit.bullet_id)) is None:
            _add(
                "entity_lock", loc, f"Bullet edit references unknown bullet_id {edit.bullet_id!r}."
            )
            continue
        src_b, parent = pair
        pparts = (
            (parent.role, parent.organization)
            if isinstance(parent, ExperienceEntry)
            else (parent.name, parent.tagline)
        )
        allowed_nums = _expand_nums(
            tok
            for p in (src_b.text, *src_b.metrics, parent.start_date, parent.end_date, *pparts)
            if p
            for tok in _extract_nums(p)
        )
        for tok in sorted(_extract_nums(edit.text) - allowed_nums):
            _add(
                "numeric_lock",
                loc,
                f"Invented or altered numeric token {tok!r} not present in source bullet {edit.bullet_id!r}.",
            )
        sw, ew = _content_words(src_b.text), _content_words(edit.text)
        if sw and ew:
            ov = len(sw & ew)
            rec, jac = ov / len(sw), ov / len(sw | ew)
            if rec < 0.35 or jac < 0.25:
                _add(
                    "edit_guard",
                    loc,
                    f"Extreme rewrite of source bullet {edit.bullet_id!r} (token recall={rec:.2f}, jaccard={jac:.2f}); keep edits surgical.",
                )
            elif rec < 0.55 or jac < 0.40:
                _add(
                    "edit_guard",
                    loc,
                    f"Heavy rewrite of source bullet {edit.bullet_id!r} (token recall={rec:.2f}, jaccard={jac:.2f}); prefer minimal edits.",
                    "warning",
                )
        _lint(edit.text, loc, bold_lead=True)

    for grp in plan.skill_groups:
        for item in grp.items:
            if _canonical_keyword(item) not in allowed_skills:
                _add(
                    "skill_lock",
                    f"cv.skill_groups[{grp.category}]",
                    f"Skill {item!r} is not present in dossier.all_skills() or dossier.alias_map().",
                )

    cv_em = "\n".join(
        [
            cv_data.profile_summary,
            *(b.text for e in cv_data.experiences for b in e.bullets),
            *(b.text for p in cv_data.projects for b in p.bullets),
        ]
    ).count("\u2014")
    if cv_em > _MAX_EM_DASHES:
        _add("ai_slop", "cv", f"Em-dash overuse in CV ({cv_em} em-dashes; max {_MAX_EM_DASHES}).")

    # 6. Cover letter verification
    if cover_letter is not None and not cover_letter.paragraphs:
        _add(
            "structure",
            "cover_letter",
            "Cover letter must contain at least one non-empty paragraph.",
        )
    elif cover_letter is not None:
        allowed_lnums = set(dossier_numbers) | _SAFE_PROSE_NUMBERS
        if snapshot is not None:
            allowed_lnums.update(
                _expand_nums(
                    tok
                    for st in (
                        snapshot.title,
                        snapshot.company,
                        snapshot.description,
                        snapshot.requirements,
                        snapshot.compensation or "",
                        snapshot.deadline or "",
                    )
                    if st
                    for tok in _extract_nums(st)
                )
            )
        verbatim = [
            (bid, _norm_prose(b.text))
            for bid, (b, _) in bullet_parents.items()
            if len(_WORD_RE.findall(b.text)) >= _MIN_VERBATIM_WORDS
        ]
        flagged_v: set[str] = set()
        for field in ("salutation", "sign_off"):
            location = f"cover_letter.{field}"
            for token in sorted(_extract_nums(getattr(cover_letter, field)) - allowed_lnums):
                _add(
                    "numeric_lock",
                    location,
                    f"Unverified numeric token {token!r} in {location} not found in dossier or posting.",
                )
        for i, para in enumerate(cover_letter.paragraphs):
            loc = f"cover_letter.paragraphs[{i}]"
            for tok in sorted(_extract_nums(para) - allowed_lnums):
                _add(
                    "numeric_lock",
                    loc,
                    f"Unverified numeric token {tok!r} in cover letter not found in dossier or posting.",
                )
            _lint(para, loc, canned_letter=True)
            np = _norm_prose(para)
            for bid, nb in verbatim:
                if bid not in flagged_v and nb and nb in np:
                    flagged_v.add(bid)
                    _add(
                        "structure",
                        loc,
                        f"Cover letter reproduces dossier bullet {bid!r} verbatim; reframe as a narrative proof story (theme -> context -> action -> why it matters) instead of regurgitating the CV.",
                        "warning",
                    )

        full = "\n".join((cover_letter.salutation, *cover_letter.paragraphs, cover_letter.sign_off))
        if (lem := full.count("\u2014")) > _MAX_EM_DASHES:
            _add(
                "ai_slop",
                "cover_letter",
                f"Em-dash overuse in cover letter ({lem} em-dashes; max {_MAX_EM_DASHES}).",
            )
        body = "\n".join(cover_letter.paragraphs)
        if snapshot is not None:
            grounding_corpus = "\n".join(
                (
                    *dossier_texts,
                    snapshot.title,
                    snapshot.company,
                    snapshot.description,
                    snapshot.requirements,
                    extra_grounding_text,
                )
            ).casefold()
            for match in _MAGNITUDE_WORD_RE.finditer(body):
                if match.group(0).casefold() not in grounding_corpus:
                    _add(
                        "numeric_lock",
                        "cover_letter",
                        f"Ungrounded magnitude term {match.group(0)!r} in cover letter "
                        "not present in dossier or posting snapshot.",
                    )
                    break

        name = dossier.identity.name.strip()
        if name and re.search(
            rf"(?<!\w){re.escape(name)}(?!\w)", cover_letter.sign_off, re.IGNORECASE
        ):
            _add(
                "structure",
                "cover_letter.sign_off",
                f"sign_off should contain only the closing phrase, not candidate name "
                f"{dossier.identity.name!r} (printed separately by template).",
                "warning",
            )

        if (
            snapshot is not None
            and snapshot.company.strip()
            and not _company_mentioned(snapshot.company, full)
        ):
            _add(
                "structure",
                "cover_letter",
                f"Cover letter never mentions target company {snapshot.company!r}; Name the employer and explain a specific reason for choosing this work.",
                "warning",
            )
        wc, pc = (
            len(re.findall(r"\b\w+\b", " ".join(cover_letter.paragraphs))),
            len(cover_letter.paragraphs),
        )
        if wc < 120 or wc > 300:
            _add(
                "structure",
                "cover_letter",
                f"Cover letter body word count ({wc}) is outside the recommended 120-300 word range.",
                "warning",
            )
        if pc == 1 and wc >= 120:
            _add(
                "structure",
                "cover_letter",
                "Split the single long paragraph into 3–5 distinct entries in the paragraphs array.",
            )
        elif pc > 6:
            _add(
                "structure",
                "cover_letter",
                f"Cover letter has {pc} paragraph(s); aim for 3-5 focused, scannable paragraphs.",
                "warning",
            )

    return VerificationReport(
        passed=not any(i.severity == "error" for i in issues), issues=tuple(issues)
    )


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
                left_raw = cleaned[left_bound : m.start()]
                right_raw = cleaned[m.end() : right_bound]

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
                body_after_first = cleaned[first_match.end() :]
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
    draft_all_rendered = "\n".join(
        p for p in (draft.salutation, draft_body, draft.sign_off) if p.strip()
    )
    polished_all_rendered = "\n".join(
        p for p in (polished.salutation, polished_body, polished.sign_off) if p.strip()
    )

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
    allowed_from_draft = _expand_nums(draft_nums_all)
    polished_expanded = _expand_nums(polished_nums_all)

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
        if not (_expand_nums((tok,)) & polished_expanded):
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
            d_equivs = _expand_nums((d_tok,))
            best_idx: int | None = None
            best_score = -1
            for p_idx, (p_tok, p_primary, p_neighbors, p_sent) in enumerate(polished_occ):
                if p_idx in used_polished:
                    continue
                if not (d_equivs & _expand_nums((p_tok,))):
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
        if _contains_term(polished_all_rendered, term) and not _contains_term(
            draft_all_rendered, term
        ):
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
        if _company_mentioned(snapshot.company, draft_full) and not _company_mentioned(
            snapshot.company, polished_full
        ):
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
