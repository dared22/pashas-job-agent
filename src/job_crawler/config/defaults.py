"""Legacy OpenClaw defaults and starter source configurations."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from job_crawler.models.profile import (
    CandidateInfo, CandidateProfile, CoverageConfig, CrossBonus, DeliveryConfig,
    EmployerTarget, GeographyConfig, HardGatesConfig, LimitsConfig, SkillSignal, TrackConfig,
)
from job_crawler.models.source import (
    ATSBoardsConfig, BindeleddetSourceConfig, BoardTarget, BraveSearchConfig,
    FinnSourceConfig, LinkedInStagingConfig, SourcesConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_default_employer_targets(path: Path | None = None) -> list[EmployerTarget]:
    src = path or (REPO_ROOT / "employer_targets.json" if (REPO_ROOT / "employer_targets.json").exists() else resources.files("job_crawler.config.data").joinpath("employer_targets.json"))
    raw = json.loads(src.read_text(encoding="utf-8"))
    return [EmployerTarget.model_validate(item) for item in (raw.get("employers", []) if isinstance(raw, dict) else [])]


def legacy_default_profile(employer_targets_path: Path | None = None) -> CandidateProfile:
    return CandidateProfile(
        version=1,
        candidate=CandidateInfo(
            summary="MSc AI & ML candidate targeting early-career research, engineering, quant ML, and selective data science roles in Europe.",
            graduation_year=2027, languages=("English", "Norwegian"), work_authorization=("EU/EEA",), relocation=True,
        ),
        tracks=(
            TrackConfig(
                id="ai_research", name="AI research", icon="🔬", base_points=27,
                description="ML/AI research engineering, applied science, and time-series / scientific ML",
                title_keywords=("research engineer", "research scientist", "research software", "applied scientist"),
                body_keywords=("research engineer", "research scientist", "research software", "applied scientist", "scientific machine learning", "time series", "time-series", "forecasting", "state space", "state-space", "sequential model", "neural sde", "stochastic", "probabilistic forecasting", "spatiotemporal", "signal processing"),
                search_queries=("research engineer intern", "applied scientist graduate", "time series forecasting machine learning"),
            ),
            TrackConfig(
                id="ai_engineering", name="AI engineering", icon="🤖", base_points=24,
                description="Machine learning engineering, foundation models, and production AI systems",
                title_keywords=("ai engineer", "machine learning engineer", "ml engineer", "llm engineer"),
                body_keywords=("machine learning", "deep learning", "pytorch", "transformer", "llm", "foundation model", "artificial intelligence"),
                search_queries=("machine learning engineer intern", "AI engineer graduate", "LLM engineer junior"),
            ),
            TrackConfig(
                id="quant_ml", name="quant + ML", icon="📈", base_points=27,
                description="Quantitative research, systematic trading, and ML in finance",
                title_keywords=("quantitative researcher", "quant developer", "quantitative analyst"),
                body_keywords=("quantitative", "quant developer", "systematic trading", "trading research", "market making", "asset management", "hedge fund", "pricing model"),
                search_queries=("quantitative researcher intern", "quant developer graduate", "machine learning trading junior"),
            ),
            TrackConfig(
                id="data_science", name="data science", icon="📊", base_points=24, require_priority_employer=True,
                description="Selective statistical, experimentation, and ML data science roles at priority employers",
                title_keywords=("data scientist", "data science", "decision scientist", "product scientist"),
                body_keywords=("experimentation", "causal inference", "a/b test", "statistical model", "data science"),
                search_queries=("data scientist intern", "data science graduate", "decision scientist junior"),
            ),
        ),
        skill_signals=(
            SkillSignal(label="time series", points=10, terms=("time series", "time-series", "forecasting", "state space", "state-space", "sequential model", "neural sde", "stochastic", "probabilistic forecasting", "spatiotemporal", "anomaly detection", "signal processing")),
            SkillSignal(label="PyTorch", terms=("pytorch",), points=5),
            SkillSignal(label="foundation models", terms=("transformer", "hugging face", "foundation model", " llm"), points=5),
            SkillSignal(label="GPU/distributed", terms=("cuda", " gpu", "distributed training", "training infrastructure"), points=4),
            SkillSignal(label="Python", terms=("python",), points=3),
            SkillSignal(label="statistical/ML work", points=6, only_tracks=("data_science",), terms=("experimentation", "causal inference", "a/b test", "statistical model", "machine learning", "optimization", "forecasting")),
        ),
        cross_bonuses=(CrossBonus(
            label="ML∩quant", points=10, flag_name="ml_quant",
            group_a_terms=("quantitative", "trading", "finance", "asset management", "pricing", "market making"),
            group_b_terms=("machine learning", "deep learning", "pytorch", "transformer", " llm", "artificial intelligence"),
        ),),
        geography=GeographyConfig(primary_countries=("NO", "IE", "NL", "CH"), secondary_countries=("UK",), preferred_cities=("oslo", "amsterdam", "zurich", "zürich", "dublin"), remote_ok=True),
        seniority_targets=("internship", "graduate", "junior"), hard_gates=HardGatesConfig(),
        priority_employers=tuple(load_default_employer_targets(employer_targets_path)), limits=LimitsConfig(),
        coverage=CoverageConfig(mode="error", minimum_per_country={"NO": 2, "NL": 2, "CH": 2, "IE": 2, "UK": 1}),
        delivery=DeliveryConfig(default_channel="telegram"),
    )


def default_sources_config() -> SourcesConfig:
    return SourcesConfig(
        version=1,
        bindeleddet=BindeleddetSourceConfig(enabled=True, country="NO"),
        finn=FinnSourceConfig(enabled=True, country="NO"),
        greenhouse=ATSBoardsConfig(enabled=True, boards=(
            BoardTarget(slug="optiverus", company="Optiver", default_country="NL"),
            BoardTarget(slug="anthropic", company="Anthropic", default_country="UK"),
            BoardTarget(slug="stripe", company="Stripe", default_country="IE"),
        )),
        lever=ATSBoardsConfig(enabled=True, boards=(BoardTarget(slug="apolloresearch", company="Apollo Research", default_country="UK"),)),
        brave_search=BraveSearchConfig(enabled=True, max_queries_per_run=12, max_results_per_query=10),
        linkedin_staging=LinkedInStagingConfig(enabled=False, path="state/linkedin_candidates.json", max_age_hours=24),
    )
