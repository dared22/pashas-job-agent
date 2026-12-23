"""CV text extraction, pre-LLM privacy disclosure, and onboarding wizard."""

from __future__ import annotations

from job_crawler.onboarding.cv_extract import (
    DEFAULT_MAX_CV_BYTES,
    SUPPORTED_CV_EXTENSIONS,
    CVExtractionError,
    ExtractedCV,
    extract_cv,
    extract_cv_text,
)
from job_crawler.onboarding.prompts import (
    CV_ANALYSIS_SYSTEM_PROMPT,
    MAX_CV_PROMPT_CHARS,
    build_cv_analysis_user_prompt,
    prepare_cv_text_for_llm,
)
from job_crawler.onboarding.wizard import (
    DEFAULT_PRIMARY_COUNTRIES,
    DEFAULT_SECONDARY_COUNTRIES,
    DEFAULT_SENIORITY_TARGETS,
    DisclosureDeclinedError,
    OnboardingCancelledError,
    OnboardingCVAnalysis,
    OnboardingError,
    OnboardingResult,
    OnboardingSuggestedTrack,
    PrivacyDisclosure,
    build_privacy_disclosure,
    display_privacy_disclosure,
    format_privacy_disclosure,
    run_onboarding_wizard,
)

__all__ = [
    "CVExtractionError",
    "CV_ANALYSIS_SYSTEM_PROMPT",
    "DEFAULT_MAX_CV_BYTES",
    "DEFAULT_PRIMARY_COUNTRIES",
    "DEFAULT_SECONDARY_COUNTRIES",
    "DEFAULT_SENIORITY_TARGETS",
    "DisclosureDeclinedError",
    "ExtractedCV",
    "MAX_CV_PROMPT_CHARS",
    "OnboardingCVAnalysis",
    "OnboardingCancelledError",
    "OnboardingError",
    "OnboardingResult",
    "OnboardingSuggestedTrack",
    "PrivacyDisclosure",
    "SUPPORTED_CV_EXTENSIONS",
    "build_cv_analysis_user_prompt",
    "build_privacy_disclosure",
    "display_privacy_disclosure",
    "extract_cv",
    "extract_cv_text",
    "format_privacy_disclosure",
    "prepare_cv_text_for_llm",
    "run_onboarding_wizard",
]
