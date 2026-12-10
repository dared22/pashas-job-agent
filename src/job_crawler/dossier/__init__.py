"""Master Candidate Dossier persistence, CV bootstrap, and validation."""

from __future__ import annotations

from job_crawler.dossier.bootstrap import (
    DOSSIER_BOOTSTRAP_SYSTEM_PROMPT,
    MAX_VOICE_SAMPLES,
    bootstrap_dossier_from_cv,
    build_dossier_bootstrap_user_prompt,
)
from job_crawler.dossier.store import DossierError, load_dossier, save_dossier
from job_crawler.dossier.validator import DossierValidationResult, validate_dossier

__all__ = [
    "DOSSIER_BOOTSTRAP_SYSTEM_PROMPT",
    "DossierError",
    "DossierValidationResult",
    "MAX_VOICE_SAMPLES",
    "bootstrap_dossier_from_cv",
    "build_dossier_bootstrap_user_prompt",
    "load_dossier",
    "save_dossier",
    "validate_dossier",
]
