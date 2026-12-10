"""YAML persistence for CandidateDossier using YAML 1.2 safe loading and atomic writes."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from job_crawler._common import atomic_write_text
from job_crawler.config.loader import _YAML12SafeDumper, _YAML12SafeLoader
from job_crawler.models.dossier import CandidateDossier


class DossierError(ValueError):
    """Raised when a dossier YAML file is missing, malformed, or schema-invalid."""


def load_dossier(path: Path | str) -> CandidateDossier:
    """Load and validate a CandidateDossier from a YAML 1.2 file."""
    dossier_path = Path(path)
    try:
        raw = yaml.load(dossier_path.read_text(encoding="utf-8"), Loader=_YAML12SafeLoader)
    except FileNotFoundError as exc:
        raise DossierError(f"dossier.yaml not found at {dossier_path}") from exc
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise DossierError(f"failed to parse dossier.yaml at {dossier_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise DossierError(f"dossier.yaml at {dossier_path} must be a YAML mapping")

    try:
        return CandidateDossier.model_validate(raw)
    except (ValidationError, ValueError, TypeError) as exc:
        raise DossierError(f"invalid dossier.yaml at {dossier_path}: {exc}") from exc


def save_dossier(dossier: CandidateDossier, path: Path | str) -> Path:
    """Atomically serialize a CandidateDossier to a YAML 1.2 file."""
    if not isinstance(dossier, CandidateDossier):
        raise DossierError(f"expected CandidateDossier, got {type(dossier).__name__}")
    dossier_path = Path(path)
    rendered = yaml.dump(
        dossier.model_dump(mode="json", exclude_none=True),
        Dumper=_YAML12SafeDumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    try:
        return atomic_write_text(dossier_path, rendered)
    except OSError as exc:
        raise DossierError(f"failed to save dossier.yaml at {dossier_path}: {exc}") from exc
