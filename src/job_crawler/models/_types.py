"""Shared frozen Pydantic base models, country normalization, and reusable Annotated validators."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer

VALID_COUNTRY_CODES: frozenset[str] = frozenset(
    "AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR "
    "BS BT BV BW BY BZ CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE DJ DK DM DO DZ "
    "EC EE EG EH ER ES ET EU FI FJ FK FM FO FR GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU "
    "GW GY HK HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP KE KG KH KI KM KN KP KR KW "
    "KY KZ LA LB LC LI LK LR LS LT LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU "
    "MV MW MX MY MZ NA NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR PS PT PW "
    "PY QA RE RO RS RU RW SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ TC TD TF "
    "TG TH TJ TK TL TM TN TO TR TT TV TW TZ UA UG UK UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT "
    "ZA ZM ZW".split()
)
SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True)


_FrozenModel = FrozenModel


class StrictFrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StrictArbitraryModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)


def normalize_country_code(value: str, *, strict: bool = False) -> str:
    trimmed = value.strip()
    if len(trimmed) != 2 or not trimmed.isascii() or not trimmed.isalpha():
        raise ValueError(f"invalid ISO alpha-2 country code: {value!r}")
    code = "UK" if trimmed.upper() == "GB" else trimmed.upper()
    if strict and code not in VALID_COUNTRY_CODES:
        raise ValueError(f"invalid ISO alpha-2 country code: {value!r}")
    return code


def normalize_country_tuple(
    values: tuple[str, ...] | list[str], *, strict: bool = True
) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(c for raw in values if (c := normalize_country_code(raw, strict=strict)))
    )


def _clean_str(
    value: Any, *, req: bool = False, allow_int: bool = False, allow_float: bool = False
) -> str:
    if value is None:
        if req:
            raise ValueError("expected non-empty string, got NoneType")
        return ""
    if isinstance(value, bool):
        raise ValueError("expected string, got bool")
    if allow_int and isinstance(value, int):
        return str(value)
    if allow_float and isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("numeric value must be finite")
        return str(value)
    if not isinstance(value, str):
        raise ValueError(f"expected string, got {type(value).__name__}")
    cleaned = value.strip()
    if req and not cleaned:
        raise ValueError("value must be a non-empty string")
    return cleaned


def _no_bool(value: Any, *, require_int: bool = False) -> Any:
    if isinstance(value, bool) or (require_int and not isinstance(value, int)):
        raise ValueError(
            f"expected {'integer' if require_int else 'number'}, got {type(value).__name__}"
        )
    return value


def _finite_float(value: Any, *, opt: bool = False, strict_type: bool = False) -> Any:
    if opt and value is None:
        return None
    if isinstance(value, bool) or (strict_type and not isinstance(value, (int, float))):
        raise ValueError(f"expected finite number, got {type(value).__name__}")
    res = float(value)
    if not math.isfinite(res):
        raise ValueError("numeric field must be finite")
    return res


def _slug(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"id must be a string, got {type(value).__name__}")
    slug = _SLUG_RE.sub("_", value.strip().lower()).strip("_-")
    if not slug or not any(ch.isalnum() for ch in slug):
        raise ValueError("id must be a non-empty slug")
    return slug


def _job_id(value: str) -> str:
    if not SAFE_JOB_ID_RE.fullmatch(cleaned := value.strip()):
        raise ValueError(f"invalid filesystem-safe job_id: {value!r}")
    return cleaned


def _str_tuple(value: Any, *, dedupe: bool = True) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("expected a sequence of strings")
    cleaned = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"expected string item, got {type(item).__name__}")
        if s := item.strip():
            cleaned.append(s)
    return tuple(dict.fromkeys(cleaned)) if dedupe else tuple(cleaned)


def _opt_true_bool(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, bool):
        raise ValueError(f"expected boolean, got {type(value).__name__}")
    return value


def validate_str_mapping(
    value: Any, *, field_name: str, as_tuples: bool = False
) -> MappingProxyType[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    out: dict[str, Any] = {}
    for k, v in value.items():
        if not isinstance(k, str) or not (key := k.strip()):
            raise ValueError(f"{field_name} keys must be non-empty strings")
        if key in out:
            raise ValueError(f"duplicate {field_name} key after trimming: {key!r}")
        out[key] = _str_tuple(v) if as_tuples else _clean_str(v)
    return MappingProxyType(out)


def none_to_empty(value: Any) -> Any:
    return () if value is None else value


CountryCode = Annotated[str, AfterValidator(lambda v: normalize_country_code(v, strict=True))]
BlankableCountryCode = Annotated[
    str | None,
    AfterValidator(
        lambda v: None if v is None or not v.strip() else normalize_country_code(v, strict=True)
    ),
]
CountryTuple = Annotated[
    tuple[str, ...], AfterValidator(lambda v: normalize_country_tuple(v, strict=True))
]
ProbFloat = Annotated[float, Field(ge=0.0, le=1.0), AfterValidator(_finite_float)]
ThresholdFloat = Annotated[float, Field(ge=0.5, le=1.0), AfterValidator(_finite_float)]
FitScoreFloat = Annotated[float, Field(ge=1.0, le=5.0), AfterValidator(_finite_float)]
OptStr = Annotated[str, BeforeValidator(_clean_str)]
OptDateStr = Annotated[str, BeforeValidator(lambda v: _clean_str(v, allow_int=True))]
OptScalarStr = Annotated[
    str, BeforeValidator(lambda v: _clean_str(v, allow_int=True, allow_float=True))
]
ReqStr = Annotated[str, BeforeValidator(lambda v: _clean_str(v, req=True))]
SlugId = Annotated[str, BeforeValidator(_slug)]
JobId = Annotated[str, AfterValidator(_job_id)]
CleanStrTuple = Annotated[tuple[str, ...], BeforeValidator(lambda v: _str_tuple(v, dedupe=True))]
ParagraphTuple = Annotated[tuple[str, ...], BeforeValidator(lambda v: _str_tuple(v, dedupe=False))]
StrictPosInt = Annotated[int, BeforeValidator(lambda v: _no_bool(v, require_int=True)), Field(ge=1)]
ConfidenceInt = Annotated[
    int, BeforeValidator(lambda v: _no_bool(v, require_int=True)), Field(ge=0, le=100)
]
ScorePercentFloat = Annotated[
    float, BeforeValidator(lambda v: _finite_float(v, strict_type=True)), Field(ge=0.0, le=100.0)
]
RubricScoreFloat = Annotated[
    float, BeforeValidator(lambda v: _finite_float(v, strict_type=True)), Field(ge=0.0, le=10.0)
]
OptInt = Annotated[int | None, BeforeValidator(_no_bool)]
OptFiniteFloat = Annotated[
    float | None, BeforeValidator(_no_bool), AfterValidator(lambda v: _finite_float(v, opt=True))
]
OptTrueBool = Annotated[bool, BeforeValidator(_opt_true_bool)]
StrMap = Annotated[
    MappingProxyType[str, str],
    BeforeValidator(lambda v: validate_str_mapping(v, field_name="mapping")),
    PlainSerializer(dict),
]
AliasMap = Annotated[
    MappingProxyType[str, tuple[str, ...]],
    BeforeValidator(lambda v: validate_str_mapping(v, field_name="skill_aliases", as_tuples=True)),
    PlainSerializer(lambda v: {k: list(xs) for k, xs in v.items()}),
]
