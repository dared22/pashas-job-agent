"""YAML 1.2.2 Core Schema I/O, profile/sources persistence, and starter default configurations."""

from __future__ import annotations

import json
import math
import re
from importlib import resources
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from job_crawler._common import atomic_write_text
from job_crawler.models.config import CandidateProfile, EmployerTarget, SourcesConfig

T = TypeVar("T", bound=BaseModel)
REPO_ROOT = Path(__file__).resolve().parents[3]
_NULL_RE = re.compile(r"^(?:~|null|Null|NULL|)$")
_BOOL_RE = re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")
_INT_RE = re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$")
_FLOAT_RE = re.compile(
    r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
)
_FLOAT_SPECIALS = {".nan": math.nan, ".inf": math.inf, "+.inf": math.inf, "-.inf": -math.inf}


class ConfigError(ValueError):
    pass


def _ctor_err(
    msg: str, node: yaml.Node, ctx: str | None = None, mark: Any = None
) -> yaml.constructor.ConstructorError:
    return yaml.constructor.ConstructorError(ctx, mark, msg, node.start_mark)


class _YAML12SafeLoader(yaml.SafeLoader):
    def construct_scalar(self, node: yaml.Node) -> Any:
        return yaml.constructor.BaseConstructor.construct_scalar(self, node)

    def _checked(self, node: yaml.ScalarNode, regex: re.Pattern[str], kind: str) -> str:
        val = self.construct_scalar(node).strip()
        if not regex.match(val):
            raise _ctor_err(f"invalid YAML 1.2 {kind} value: {val!r}", node)
        return val

    def construct_mapping(self, node: yaml.Node, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            raise _ctor_err(f"expected a mapping node, but found {node.id}", node)
        out: dict[Any, Any] = {}
        for kn, vn in node.value:
            key = self.construct_object(kn, deep=deep)
            try:
                hash(key)
            except TypeError as exc:
                raise _ctor_err(
                    "found unhashable key", kn, "while constructing a mapping", node.start_mark
                ) from exc
            if key in out:
                raise _ctor_err(
                    "found duplicate key", kn, "while constructing a mapping", node.start_mark
                )
            out[key] = self.construct_object(vn, deep=deep)
        return out

    def compose_scalar_node(self, anchor: str | None) -> yaml.ScalarNode:
        ev = self.get_event()
        tag = (
            self.DEFAULT_SCALAR_TAG
            if ev.tag == "!"
            else (
                self.resolve(yaml.ScalarNode, ev.value, ev.implicit) if ev.tag is None else ev.tag
            )
        )
        node = yaml.ScalarNode(tag, ev.value, ev.start_mark, ev.end_mark, style=ev.style)
        if anchor is not None:
            self.anchors[anchor] = node
        return node

    def construct_yaml_null(self, node: yaml.ScalarNode) -> None:
        self._checked(node, _NULL_RE, "null")
        return None

    def construct_yaml_bool(self, node: yaml.ScalarNode) -> bool:
        return self._checked(node, _BOOL_RE, "boolean").lower() == "true"

    def construct_yaml_int(self, node: yaml.ScalarNode) -> int:
        val = self._checked(node, _INT_RE, "integer")
        try:
            return int(val, 0) if val.startswith(("0o", "0x")) else int(val, 10)
        except ValueError as exc:
            raise _ctor_err(f"invalid YAML 1.2 integer value: {exc}", node) from exc

    def construct_yaml_float(self, node: yaml.ScalarNode) -> float:
        val = self._checked(node, _FLOAT_RE, "float")
        if (low := val.lower()) in _FLOAT_SPECIALS:
            return _FLOAT_SPECIALS[low]
        try:
            return float(val)
        except ValueError as exc:
            raise _ctor_err(f"invalid YAML 1.2 float value: {exc}", node) from exc


class _YAML12SafeDumper(yaml.SafeDumper):
    pass


_YAML12SafeLoader.yaml_constructors = {
    "tag:yaml.org,2002:null": _YAML12SafeLoader.construct_yaml_null,
    "tag:yaml.org,2002:bool": _YAML12SafeLoader.construct_yaml_bool,
    "tag:yaml.org,2002:int": _YAML12SafeLoader.construct_yaml_int,
    "tag:yaml.org,2002:float": _YAML12SafeLoader.construct_yaml_float,
    "tag:yaml.org,2002:str": yaml.SafeLoader.construct_yaml_str,
    "tag:yaml.org,2002:seq": yaml.SafeLoader.construct_yaml_seq,
    "tag:yaml.org,2002:map": yaml.SafeLoader.construct_yaml_map,
    None: yaml.SafeLoader.construct_undefined,
}
_YAML12SafeLoader.yaml_multi_constructors = {}
for _cls in (_YAML12SafeLoader, _YAML12SafeDumper):
    _cls.yaml_implicit_resolvers = {}
    for _tag, _re, _first in (
        ("tag:yaml.org,2002:null", _NULL_RE, ["~", "n", "N", ""]),
        ("tag:yaml.org,2002:bool", _BOOL_RE, list("tTfF")),
        ("tag:yaml.org,2002:int", _INT_RE, list("-+0123456789")),
        ("tag:yaml.org,2002:float", _FLOAT_RE, list("-+.0123456789")),
    ):
        _cls.add_implicit_resolver(_tag, _re, _first)


def load_yaml(text: str) -> Any:
    return yaml.load(text, Loader=_YAML12SafeLoader)


def dump_yaml(data: Any) -> str:
    return yaml.dump(
        data,
        Dumper=_YAML12SafeDumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )


def save_yaml(data: Any, path: Path) -> Path:
    return atomic_write_text(path, dump_yaml(data))


def _load_model(path: Path, label: str, model_cls: type[T]) -> T:
    try:
        raw = load_yaml(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"{label} not found at {path}") from exc
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"failed to parse {label} at {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{label} at {path} must be a YAML mapping")
    try:
        return model_cls.model_validate(raw)
    except Exception as exc:
        raise ConfigError(f"invalid {label} at {path}: {exc}") from exc


def load_profile(path: Path) -> CandidateProfile:
    return _load_model(path, "profile.yaml", CandidateProfile)


def save_profile(profile: CandidateProfile, path: Path) -> Path:
    return save_yaml(profile.model_dump(mode="json", exclude_none=True), path)


def load_sources(path: Path) -> SourcesConfig:
    return _load_model(path, "sources.yaml", SourcesConfig)


def save_sources(sources: SourcesConfig, path: Path) -> Path:
    return save_yaml(sources.model_dump(mode="json", exclude_none=True), path)


def _defaults_doc() -> dict[str, Any]:
    return load_yaml(
        resources.files("job_crawler.config.data")
        .joinpath("defaults.yaml")
        .read_text(encoding="utf-8")
    )


def load_default_employer_targets(path: Path | None = None) -> list[EmployerTarget]:
    src = path or (
        REPO_ROOT / "employer_targets.json"
        if (REPO_ROOT / "employer_targets.json").exists()
        else resources.files("job_crawler.config.data").joinpath("employer_targets.json")
    )
    raw = json.loads(src.read_text(encoding="utf-8"))
    return [
        EmployerTarget.model_validate(item)
        for item in (raw.get("employers", []) if isinstance(raw, dict) else [])
    ]


def legacy_default_profile(employer_targets_path: Path | None = None) -> CandidateProfile:
    raw = dict(_defaults_doc()["profile"])
    raw["priority_employers"] = [
        e.model_dump() for e in load_default_employer_targets(employer_targets_path)
    ]
    return CandidateProfile.model_validate(raw)


def default_sources_config() -> SourcesConfig:
    return SourcesConfig.model_validate(_defaults_doc()["sources"])
