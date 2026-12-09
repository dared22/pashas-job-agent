"""Validated YAML loading and atomic saving for profile.yaml and sources.yaml."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from job_crawler._common import atomic_write_text
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import SourcesConfig

T = TypeVar("T", bound=BaseModel)


class ConfigError(ValueError):
    """Raised when a YAML configuration file is missing, malformed, or invalid."""


_YAML12_NULL_RE = re.compile(r"^(?:~|null|Null|NULL|)$")
_YAML12_BOOL_RE = re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")
_YAML12_INT_RE = re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$")
_YAML12_FLOAT_RE = re.compile(
    r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
)
_FLOAT_SPECIALS = {".nan": math.nan, ".inf": math.inf, "+.inf": math.inf, "-.inf": -math.inf}


def _ctor_err(msg: str, node: yaml.Node, ctx: str | None = None, mark: Any = None) -> yaml.constructor.ConstructorError:
    return yaml.constructor.ConstructorError(ctx, mark, msg, node.start_mark)


class _YAML12SafeLoader(yaml.SafeLoader):
    """SafeLoader implementing YAML 1.2.2 Core Schema scalar resolution and tags."""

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
                raise _ctor_err("found unhashable key", kn, "while constructing a mapping", node.start_mark) from exc
            if key in out:
                raise _ctor_err("found duplicate key", kn, "while constructing a mapping", node.start_mark)
            out[key] = self.construct_object(vn, deep=deep)
        return out

    def compose_scalar_node(self, anchor: str | None) -> yaml.ScalarNode:
        ev = self.get_event()
        tag = self.DEFAULT_SCALAR_TAG if ev.tag == "!" else (self.resolve(yaml.ScalarNode, ev.value, ev.implicit) if ev.tag is None else ev.tag)
        node = yaml.ScalarNode(tag, ev.value, ev.start_mark, ev.end_mark, style=ev.style)
        if anchor is not None:
            self.anchors[anchor] = node
        return node

    def construct_yaml_null(self, node: yaml.ScalarNode) -> None:
        self._checked(node, _YAML12_NULL_RE, "null")
        return None

    def construct_yaml_bool(self, node: yaml.ScalarNode) -> bool:
        return self._checked(node, _YAML12_BOOL_RE, "boolean").lower() == "true"

    def construct_yaml_int(self, node: yaml.ScalarNode) -> int:
        val = self._checked(node, _YAML12_INT_RE, "integer")
        try:
            return int(val, 0) if val.startswith(("0o", "0x")) else int(val, 10)
        except ValueError as exc:
            raise _ctor_err(f"invalid YAML 1.2 integer value: {exc}", node) from exc

    def construct_yaml_float(self, node: yaml.ScalarNode) -> float:
        val = self._checked(node, _YAML12_FLOAT_RE, "float")
        if (low := val.lower()) in _FLOAT_SPECIALS:
            return _FLOAT_SPECIALS[low]
        try:
            return float(val)
        except ValueError as exc:
            raise _ctor_err(f"invalid YAML 1.2 float value: {exc}", node) from exc


class _YAML12SafeDumper(yaml.SafeDumper):
    """SafeDumper matching _YAML12SafeLoader implicit scalar resolvers."""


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
        ("tag:yaml.org,2002:null", _YAML12_NULL_RE, ["~", "n", "N", ""]),
        ("tag:yaml.org,2002:bool", _YAML12_BOOL_RE, list("tTfF")),
        ("tag:yaml.org,2002:int", _YAML12_INT_RE, list("-+0123456789")),
        ("tag:yaml.org,2002:float", _YAML12_FLOAT_RE, list("-+.0123456789")),
    ):
        _cls.add_implicit_resolver(_tag, _re, _first)


def _load_model(path: Path, label: str, model_cls: type[T]) -> T:
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_YAML12SafeLoader)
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


def _save_model(model: BaseModel, path: Path) -> Path:
    return atomic_write_text(
        path, yaml.dump(model.model_dump(mode="json", exclude_none=True), Dumper=_YAML12SafeDumper, sort_keys=False, allow_unicode=True, default_flow_style=False)
    )


def load_profile(path: Path) -> CandidateProfile: return _load_model(path, "profile.yaml", CandidateProfile)
def save_profile(profile: CandidateProfile, path: Path) -> Path: return _save_model(profile, path)
def load_sources(path: Path) -> SourcesConfig: return _load_model(path, "sources.yaml", SourcesConfig)
def save_sources(sources: SourcesConfig, path: Path) -> Path: return _save_model(sources, path)
