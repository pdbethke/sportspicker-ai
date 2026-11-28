# SPDX-License-Identifier: Elastic-2.0
"""
The port's messages as JSON, for when the two sides of a run are two Lambda
functions: dataclasses as objects, tuples as lists, money as a string (never
a float), times as ISO with their offset.

A request's bearer token is never written: it goes to the admission function
on its own, once, and never into a run event, a log or a retry.
"""
import dataclasses
import types
import typing
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from .decide import Decision
from .ports import AdmitRequest, AgentSpec, DueRun, RecordedDecision, RunOutcome, SourceSpec
from .seats import Seat
from .usage import CallUsage

KINDS = (AdmitRequest, AgentSpec, DueRun, RecordedDecision, RunOutcome, SourceSpec, Seat, Decision, CallUsage)
NEVER_WRITTEN = {AdmitRequest: {"bearer"}}


def dump(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        skip = NEVER_WRITTEN.get(type(value), set())
        return {f.name: dump(getattr(value, f.name)) for f in dataclasses.fields(value) if f.name not in skip}
    if isinstance(value, (list, tuple)):
        return [dump(v) for v in value]
    if isinstance(value, dict):
        return {k: dump(v) for k, v in value.items()}
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _load(hint, raw):
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        options = [a for a in typing.get_args(hint) if a is not type(None)]
        if raw is None:
            return None
        return _load(options[0], raw)
    if origin is tuple:
        (item, *_) = typing.get_args(hint)
        return tuple(_load(item, r) for r in raw)
    if origin is Literal or hint is Any or origin in (dict, list) or hint in (dict, list):
        return raw
    if dataclasses.is_dataclass(hint):
        return load(hint, raw)
    if hint is Decimal:
        return Decimal(raw)
    if hint is datetime:
        return datetime.fromisoformat(raw)
    if hint is float and isinstance(raw, int) and not isinstance(raw, bool):
        return float(raw)
    return raw


def load(kind: type, raw: dict):
    if kind not in KINDS:
        raise ValueError(f"no wire form for {kind.__name__}")
    if not isinstance(raw, dict):
        raise ValueError(f"{kind.__name__}: expected an object")
    hints = typing.get_type_hints(kind)
    values = {}
    for f in dataclasses.fields(kind):
        if f.name in NEVER_WRITTEN.get(kind, set()):
            values[f.name] = None
            continue
        if f.name not in raw:
            if f.default is not dataclasses.MISSING:
                continue
            raise ValueError(f"{kind.__name__}: {f.name} is missing")
        values[f.name] = _load(hints[f.name], raw[f.name])
    return kind(**values)
