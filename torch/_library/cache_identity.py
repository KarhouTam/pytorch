"""Cache-key material for user-registered operators.

``torch.compile``'s caches key on a serialized graph. ``GraphModule.__reduce__``
emits generated source plus an import block, so a custom operator appears only
as ``ns::name.overload``: everything else a user declared about it is invisible.
Two processes that register the same name with a different schema, effect or
backward formula therefore share a cache entry, and the second one silently
gets the first one's compiled result (pytorch/pytorch#187319).

This module produces the missing declarative material and records opaque
registrations whose implementation is traced after the AOT cache key is built.
Tags and fake-produced output metadata are owned by pytorch/pytorch#208819.
"""

from __future__ import annotations

import logging
import os
import weakref
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import torch
from torch._library.simple_registry import singleton as _registry
from torch._library.utils import is_builtin, RegistrationHandle


if TYPE_CHECKING:
    from collections.abc import Callable

log = logging.getLogger(__name__)

_warned: set[tuple[str, str]] = set()


class UnidentifiableRegistration(Exception):
    """A registration can change compiled output but cannot be identified.

    The AOTAutograd cache consumer converts this into
    ``BypassAOTAutogradCache``, so the graph is traced but not cached there.
    """


def _unidentifiable(
    op_name: str, kind: str, message: str
) -> UnidentifiableRegistration:
    if (op_name, kind) not in _warned:
        _warned.add((op_name, kind))
        log.warning("%s", message)
    return UnidentifiableRegistration(message)


def validate_cache_identity(cache_identity: Any) -> None:
    if cache_identity is None:
        return
    if not isinstance(cache_identity, str):
        raise TypeError(
            f"cache_identity must be a str or None, got {type(cache_identity).__name__}"
        )
    if not cache_identity:
        raise ValueError("cache_identity must be a non-empty str")


# Python-only alias analysis has no read-back API on FunctionSchema. The key is
# the exact operator name: the default overload is ``ns::op`` and a named
# overload is ``ns::op.overload``.
_ALIAS_ANALYSIS: dict[str, str] = {}


@dataclass(frozen=True)
class _OpaqueRecord:
    kind: str
    shipped: bool
    identity: str | None
    owner: weakref.ReferenceType[object]


# Exact operator name -> opaque registrations in registration order. The last
# live record of each kind is active. A registration handle removes its own
# record when its Library is destroyed, so an overriding registration that goes
# away reveals the previous one.
_OPAQUE: dict[str, list[_OpaqueRecord]] = {}


def record_alias_analysis(op_name: str, alias_analysis: str) -> None:
    if alias_analysis:
        _ALIAS_ANALYSIS[op_name] = alias_analysis


def _shipped_with_torch(*fns: Any) -> bool:
    """Whether these callables are defined inside the torch package."""
    root = os.path.dirname(os.path.realpath(torch.__file__)) + os.sep
    for fn in fns:
        if fn is None:
            continue
        code = getattr(fn, "__code__", None)
        if code is None:
            return False
        if not os.path.realpath(code.co_filename).startswith(root):
            return False
    return True


def _remove_opaque_record(op_name: str, record: _OpaqueRecord) -> None:
    records = _OPAQUE.get(op_name)
    if records is None:
        return
    records[:] = [candidate for candidate in records if candidate is not record]
    if not records:
        _OPAQUE.pop(op_name, None)
    if not any(candidate.kind == record.kind for candidate in records):
        _warned.discard((op_name, record.kind))


def record_opaque_registration(
    op_name: str,
    *,
    kind: str,
    identity: str | None,
    owner: object,
    source: tuple[Callable[..., Any] | None, ...] = (),
) -> RegistrationHandle:
    """Record an implementation traced after the AOT cache key is built.

    The returned handle must be owned by the ``Library`` that owns the
    registration. Re-registering the same kind through the same owner replaces
    its previous record; destroying an overriding owner reveals the previous
    registration.
    """
    validate_cache_identity(identity)
    records = _OPAQUE.setdefault(op_name, [])
    records[:] = [
        record
        for record in records
        if not (record.kind == kind and record.owner() is owner)
    ]
    record = _OpaqueRecord(
        kind,
        _shipped_with_torch(*source),
        identity,
        weakref.ref(owner),
    )
    records.append(record)
    return RegistrationHandle(lambda: _remove_opaque_record(op_name, record))


def record_autograd(
    op_name: str,
    backward: Callable[..., Any],
    setup_context: Callable[..., Any] | None,
    identity: str | None,
    owner: object,
) -> RegistrationHandle:
    """Record a successfully registered autograd formula."""
    return record_opaque_registration(
        op_name,
        kind="autograd",
        identity=identity,
        owner=owner,
        source=(backward, setup_context),
    )


def _active_opaque_records(op_name: str) -> tuple[_OpaqueRecord, ...]:
    active: dict[str, _OpaqueRecord] = {}
    for record in _OPAQUE.get(op_name, ()):
        active[record.kind] = record
    return tuple(active.values())


def forget(op_names: Any) -> None:
    """Drop declarations owned by the definitions of a destroyed Library."""
    for op_name in op_names:
        _ALIAS_ANALYSIS.pop(op_name, None)


def _user_out_variant(op: torch._ops.OpOverload) -> torch._ops.OpOverload | None:
    from torch._library._out_variant import lookup_manual_out_variant

    return lookup_manual_out_variant(op)


def _effective_out_variant(op: torch._ops.OpOverload) -> torch._ops.OpOverload | None:
    """The out variant Inductor would use."""
    from torch._library._out_variant import (
        _is_functional,
        lookup_manual_out_variant,
        to_out_variant,
    )

    variant = to_out_variant(op) if _is_functional(op._schema) else None
    if variant is None:
        variant = lookup_manual_out_variant(op)
    return variant


def _needs_identity(op: torch._ops.OpOverload) -> bool:
    if not is_builtin(op) or op._defined_in_python:
        return True
    if op._name in _ALIAS_ANALYSIS or _active_opaque_records(op._name):
        return True
    if _user_out_variant(op) is not None:
        return True
    holder = _registry.get(op._name)
    if holder is not None and holder.effect.effect is not None:
        return True
    return holder is not None and holder.symm_mem_args.is_registered()


def op_cache_identity(
    op: torch._ops.OpOverload, *, strict: bool = False
) -> tuple[tuple[str, str], ...] | None:
    """Everything declared about `op` that can change compiled output.

    Returns sorted ``(kind, value)`` pairs with string values only, or ``None``
    when the operator needs no key material of its own. With ``strict=True`` an
    active opaque registration without an identity raises
    `UnidentifiableRegistration`.
    """
    if not _needs_identity(op):
        return None

    entries = [("schema", str(op._schema))]

    alias_analysis = _ALIAS_ANALYSIS.get(op._name)
    if alias_analysis is not None:
        entries.append(("alias_analysis", alias_analysis))

    holder = _registry.get(op._name)
    effect = holder.effect.effect if holder is not None else None
    entries.append(("effect", "none" if effect is None else effect.name))
    if holder is not None and holder.symm_mem_args.is_registered():
        symm_mem_args = holder.symm_mem_args.get()
        entries.append(("symm_mem", ",".join(sorted(symm_mem_args or ()))))

    out_variant = _effective_out_variant(op)
    if out_variant is not None:
        entries.append(("out_variant", str(out_variant._schema)))

    for record in _active_opaque_records(op._name):
        if strict and record.identity is None and not record.shipped:
            if record.kind == "autograd":
                message = (
                    f"{op._name} registers a Python autograd formula; pass "
                    f"cache_identity=... to register_autograd to make graphs using "
                    f"it cacheable"
                )
            elif record.kind == "triton_op":
                message = (
                    f"{op._name} registers a traceable triton_op body; pass "
                    f"cache_identity=... to triton_op to make graphs using it "
                    f"cacheable"
                )
            else:
                message = (
                    f"{op._name} registers an opaque {record.kind} registration; "
                    f"pass cache_identity=... to make graphs using it cacheable"
                )
            raise _unidentifiable(op._name, record.kind, message)
        if record.identity is not None:
            entries.append((record.kind, record.identity))

    return tuple(sorted(entries))
