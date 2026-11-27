"""Standard JSON envelope and structured diagnostics for Lepa CLI and API."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Diagnostic:
    """Structured diagnostic message matching VSE/Lepa contract."""

    code: str
    path: str
    message: str
    expected: str
    got: str
    fix: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def make_response(
    ok: bool,
    data: Any = None,
    diagnostics: list[Diagnostic | dict[str, Any]] | None = None,
    cost: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the standard {ok, data, diagnostics, cost} JSON envelope."""
    diags = [d.to_dict() if isinstance(d, Diagnostic) else dict(d) for d in (diagnostics or [])]
    return {
        "ok": bool(ok),
        "data": data,
        "diagnostics": diags,
        "cost": dict(cost) if cost is not None else {},
    }
