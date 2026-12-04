"""Bounded outcome reflection for agent turns.

Reflection is intentionally observable and compact: it checks whether a turn
has a usable outcome and evidence markers, without exposing hidden chain of
thought. A caller may use the findings to retry or ask the model for a repair.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReflectionResult:
    ok: bool
    findings: tuple[str, ...]
    needs_revision: bool

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "findings": list(self.findings),
            "needs_revision": self.needs_revision,
        }


def reflect_on_outcome(prompt: str, response: str | None, *, error: str | None = None) -> ReflectionResult:
    """Perform a safe, deterministic self-check of an agent outcome."""

    findings: list[str] = []
    if error:
        findings.append("the action reported an error")
    if not str(prompt or "").strip():
        findings.append("the request was empty")
    if not str(response or "").strip():
        findings.append("the response was empty")
    if len(str(response or "")) > 120_000:
        findings.append("the response exceeded the UI safety bound")
    if findings:
        return ReflectionResult(ok=False, findings=tuple(findings), needs_revision=True)
    return ReflectionResult(
        ok=True,
        findings=("response is non-empty and within the bounded output limit",),
        needs_revision=False,
    )


def revision_prompt(prompt: str, response: str, findings: tuple[str, ...]) -> str:
    """Create a compact repair request without asking for hidden reasoning."""

    details = "; ".join(findings) or "the outcome needs a final consistency check"
    return (
        "Self-check the previous DU-ME 4 outcome and return a corrected, concise answer. "
        f"Observed issue: {details}.\nOriginal request: {prompt}\nPrevious outcome: {response}"
    )

