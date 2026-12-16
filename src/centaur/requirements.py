"""The authoritative requirements of a task: a description plus ordered, typed AC.

A task's requirements (the change description and its acceptance criteria) are a durable,
authoritative fact stored in state.db's ``requirements`` table (keyed by ``task_id``). They are
written at the creation point — ``centaur_manifest_create`` — amended only by
``centaur_manifest_update``, and READ by plan, implement and verify as the single rubric; nothing
re-derives them. This module is the counterpart
of the plan module: the shared types plus pure rendering, with no I/O (and no import of the state /
plan modules, so it can be shared without cycles).

Acceptance criteria are named ``AC-N`` deterministically by position — NEVER by a model. Names are
stable across re-submission: an unchanged description keeps its name, a new one gets
``AC-(max_existing + k)``, and a name is never renumbered or reused. Removing a criterion (by
name, :func:`drop_criteria`) never reclaims its number: the ``max_ac`` high-water mark keeps it
retired.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

_AC_NAME = re.compile(r"^AC-(\d+)$")


class AcceptanceCriterion(BaseModel):
    """One named acceptance criterion (``AC-N``), the single AC type used everywhere."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str = Field(description="The criterion's stable name, AC-N (assigned by the tool).")
    description: str = Field(description="What must hold for the change to be done.")


class AcceptanceCriterionInput(BaseModel):
    """The tool-input shape of one criterion: a description only (names are tool-assigned)."""

    model_config = ConfigDict(extra="ignore")

    description: str = Field(min_length=1, description="What must hold for the change to be done.")


class Requirements(BaseModel):
    """One row of the ``requirements`` table: a task's description + ordered typed AC."""

    model_config = ConfigDict(extra="ignore")

    task_id: str
    description: str = ""
    acceptance_criteria: list[AcceptanceCriterion] = Field(default_factory=list)
    # Monotonic high-water mark of AC numbers ever assigned to this task. A dropped criterion's
    # number is NOT reclaimed, so a later submission can never reuse it (which would corrupt an AC-N
    # reference in verify history). Persisted because the surviving ``acceptance_criteria`` list no
    # longer carries a dropped name's number; the max over the live list would reuse it.
    max_ac: int = 0
    created: str = ""
    modified: str = ""

    @property
    def high_water(self) -> int:
        """The floor for the next AC number: the larger of ``max_ac`` and the live max."""
        live = max((_number(c.name) for c in self.acceptance_criteria), default=0)
        return max(self.max_ac, live)


def normalize_inputs(
    items: Sequence[str | AcceptanceCriterionInput | Mapping[str, object]],
) -> list[str]:
    """The stripped, non-blank descriptions of ``items`` (strings, ``{description}`` or models)."""
    out: list[str] = []
    for item in items:
        if isinstance(item, AcceptanceCriterionInput):
            text = item.description
        elif isinstance(item, Mapping):
            text = str(item.get("description", "") or "")
        else:
            text = str(item)
        text = text.strip()
        if text:
            out.append(text)
    return out


def _number(name: str) -> int:
    match = _AC_NAME.fullmatch(name.strip())
    return int(match.group(1)) if match else 0


def assign_names(
    descriptions: Sequence[str],
    existing: Sequence[AcceptanceCriterion] = (),
    *,
    floor: int = 0,
) -> list[AcceptanceCriterion]:
    """Name ``descriptions`` ``AC-N`` in order, keeping the name of each unchanged description.

    A description that exactly matches (after stripping) an ``existing`` criterion keeps its name;
    every other one gets the next number ABOVE the high-water mark. Names are never renumbered or
    reused. ``floor`` is the caller's durable high-water mark (``Requirements.high_water``): it must
    be passed so a number retired by an earlier drop is NOT reused, since a dropped name's number is
    gone from ``existing``. The next number is ``max(floor, max existing number) + k``.
    """
    by_description = {c.description.strip(): c.name for c in existing}
    next_n = max(floor, max((_number(c.name) for c in existing), default=0))
    used: set[str] = set()
    out: list[AcceptanceCriterion] = []
    for raw in descriptions:
        text = raw.strip()
        name = by_description.get(text)
        if name is None or name in used:
            next_n += 1
            name = f"AC-{next_n}"
        used.add(name)
        out.append(AcceptanceCriterion(name=name, description=text))
    return out


def drop_criteria(
    criteria: Sequence[AcceptanceCriterion], names: Sequence[str]
) -> list[AcceptanceCriterion]:
    """``criteria`` without the ones named in ``names``, survivors in order with their names kept.

    Each name is stripped and must be a well-formed ``AC-N`` present in ``criteria`` (duplicates
    are fine); a malformed or unknown name raises ``ValueError`` listing the valid names, since
    silently ignoring a typo would hide a mistake on the authoritative rubric. Numbers are not
    reclaimed here: the caller's ``max_ac`` high-water mark keeps a dropped number retired.
    """
    present = [c.name for c in criteria]
    drop: set[str] = set()
    for raw in names:
        name = raw.strip()
        if not _AC_NAME.fullmatch(name) or name not in present:
            valid = ", ".join(present) or "(none)"
            raise ValueError(
                f"cannot remove acceptance criterion {raw!r}: not one of the current names "
                f"({valid})"
            )
        drop.add(name)
    return [c for c in criteria if c.name not in drop]


def has_acceptance_criteria(req: Requirements | None) -> bool:
    """True when ``req`` carries at least one AC (the single predicate behind the gate)."""
    return req is not None and bool(req.acceptance_criteria)


def render_requirements_markdown(req: Requirements) -> str:
    """A markdown view: the description paragraph plus ``- **AC-N**: description`` bullets."""
    parts: list[str] = []
    if req.description.strip():
        parts.append(req.description.strip())
    if req.acceptance_criteria:
        parts.append("\n".join(f"- **{c.name}**: {c.description}" for c in req.acceptance_criteria))
    return "\n\n".join(parts) if parts else "_None._"


def render_requirements_prompt(req: Requirements) -> str:
    """The plain-text requirements block the parent injects into a child turn's prompt."""
    lines: list[str] = []
    if req.description.strip():
        lines += ["Description:", req.description.strip(), ""]
    lines.append("Acceptance criteria:")
    if req.acceptance_criteria:
        lines += [f"- {c.name}: {c.description}" for c in req.acceptance_criteria]
    else:
        lines.append("(none)")
    return "\n".join(lines)
