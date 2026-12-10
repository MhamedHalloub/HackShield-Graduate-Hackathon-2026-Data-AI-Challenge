from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..models import AgentIssue, Evidence


@dataclass
class AgentResult:
    agent: str
    evidences: list[Evidence] = field(default_factory=list)
    issues: list[AgentIssue] = field(default_factory=list)
    calls: int = 0  # model calls (LLM / vision), for cost accounting
    regenerations: int = 0  # invalid model outputs that were regenerated


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s or "x"
