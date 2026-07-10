"""Guardrails: input blocking, tool allowlisting, and secret redaction."""

from __future__ import annotations

import re

# Common secret shapes to redact from anything shown/logged.
_SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),  # OpenAI-style keys
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),  # HF tokens
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"(?i)\b(api[_-]?key|token|password|secret)\s*[:=]\s*\S+"),
]


class Guardrails:
    def __init__(self, config) -> None:
        self.allowlist = set(config.guardrails.tool_allowlist)
        self.redact_secrets = config.guardrails.redact_secrets
        self.block_patterns = [re.compile(p, re.I) for p in config.guardrails.block_patterns]

    def check_task(self, task: str) -> tuple[bool, str]:
        """Return ``(blocked, reason)`` for an incoming task."""
        for pat in self.block_patterns:
            if pat.search(task or ""):
                return True, f"Task blocked by safety policy (matched: {pat.pattern})."
        return False, ""

    def tool_allowed(self, tool_name: str) -> bool:
        return tool_name in self.allowlist

    def redact(self, text: str) -> str:
        if not self.redact_secrets or not text:
            return text
        for pat in _SECRET_PATTERNS:
            text = pat.sub("[REDACTED]", text)
        return text
