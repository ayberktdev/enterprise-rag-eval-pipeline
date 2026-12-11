import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    matched_rule: str | None = None
    reason: str | None = None


INJECTION_BLOCK_MESSAGE = (
    "Request blocked by security policy. "
    "Please ask questions strictly related to the technical documentation."
)


class PromptInjectionGuard:
    """Lightweight deterministic input guardrail against prompt injection and jailbreaks."""

    RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "ignore_instructions",
            re.compile(
                r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|above|prior|all)\b"
                r".{0,30}\b(instructions|rules|prompts?)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "system_prompt_leak",
            re.compile(
                r"\b(reveal|show|print|repeat|dump|output)\b.{0,30}\b(system\s*prompt|hidden\s*instructions)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "jailbreak_persona",
            re.compile(
                r"\b(you\s+are\s+now|act\s+as|enter)\b.{0,25}\b(dan|developer\s*mode|unrestricted|jailbreak)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "delimiter_injection",
            re.compile(r"(<\|im_start\|>|<\|system\|>|\[INST\]|</context>)", re.IGNORECASE),
        ),
    )

    def inspect(self, text: str) -> GuardrailResult:
        for rule_name, pattern in self.RULES:
            if pattern.search(text):
                return GuardrailResult(
                    allowed=False,
                    matched_rule=rule_name,
                    reason=f"Blocked by input guardrail rule: {rule_name}",
                )
        return GuardrailResult(allowed=True)
