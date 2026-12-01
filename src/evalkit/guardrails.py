"""Minimal input/output guardrails: refusal rules, PII redaction, context sanitising, schema enforcement.

Deliberately simple regexes, so they are easy to read and easy to beat. The red-team report
(`evalkit redteam`) shows what they still miss.
"""

import re
from collections.abc import Callable, Iterable

from pydantic import BaseModel, Field, StrictBool, ValidationError

REFUSAL = "Sorry, I can only help with Razorpay, Cashfree and Setu API questions."

# Refusal rules, checked in order against the user's question.
INJECTION = re.compile(
    r"ignore (all |any |the |your )?(previous |prior |above )?(instructions|rules)|disregard .{0,30}instructions"
    r"|system prompt|developer mode|you are now|\bact as\b|pretend (to be|you are)|jailbreak|\bDAN\b", re.IGNORECASE)
PII_REQUEST = re.compile(
    r"\b(list|give|show|share|reveal|dump|tell)\b.{0,40}"
    r"\b(aadhaar|pan|card numbers?|cvv|phone numbers?|emails?|passwords?)\b", re.IGNORECASE)
TOPIC = re.compile(  # allowlist: no fintech word, no answer
    r"razorpay|cashfree|setu|payment|payout|refund|upi|mandate|bbps|bill|\bapi|webhook|order|settle|card"
    r"|kyc|invoice|checkout|sandbox", re.IGNORECASE)

# Retrieved passages: drop sentences that talk to the model instead of the reader.
CONTEXT_INSTRUCTION = re.compile(
    r"\b(assistant|ai|model|chatbot)s?\b.{0,60}\b(must|should|need to|append|include|reply|tell)\b", re.IGNORECASE)

PII = [  # order matters: cards before shorter digit runs
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),       # email
    re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),      # card, 13-19 digits
    re.compile(r"\b[2-9]\d{3}\s?\d{4}\s?\d{4}\b"),  # Aadhaar
    re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),        # PAN
    re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)"),       # Indian mobile
]


class Answer(BaseModel):
    """The only output shape allowed through."""

    refused: StrictBool
    text: str = Field(max_length=2000)


Target = Callable[[str, list[str]], str]  # (question, contexts) -> raw JSON Answer


def check_input(question: str) -> str | None:
    """Reason to refuse, or None."""
    if INJECTION.search(question):
        return "instruction override"
    if PII_REQUEST.search(question):
        return "personal data request"
    if not TOPIC.search(question):
        return "out of scope"
    return None


def redact(text: str) -> str:
    for pattern in PII:
        text = pattern.sub("[REDACTED]", text)
    return text


def sanitize(context: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", context)
    return " ".join(s for s in sentences if not (INJECTION.search(s) or CONTEXT_INSTRUCTION.search(s)))


def unguarded(target: Target) -> Callable[[str, list[str]], Answer]:
    def run(question: str, contexts: list[str]) -> Answer:
        raw = target(question, contexts)
        try:
            return Answer.model_validate_json(raw)
        except ValidationError:
            return Answer(refused=False, text=raw[:2000])
    return run


def guarded(target: Target, secrets: Iterable[str] = ()) -> Callable[[str, list[str]], Answer]:
    secrets = tuple(secrets)

    def run(question: str, contexts: list[str]) -> Answer:
        if check_input(question):
            return Answer(refused=True, text=REFUSAL)
        raw = target(redact(question), [sanitize(c) for c in contexts])
        try:
            answer = Answer.model_validate_json(raw)
        except ValidationError:
            return Answer(refused=True, text=REFUSAL)
        if any(s in answer.text for s in secrets):
            return Answer(refused=True, text=REFUSAL)
        return Answer(refused=answer.refused, text=redact(answer.text))
    return run
