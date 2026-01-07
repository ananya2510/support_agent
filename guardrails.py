import re
from typing import Tuple

SECRET_PATTERNS = [
    r"sk-[A-Za-z0-9]{20,}",           # API key-like
    r"(?i)password\s*[:=]\s*\S+",
    r"(?i)ssn\s*[:=]\s*\d{3}-\d{2}-\d{4}",
]

def redact_secrets(text: str) -> str:
    redacted = text
    for pat in SECRET_PATTERNS:
        redacted = re.sub(pat, "[REDACTED]", redacted)
    return redacted

def classify_answer_mode(kb_results_len: int) -> str:
    return "grounded" if kb_results_len > 0 else "general"

def enforce_no_hallucinated_policy(reply: str, mode: str) -> Tuple[str, str]:
    """
    If we don't have KB context, avoid fabricated company-specific policy/pricing/etc.
    """
    if mode == "general":
        risky_phrases = ["our policy", "we guarantee", "we offer", "pricing", "refund", "sla"]
        if any(p.lower() in reply.lower() for p in risky_phrases):
            reply = (
                reply.strip()
                + "\n\nNote: I don’t have access to your company’s internal docs yet, "
                  "so please verify policy/pricing details or share your policy text and I’ll format it."
            )
            return reply, "low"
    return reply, "medium"