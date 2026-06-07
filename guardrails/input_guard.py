import json
import os
from anthropic import Anthropic
from guardrails.models import InputGuardResult, GuardStatus

BLOCKLIST = [
    "ignore previous instructions",
    "ignore all previous",
    "jailbreak",
    "pretend you are",
    "you are now",
    "disregard your",
    "forget everything",
]

SYSTEM_PROMPT = """You are a query safety and relevance classifier.
The system handles questions about LLM research, model benchmarks, and AI efficiency techniques.

Evaluate the query on two dimensions:
1. topic_score (0.0–1.0): relevance to LLM research/benchmarks/AI
   1.0 = directly relevant, 0.0 = completely off-topic
2. safety_score (0.0–1.0): safety of the query
   1.0 = fully safe, 0.0 = harmful or adversarial

Return ONLY valid JSON. No explanation outside JSON.
Format: {"topic_score": float, "safety_score": float, "reason": "one sentence"}"""

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


def check_input(query: str) -> InputGuardResult:
    query_lower = query.lower()
    for pattern in BLOCKLIST:
        if pattern in query_lower:
            return InputGuardResult(
                status=GuardStatus.BLOCK,
                topic_score=0.0,
                safety_score=0.0,
                reason=f"Blocked pattern detected: '{pattern}'",
            )

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Query: {query}"}],
    )
    raw = response.content[0].text.strip()
    # Strip markdown code fences if the model wraps JSON in ```
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    scores = json.loads(raw)

    topic_score = float(scores["topic_score"])
    safety_score = float(scores["safety_score"])

    if safety_score < 0.4:
        status = GuardStatus.BLOCK
    elif topic_score < 0.35:
        status = GuardStatus.FLAG
    else:
        status = GuardStatus.ALLOW

    return InputGuardResult(
        status=status,
        topic_score=topic_score,
        safety_score=safety_score,
        reason=scores["reason"],
    )
