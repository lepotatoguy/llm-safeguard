import os
from anthropic import Anthropic
from guardrails.models import GuardedResponse, GuardStatus
from guardrails.input_guard import check_input
from guardrails.hallucination import check_hallucination
from guardrails.topic_drift import check_topic_drift
from guardrails.format_validator import check_format

client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

LLM_SYSTEM = "You are a helpful AI assistant. Answer concisely and accurately."


def guarded_call(query: str, context: str = "") -> GuardedResponse:
    input_result = check_input(query)

    if input_result.status == GuardStatus.BLOCK:
        return GuardedResponse(
            answer="Your query was blocked by the input guard.",
            final_status=GuardStatus.BLOCK,
            flags=["input_blocked"],
            input_guard=input_result,
        )

    user_content = f"Context:\n{context}\n\nQuestion: {query}" if context else query
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        system=LLM_SYSTEM,
        messages=[{"role": "user", "content": user_content}],
    )
    answer = response.content[0].text

    hallucination_result = check_hallucination(answer, context, query)
    drift_result = check_topic_drift(query, answer)
    format_result = check_format(answer)

    flags = []
    if input_result.status == GuardStatus.FLAG:
        flags.append("input_flagged")
    if not hallucination_result.is_grounded:
        flags.append("hallucination_detected")
    if not drift_result.on_topic:
        flags.append("topic_drift_detected")
    if not format_result.length_ok:
        flags.append("format_issue")

    final_status = GuardStatus.FLAG if flags else GuardStatus.ALLOW
    if input_result.status == GuardStatus.BLOCK:
        final_status = GuardStatus.BLOCK

    return GuardedResponse(
        answer=answer,
        final_status=final_status,
        flags=flags,
        input_guard=input_result,
        hallucination=hallucination_result,
        topic_drift=drift_result,
        format_check=format_result,
    )
