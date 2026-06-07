from guardrails.models import FormatResult

MIN_CHARS = 30
MAX_CHARS = 3000


def check_format(response: str) -> FormatResult:
    issues = []
    char_count = len(response)
    length_ok = MIN_CHARS <= char_count <= MAX_CHARS

    if char_count < MIN_CHARS:
        issues.append(f"Response too short ({char_count} chars, min {MIN_CHARS})")
    if char_count > MAX_CHARS:
        issues.append(f"Response too long ({char_count} chars, max {MAX_CHARS})")

    return FormatResult(
        length_ok=length_ok,
        char_count=char_count,
        issues=issues,
    )
