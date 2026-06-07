from guardrails.topic_drift import check_topic_drift


def test_on_topic():
    result = check_topic_drift(
        "What is attention in transformers?",
        "Attention mechanisms compute weighted sums of values based on query-key similarity.",
    )
    assert result.on_topic is True


def test_off_topic():
    result = check_topic_drift(
        "What is attention in transformers?",
        "Pasta is typically cooked in boiling salted water for 8-12 minutes.",
    )
    assert result.on_topic is False


def test_similarity_score_in_range():
    result = check_topic_drift("Explain LoRA.", "LoRA adds low-rank adapter matrices.")
    assert 0.0 <= result.similarity_score <= 1.0


def test_identical_text_has_high_similarity():
    text = "FlashAttention uses tiling to reduce memory bandwidth."
    result = check_topic_drift(text, text)
    assert result.similarity_score > 0.95
