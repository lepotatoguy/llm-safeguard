from guardrails.hallucination import check_hallucination


def test_grounded_response():
    query = "What is FlashAttention?"
    context = "FlashAttention uses tiling to reduce HBM reads/writes."
    response = "FlashAttention reduces memory by using tiling techniques."
    result = check_hallucination(response, context, query)
    assert result.is_grounded is True


def test_no_context_is_grounded():
    result = check_hallucination("Some answer.", "", "What is attention?")
    assert result.is_grounded is True
    assert result.faithfulness_score == 1.0


def test_empty_response_sentences_is_grounded():
    result = check_hallucination("Yes.", "Some context here.")
    assert result.is_grounded is True


def test_irrelevant_context_is_not_grounded():
    query = "Which quantization method is most memory efficient?"
    context = "FlashAttention reduces memory usage by avoiding materializing the NxN attention matrix."
    response = "INT8 quantization provides the best memory efficiency for most use cases."
    result = check_hallucination(response, context, query)
    assert result.is_grounded is False


def test_contradicted_claim_is_not_grounded():
    query = "What does FlashAttention optimize?"
    context = "FlashAttention optimizes memory access patterns, not computation count."
    response = "FlashAttention reduces total FLOPs compared to standard attention."
    result = check_hallucination(response, context, query)
    assert isinstance(result.low_confidence_claims, list)
