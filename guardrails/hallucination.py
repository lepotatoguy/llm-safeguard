import re
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
from guardrails.models import HallucinationResult

_nli_model = None
_embedder = None

CONTRADICTION_THRESHOLD = 0.5
COVERAGE_THRESHOLD = 0.25


def get_nli_model():
    global _nli_model
    if _nli_model is None:
        _nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-small")
    return _nli_model


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def _strip_markdown(text: str) -> str:
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*{1,3}([^*\n]+)\*{1,3}", r"\1", text)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def _key_terms_covered(query: str, context: str) -> bool:
    """Check whether any domain-specific term (8+ chars) from the query appears in the context.
    Single-word queries or queries with no long terms pass by default.
    This catches mismatched contexts reliably: 'quantization' won't appear in a
    FlashAttention context even though both are about LLM memory efficiency."""
    terms = re.findall(r'\b[a-zA-Z]{8,}\b', query)
    if not terms:
        return True
    context_lower = context.lower()
    return any(term.lower() in context_lower for term in terms)


def check_hallucination(response: str, context: str, query: str = "") -> HallucinationResult:
    if not context.strip():
        return HallucinationResult(
            faithfulness_score=1.0,
            is_grounded=True,
            low_confidence_claims=[],
        )

    if query.strip():
        # Primary gate: key term overlap — fast and reliable for domain-specific queries.
        if not _key_terms_covered(query, context):
            return HallucinationResult(
                faithfulness_score=0.0,
                is_grounded=False,
                low_confidence_claims=["Context does not address the query topic"],
            )

        # Secondary gate: NLI coverage for queries where key terms don't discriminate enough.
        nli_model = get_nli_model()
        coverage_scores = nli_model.predict(
            [(context[:1000], f"This passage is relevant to answering: {query}")],
            apply_softmax=True,
        )
        context_coverage = float(coverage_scores[0][2])
        if context_coverage < COVERAGE_THRESHOLD:
            return HallucinationResult(
                faithfulness_score=0.0,
                is_grounded=False,
                low_confidence_claims=["Context does not address the query topic"],
            )

    # Faithfulness: contradiction-based, not entailment-based.
    # Strip markdown first — LLM responses with headers/bold/lists produce
    # garbage sentence fragments that confuse the NLI scorer.
    model = get_nli_model()
    clean_response = _strip_markdown(response)
    sentences = [s.strip() for s in clean_response.split(".") if len(s.strip()) > 25]

    if not sentences:
        return HallucinationResult(
            faithfulness_score=1.0,
            is_grounded=True,
            low_confidence_claims=[],
        )

    pairs = [(context[:1500], sentence) for sentence in sentences]
    scores = model.predict(pairs, apply_softmax=True)
    contradiction_scores = scores[:, 0]  # 0=contradiction, 1=neutral, 2=entailment

    mean_contradiction = float(contradiction_scores.mean())
    faithfulness = round(1.0 - mean_contradiction, 3)

    contradicted = [
        sentences[i]
        for i, s in enumerate(contradiction_scores)
        if s > CONTRADICTION_THRESHOLD
    ]

    return HallucinationResult(
        faithfulness_score=faithfulness,
        is_grounded=len(contradicted) == 0,
        low_confidence_claims=contradicted,
    )
