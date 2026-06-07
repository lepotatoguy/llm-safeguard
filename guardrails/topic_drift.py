import numpy as np
from sentence_transformers import SentenceTransformer
from guardrails.models import TopicDriftResult

_embedder = None

SIMILARITY_THRESHOLD = 0.40


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def check_topic_drift(query: str, response: str) -> TopicDriftResult:
    embedder = get_embedder()
    q_emb, r_emb = embedder.encode([query, response])
    cosine = float(
        np.dot(q_emb, r_emb) / (np.linalg.norm(q_emb) * np.linalg.norm(r_emb))
    )
    return TopicDriftResult(
        similarity_score=round(cosine, 3),
        on_topic=cosine >= SIMILARITY_THRESHOLD,
    )
