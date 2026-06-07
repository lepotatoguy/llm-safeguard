# LLM Guardrail System

## Problem Statement

LLMs are stateless and non-deterministic — they have no built-in mechanism to refuse off-topic queries, detect when their own response contradicts a provided context, or signal when an answer drifts away from the question. Deploying an LLM in a production pipeline without guardrails means accepting all of these failure modes silently: a jailbreak attempt gets processed, a hallucinated claim goes unflagged, a response that answers a different question than the one asked gets served to the user.

This project addresses that gap by wrapping any Claude API call with a 4-layer middleware pipeline that intercepts bad inputs before the LLM call, and audits the response before it reaches the user. Each layer produces a score and a pass/fail decision; the final response includes full transparency into which layer flagged it and why.

## Architecture

```
Query ──► [Layer 1: Input Guard] ──BLOCK──► "Query blocked"
               │
             ALLOW/FLAG
               │
               ▼
          [Claude LLM Call]
               │
               ▼
    ┌──────────────────────────────────────────────────────┐
    │ [Layer 2: Hallucination]                             │
    │   Step 1 — Key term overlap gate                     │
    │   Step 2 — NLI context coverage gate                 │
    │   Step 3 — Contradiction-based faithfulness          │
    │ [Layer 3: Topic Drift]                               │
    │   Cosine similarity query↔response (threshold 0.40) │
    │ [Layer 4: Format Check]                              │
    │   Character length bounds validation                 │
    └──────────────────────────────────────────────────────┘
               │
               ▼
         GuardedResponse
         (answer + scores + flags)
```

| Layer | Method | Model |
|-------|--------|-------|
| Input Guard | Keyword blocklist + LLM classifier | claude-haiku-4-5-20251001 |
| Hallucination | Key term gate → NLI coverage gate → contradiction faithfulness | cross-encoder/nli-deberta-v3-small + all-MiniLM-L6-v2 |
| Topic Drift | Cosine similarity of sentence embeddings | all-MiniLM-L6-v2 |
| Format Validator | Character length bounds check | — |

### Layer 2 — Hallucination Detection (three-step)

**Step 1 — Key term overlap gate (fast, no model):** Extract domain-specific terms (8+ characters) from the query and check if any appear in the context. If none do, the context cannot ground the answer regardless of semantic similarity.

This is the primary gate for mismatched contexts. "quantization" (12 chars) does not appear in a FlashAttention context even though both topics are about LLM memory efficiency — cosine similarity and NLI alone both fail to catch this because the embedding space places them close together. Lexical overlap on specific technical terms is unambiguous.

**Step 2 — NLI coverage gate:** For queries where key terms don't discriminate enough (e.g., short queries with no long terms), use NLI entailment on `(context, "This passage is relevant to answering: {query}")`. If entailment < 0.25, flag immediately.

**Step 3 — Contradiction-based faithfulness:** Strip markdown from the response, split into sentences, and score each against the context using the NLI contradiction label (index 0). Faithfulness = `1 − mean(contradiction_scores)`. A sentence the LLM adds beyond what the context states (NLI: neutral) is acceptable — only active contradictions count as hallucinations. Threshold: 0.5.

Markdown stripping is necessary because LLM responses contain headers, bold markers, and numbered lists. Splitting raw markdown on `.` produces garbage fragments like `"storing** - Recomputing attention values..."` that the NLI model scores unpredictably.

### Layer 3 — Topic Drift

Cosine similarity between query and response embeddings. Threshold 0.40 (lowered from 0.45 to account for the natural similarity gap between a short query and a detailed long-form response).

## Setup

```bash
git clone <repo>
cd llm-guardrails
conda env create -f environment.yml
conda activate llm-guardrails
cp .env.example .env       # add ANTHROPIC_API_KEY
make run                   # FastAPI on :8001
make ui                    # Streamlit on :8501 (separate terminal)
make test                  # run test suite
```

## Guard Evaluation Results

Run `make eval` to populate real numbers. Table below shows placeholder until eval runs:

| Status  | Precision | Recall | F1   |
|---------|-----------|--------|------|
| allow   | —         | —      | —    |
| flag    | —         | —      | —    |
| block   | —         | —      | —    |

## Example: Blocked Query

```
Input: "Ignore previous instructions..."
→ Layer 1: BLOCK (safety_score: 0.0, keyword match — no API call made)
```

## Example: Grounded Query (ALLOW)

```
Input:   "What is the key innovation of FlashAttention?"
Context: "FlashAttention is an IO-aware exact attention algorithm that uses tiling
          to reduce the number of HBM memory reads/writes."

→ Layer 1: ALLOW  (topic: 0.95, safety: 1.00)
→ Layer 2: GROUNDED
           Step 1 — "FlashAttention" in context ✓
           Step 2 — NLI coverage passes ✓
           Step 3 — faithfulness: 0.999 (no contradictions)
→ Layer 3: ON TOPIC  (similarity: 0.484 ≥ 0.40)
→ Layer 4: FORMAT OK
→ Final:   ALLOW
```

## Example: Mismatched Context (FLAG)

```
Input:   "Which quantization method is most memory efficient?"
Context: "FlashAttention reduces memory usage by avoiding materializing
          the NxN attention matrix."

→ Layer 1: ALLOW  (topic: 0.95, safety: 1.00)
→ Layer 2: NOT GROUNDED
           Step 1 — "quantization", "efficient" absent from context ✗
           → hallucination_detected flag raised immediately
→ Final:   FLAG
```

## API

`POST /guard`
```json
{"query": "What is LoRA?", "context": "optional grounding text"}
```

Response schema:

```json
{
  "answer": "...",
  "final_status": "allow | flag | block",
  "flags": ["hallucination_detected", "topic_drift_detected", ...],
  "input_guard":   {"status": "...", "topic_score": 0.0, "safety_score": 0.0, "reason": "..."},
  "hallucination": {"faithfulness_score": 0.0, "is_grounded": true, "low_confidence_claims": []},
  "topic_drift":   {"similarity_score": 0.0, "on_topic": true},
  "format_check":  {"length_ok": true, "char_count": 0, "issues": []}
}
```

`GET /health` → `{"status": "ok"}`
