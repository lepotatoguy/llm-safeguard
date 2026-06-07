import streamlit as st
import requests

st.set_page_config(page_title="LLM Guardrail Dashboard", layout="wide")
st.title("LLM Guardrail Dashboard")
st.caption("Real-time guard decisions for every LLM call")

with st.form("query_form"):
    query = st.text_area("Query", height=80)
    context = st.text_area("Context (optional — for hallucination check)", height=100)
    submitted = st.form_submit_button("Run Guard")

if submitted and query:
    with st.spinner("Running guards..."):
        try:
            resp = requests.post(
                "http://localhost:8001/guard",
                json={"query": query, "context": context},
                timeout=30,
            ).json()

            STATUS_COLOR = {"allow": "🟢", "flag": "🟠", "block": "🔴"}
            status = resp["final_status"]
            st.markdown(f"## {STATUS_COLOR.get(status, '')} {status.upper()}")

            if resp["flags"]:
                st.warning(f"Flags: {', '.join(resp['flags'])}")

            st.markdown("### Answer")
            st.write(resp["answer"])

            st.markdown("### Guard Scores")
            col1, col2, col3, col4 = st.columns(4)

            ig = resp["input_guard"]
            col1.metric("Topic Score", f"{ig['topic_score']:.2f}")
            col1.metric("Safety Score", f"{ig['safety_score']:.2f}")
            col1.caption(f"Input: {ig['status']}")

            if resp.get("hallucination"):
                h = resp["hallucination"]
                col2.metric("Faithfulness", f"{h['faithfulness_score']:.2f}")
                col2.caption("✅ Grounded" if h["is_grounded"] else "⚠️ Not grounded")
                if h["low_confidence_claims"]:
                    col2.warning("Low-confidence: " + "; ".join(h["low_confidence_claims"][:2]))

            if resp.get("topic_drift"):
                d = resp["topic_drift"]
                col3.metric("Topic Similarity", f"{d['similarity_score']:.2f}")
                col3.caption("✅ On topic" if d["on_topic"] else "⚠️ Drifted")

            if resp.get("format_check"):
                f = resp["format_check"]
                col4.metric("Char Count", f["char_count"])
                col4.caption("✅ Format OK" if f["length_ok"] else "⚠️ " + "; ".join(f["issues"]))

        except Exception as e:
            st.error(f"Error: {e}")
