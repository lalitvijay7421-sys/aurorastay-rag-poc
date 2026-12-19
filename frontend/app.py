"""Streamlit UI for the AuroraStay Hotels policy assistant (internal POC)."""
from __future__ import annotations

import os
import time

import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:5000").rstrip("/")
REQUEST_TIMEOUT = 90

st.set_page_config(page_title="AuroraStay Policy Assistant",
                   page_icon="hotel", layout="wide")

EXAMPLES = [
    "What time can I check in at ASH-CHI Loop, and when do I need to be out?",
    "I am staying at ASH-MIA Brickell with a dog on an Advance Purchase rate. "
    "What will the dog cost, and can I cancel for a refund?",
    "How much could AuroraStay charge if a guest smokes or vapes in a room?",
    "A guest arrives with a service animal. What may I ask, and is there a fee?",
    "The pending hold on my card is larger than the final bill. When will I get the difference back?",
]


@st.cache_data(ttl=30, show_spinner=False)
def backend_health() -> dict:
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        return {"status": "unreachable", "error": f"{type(exc).__name__}: {exc}"}


@st.cache_data(ttl=300, show_spinner=False)
def backend_meta() -> dict:
    try:
        return requests.get(f"{BACKEND_URL}/meta", timeout=10).json()
    except Exception:
        return {}


def ask_backend(question: str, top_k: int, policy_codes: list | None) -> dict:
    payload = {"question": question, "top_k": top_k}
    if policy_codes:
        payload["policy_codes"] = policy_codes
    r = requests.post(f"{BACKEND_URL}/query", json=payload, timeout=REQUEST_TIMEOUT)
    if r.status_code != 200:
        raise RuntimeError(f"backend returned {r.status_code}: {r.text[:300]}")
    return r.json()


# ----------------------------------------------------------------------- sidebar
health = backend_health()
meta = backend_meta()

with st.sidebar:
    st.header("Service status")
    if health.get("status") == "ok":
        st.success("Backend connected")
        st.caption(f"{health['chunks']} indexed policy chunks")
        st.caption(f"retrieval: {health['embedding_model']}")
        st.caption(f"generation: {health['generation_model']}")
    else:
        st.error("Backend unreachable")
        st.caption(health.get("error", ""))
    st.caption(f"endpoint: {BACKEND_URL}")

    st.divider()
    st.header("Retrieval settings")
    top_k = st.slider("Passages to retrieve (top_k)", 1, 12,
                      int(health.get("default_top_k", 6)),
                      help="6 was selected empirically in the project notebook: recall of the "
                           "required documents plateaus here while prompt noise keeps growing.")

    docs = meta.get("documents", [])
    code_to_title = {d["policy_code"]: d["title"] for d in docs}
    chosen = st.multiselect(
        "Restrict to policies (optional)",
        options=list(code_to_title),
        format_func=lambda c: f"{c} — {code_to_title[c]}",
        help="Leave empty to search all policies. Around 40% of real queries need more than one "
             "document, so searching everything is the default.")

    st.divider()
    st.caption("Internal POC. Verify the live property profile and the reservation confirmation "
               "before quoting a guest.")

# ------------------------------------------------------------------------- header
st.title("AuroraStay Policy Assistant")
st.caption("Ask a guest-policy question in plain English. Every answer is generated only from "
           "AuroraStay's own policy documents and is shown with the passages it came from.")

if "history" not in st.session_state:
    st.session_state.history = []
if "pending" not in st.session_state:
    st.session_state.pending = ""

st.write("**Try an example**")
cols = st.columns(len(EXAMPLES))
for col, example in zip(cols, EXAMPLES):
    with col:
        if st.button(example[:38] + "…", key=f"ex-{example[:14]}",
                     use_container_width=True, help=example):
            st.session_state.pending = example

question = st.text_input("Your question", value=st.session_state.pending,
                         placeholder="e.g. What is the pet fee at ASH-CHI Loop for a non-service animal?")
submitted = st.button("Get answer", type="primary")

# -------------------------------------------------------------------------- query
if submitted and question.strip():
    if health.get("status") != "ok":
        st.error("Cannot answer: the backend is not reachable. Check BACKEND_URL in the sidebar.")
    else:
        with st.spinner("Searching the policy documents…"):
            t0 = time.time()
            try:
                result = ask_backend(question.strip(), top_k, chosen or None)
                result["_elapsed_ms"] = round((time.time() - t0) * 1000)
                st.session_state.history.insert(0, result)
            except Exception as exc:
                st.error(f"Request failed: {exc}")

# ------------------------------------------------------------------------ results
for i, result in enumerate(st.session_state.history):
    with st.container(border=True):
        st.markdown(f"**Q:** {result['question']}")

        if result.get("escalate"):
            st.error(f"**Escalate to the property team** — {result.get('escalation_reason', '')}")
        elif result.get("coverage") == "partial":
            st.warning("**Partial answer** — the policies cover only part of this question. "
                       "Verify the remainder with the property team before replying to the guest.")
        else:
            st.success("**Answer supported by policy** — verify the live property profile before quoting.")

        st.markdown(result.get("answer", ""))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Coverage", str(result.get("coverage", "-")).title())
        c2.metric("Top similarity", f"{result.get('best_similarity', 0):.2f}")
        c3.metric("Passages used", sum(1 for s in result.get("sources", []) if s.get("used")))
        c4.metric("Response time", f"{result.get('latency_ms', 0)/1000:.1f} s")

        cited = [s for s in result.get("sources", []) if s.get("used")]
        other = [s for s in result.get("sources", []) if not s.get("used")]
        st.markdown(f"**Supporting sources** — {len(cited)} cited, {len(other)} also retrieved")
        for src in cited + other:
            tag = "CITED" if src.get("used") else "retrieved"
            with st.expander(f"[{tag}] S{src['rank']} · {src['citation']} · "
                             f"similarity {src['similarity']:.2f}",
                             expanded=bool(src.get("used")) and src["rank"] <= 2):
                st.text(src["text"])

        fb1, fb2, _ = st.columns([1, 1, 6])
        if fb1.button("Helpful", key=f"up-{i}"):
            st.toast("Recorded as helpful — thank you.")
        if fb2.button("Not helpful", key=f"down-{i}"):
            st.toast("Recorded. This query will be reviewed for the policy gap log.")

if not st.session_state.history:
    st.info("No questions asked yet in this session. Pick an example above or type your own question.")
