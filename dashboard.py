import json

import pandas as pd
import streamlit as st

from evaluation.benchmark import CASES
from observability.database import get_all_runs
from service import run
from settings import MODEL

st.set_page_config(page_title="Agent monitor", layout="wide")
st.caption("AGENT EVALUATION   /   LOCAL WORKSPACE")
st.title("Workflow monitor")
st.page_link(
    "pages/1_Experiments.py",
    label="Open paired experiments · compare prompts and investigate regressions",
)
with st.sidebar:
    st.header("New run")
    st.caption(f"Ollama · {MODEL}")
    selected = st.selectbox("Test case", ["Custom"] + [c["topic"] for c in CASES])
    case = next((c for c in CASES if c["topic"] == selected), None)
    topic = (
        st.text_area("Question", "What is Agentic AI?", max_chars=1000)
        if not case
        else selected
    )
    if st.button(
        "Run three agents", type="primary", disabled=not topic.strip(), width="stretch"
    ):
        with st.spinner("Researching, writing and reviewing…"):
            st.session_state.latest = run(topic, case=case)
    st.button("Refresh history", width="stretch")
    st.divider()
    st.caption(
        "History includes the latest 500 runs. Topics and feedback are saved locally."
    )
    mode = st.radio("Show", ["All runs", "PASS", "NEEDS REVIEW", "FAILED"])
    query = st.text_input("Search topics")
latest = st.session_state.get("latest")
if latest:
    if latest["error_type"]:
        st.error(
            f"Last run failed ({latest['error_type']}). Check Ollama and your installed model."
        )
    else:
        with st.expander("Latest generated article · this session"):
            st.text(latest["article"])
            st.caption("Research notes")
            st.text(latest["research"])
rows = get_all_runs()
if not rows:
    st.info(
        "Start with a question in the sidebar. Your first run will populate the charts and trace history."
    )
    st.stop()
rows = [
    r
    for r in rows
    if query.casefold() in r["topic"].casefold()
    and mode in ("All runs", r["status"], r["verdict"])
]
if not rows:
    st.info("No matching runs. Try clearing the filters.")
    st.stop()
df = pd.DataFrame(rows)
scores = df.overall_score.dropna()
cols = st.columns(4)
for col, label, value in zip(
    cols,
    ["Runs", "Mean score", "Mean runtime", "Failed runs"],
    [
        len(rows),
        f"{scores.mean():.1f} / 10" if len(scores) else "—",
        f"{df.execution_time.mean():.2f} s",
        int((df.status == "FAILED").sum()),
    ],
):
    col.metric(label, value, border=True)
st.caption(
    "Scores reflect the model’s assessment. A successful execution can still need review."
)
left, right = st.columns(2)
with left:
    st.subheader("Run trends")
    metric = st.selectbox(
        "Metric",
        ["execution_time", "total_tokens", "overall_score"],
        format_func=lambda k: k.replace("_", " ").title(),
    )
    unit = {
        "execution_time": "Seconds",
        "total_tokens": "Tokens",
        "overall_score": "Score out of 10",
    }[metric]
    trend = df.iloc[::-1][[metric]].reset_index(drop=True)
    trend.index += 1
    st.bar_chart(trend, x_label="Run · oldest first", y_label=unit, color="#00756B")
with right:
    st.subheader("Mean model time")
    calls = pd.DataFrame([c for r in rows for c in r["agent_traces"]])
    if not calls.empty:
        st.bar_chart(
            calls.groupby("agent").duration_seconds.mean(),
            y_label="Seconds",
            color="#3764A3",
        )
    else:
        st.caption("No model calls recorded.")
st.subheader("Run history")
st.dataframe(
    df[
        [
            "timestamp",
            "topic",
            "status",
            "verdict",
            "overall_score",
            "execution_time",
            "total_tokens",
        ]
    ],
    hide_index=True,
    width="stretch",
)
st.download_button(
    "Export filtered history",
    json.dumps(rows, indent=2),
    "runs.json",
    "application/json",
)
st.subheader("Trace detail")
by_id = {r["trace_id"]: r for r in rows}
key = st.selectbox(
    "Choose a run",
    list(by_id),
    format_func=lambda k: (
        f"{by_id[k]['timestamp'][:19]} UTC · {by_id[k]['topic'][:65]} · {k[:8]}"
    ),
)
row = by_id[key]
st.code(key)
if row["error_type"]:
    st.error(row["error_type"])
st.dataframe(pd.DataFrame(row["agent_traces"]), hide_index=True, width="stretch")
st.json(row["evaluation"])
