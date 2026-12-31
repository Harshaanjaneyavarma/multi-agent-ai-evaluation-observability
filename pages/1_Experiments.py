import json

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from lab.engine import PROMPTS
from lab.experiments import Spec, launch, report
from lab.store import adjudicate, history
from settings import MODEL

st.set_page_config(page_title="Paired experiments", layout="wide")
st.caption("EVALUATION LAB    /    SYNTHETIC DOCUMENT ROUTING")
st.title("Compare extraction strategies")
st.write(
    "Which changes fixed an error? Which ones lost evidence? Each packet is processed twice against the same reference."
)
with st.sidebar:
    st.header("New experiment")
    mode = st.radio("Engine", ["Offline demo", "Local Ollama"])
    offline = mode == "Offline demo"
    hybrid = False
    repair = False
    candidate = MODEL
    prompt = PROMPTS["candidate"]
    size = 20
    if offline:
        st.caption("Deterministic parser fixtures. No model calls.")
        repair = st.checkbox("Keep duplicate source IDs")
    else:
        size = st.radio("Packets", [4, 20], horizontal=True)
        st.caption(
            f"Baseline · {MODEL}. Allow time for {size * 2} model calls plus retries."
        )
        candidate = st.text_input("Candidate model", MODEL)
        hybrid = st.checkbox("Check candidate sources", value=True)
        prompt = st.text_area(
            "Candidate instructions", prompt, height=180, max_chars=2000
        )
    pct = st.slider("Required pass rate (%)", 0, 100, 90)
    budget = st.number_input(
        "Candidate p95 budget (s)", min_value=0.1, max_value=600.0, value=30.0
    )
    if st.button("Run comparison", type="primary", width="stretch"):
        try:
            spec = Spec(
                mode="fixture" if offline else "ollama",
                size=size,
                repair=repair,
                hybrid=hybrid,
                candidate=candidate,
                candidate_prompt=prompt,
                minimum=pct / 100,
                max_p95=budget,
            )
        except ValidationError:
            st.error("Check model name and instructions.")
            st.stop()
        bar = st.progress(0)
        launch(spec, lambda i, n: bar.progress(i / n, text=f"Processed {i} of {n}"))
        bar.empty()
        st.session_state.pop("history_choice", None)
history_rows = history()
if not history_rows:
    st.info(
        "Choose Run comparison in the sidebar to inspect 20 synthetic packets. Start with the offline demo."
    )
    st.stop()
options = {h["id"]: h for h in history_rows}
uid = st.selectbox(
    "Saved experiment",
    list(options),
    key="history_choice",
    format_func=lambda k: (
        options[k]["started"][:19] + " UTC · " + k[:8] + " · " + options[k]["status"]
    ),
)
data = report(uid)
cfg = data["config"]
if cfg["mode"] == "fixture":
    st.info(
        "Offline simulation · rule-based extractors. These results do not measure Llama performance."
    )
else:
    st.caption(f"Live Ollama · {cfg['baseline']} → {cfg['candidate']}")
if data["gate"] == "INCOMPLETE":
    st.warning("Comparison incomplete. Refresh to check progress.")
    st.json(data["rows"])
    st.stop()
if cfg.get("hybrid"):
    st.info(
        "Hybrid candidate · scores include source filtering and signature corrections. Inspect raw_facts and adjustments in each extraction span."
    )
summary = data["summary"]
a, b = summary["baseline"], summary["candidate"]
outcomes = data["outcomes"]
rows = data["rows"]
if data["reasons"]:
    st.warning("HOLD  ·  " + "  ·  ".join(data["reasons"]))
else:
    st.success("PASS  ·  All configured checks passed for this sample.")
for col, label, value in zip(
    st.columns(4),
    ["Baseline pass", "Candidate pass", "Fixed", "Regressions"],
    [
        f"{a['passed']:.0%}",
        f"{b['passed']:.0%}",
        list(outcomes.values()).count("Fixed"),
        list(outcomes.values()).count("Regression"),
    ],
):
    col.metric(label, value, border=True)
st.caption(
    f"Paired exact test p = {data['paired_p']:.4f} · Descriptive only. This small, designed sample cannot establish production accuracy."
)
pairs = {k: {r["arm"]: r for r in rows if r["id"] == k} for k in outcomes}
summary_tab, details, review = st.tabs(["Scorecard", "Case inspector", "Review log"])
with summary_tab:
    left, right = st.columns(2)
    rates = {
        "passed": "All checks",
        "route_ok": "Route",
        "evidence_ok": "Source IDs",
        "facts_ok": "Extracted values",
        "precision": "Source precision",
        "recall": "Source recall",
    }
    with left:
        st.subheader("Quality by strategy")
        chart = pd.DataFrame(
            {
                k: {label: v[m] * 100 for m, label in rates.items()}
                for k, v in summary.items()
            }
        )
        st.bar_chart(
            chart, stack=False, color=["#48678A", "#00756B"], y_label="Percent"
        )
    with right:
        st.subheader("Execution and safeguards")
        frame = pd.DataFrame(summary).loc[
            ["n", "errors", "retries", "false_ready", "blocked", "p95", "tokens"]
        ]
        st.dataframe(frame, width="stretch")
        st.caption(
            "p95 in seconds · blocked counts READY proposals stopped by the guard."
        )
    st.subheader("Paired results")
    st.dataframe(
        [
            {
                "Case": k,
                "Category": p["baseline"]["category"],
                "Reference": p["baseline"]["expected_route"],
                "Baseline": p["baseline"]["final"],
                "Candidate": p["candidate"]["final"],
                "Change": outcomes[k],
            }
            for k, p in pairs.items()
        ],
        hide_index=True,
        width="stretch",
    )
    with st.expander("Reproduction settings and metric definitions"):
        st.write(
            "A pass requires the correct route, every expected source, no extra sources and the correct value for each one. The gate holds any regression even if the average rises."
        )
        st.json(cfg)
    st.download_button(
        "Download experiment JSON",
        json.dumps(data, indent=2),
        f"experiment-{uid[:8]}.json",
        "application/json",
    )
with details:
    ordered = sorted(
        pairs,
        key=lambda k: ["Regression", "Both failed", "Fixed", "Stayed correct"].index(
            outcomes[k]
        ),
    )
    key = st.selectbox(
        "Packet · regressions first",
        ordered,
        format_func=lambda k: k + " · " + outcomes[k],
        key=uid,
    )
    pair = pairs[key]
    case = pair["baseline"]
    st.subheader("Source documents")
    for doc, text in case["documents"].items():
        st.text(f"{doc}   {text}")
    st.caption(
        "Expected "
        + case["expected_route"]
        + " · "
        + json.dumps(case["expected_facts"])
    )
    for col, (arm, row) in zip(st.columns(2), pair.items()):
        with col:
            st.subheader(arm.title() + " · " + row["final"])
            if row["passed"]:
                st.success("All checks passed")
            else:
                st.error(row["issue"] or "Reference mismatch")
            st.write("Proposed route", row["proposed"])
            st.write(
                "Missing IDs",
                row["missed"],
                "Extra IDs",
                row["extra"],
                "Wrong values",
                row["wrong_values"],
            )
            st.json(row["facts"])
            with st.expander("Execution trace"):
                st.code(row["trace"])
                st.json(row["spans"])
    with st.form("review-" + uid + key, clear_on_submit=True):
        actor = st.text_input("Reviewer initials", max_chars=60)
        decision = st.radio(
            "Reference assessment",
            ["CONFIRM", "DISPUTE", "INVESTIGATE"],
            horizontal=True,
        )
        note = st.text_area("Reason", max_chars=500)
        if st.form_submit_button("Save review"):
            try:
                adjudicate(uid, key, actor, decision, note)
                data = report(uid)
                st.success("Review appended. Original results preserved.")
            except ValueError as exc:
                st.warning(str(exc))
with review:
    st.caption(
        "Human assessments preserve original scores. Reviewer names are self-reported."
    )
    if data["reviews"]:
        st.dataframe(data["reviews"], hide_index=True)
    else:
        st.info("Choose a packet in Case inspector to add the first assessment.")
