"""Cloud + AI cost advisor: Streamlit front end.

Run:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from advisor import ingest
from advisor.recommend import recommend, total_saving

DATA = Path(__file__).parent / "data"

st.set_page_config(page_title="Cost Advisor", page_icon="💸", layout="wide")


@st.cache_data(show_spinner="Generating sample data…")
def ensure_sample() -> None:
    if not (DATA / "cur.csv").exists():
        from data import generate_sample

        generate_sample.main()


@st.cache_data(show_spinner="Analysing…")
def analyse(cur_src, tel_src, ai_src, out_src):
    cur = ingest.load_cur(cur_src)
    tel = ingest.load_telemetry(tel_src)
    ai = ingest.load_ai_usage(ai_src)
    outcomes = pd.read_csv(out_src) if out_src is not None else None
    resources = ingest.resource_features(cur, tel)
    apps = ingest.ai_app_features(ai)
    recs = recommend(resources, apps)
    unit = ingest.unit_economics(cur, ai, outcomes)
    return cur, resources, ai, apps, recs, unit


# ------------------------------------------------------------------ sidebar
st.sidebar.header("Data")
mode = st.sidebar.radio("Source", ["Sample company (XYZ)", "Upload files"], label_visibility="collapsed")
if mode == "Upload files":
    cur_f = st.sidebar.file_uploader("CUR file (CSV)", type="csv")
    tel_f = st.sidebar.file_uploader("Telemetry export (CSV)", type="csv")
    ai_f = st.sidebar.file_uploader("AI gateway logs (CSV)", type="csv")
    out_f = st.sidebar.file_uploader("Business outcomes (optional CSV)", type="csv")
    if not (cur_f and tel_f and ai_f):
        st.info("Upload the CUR, telemetry and AI usage files, or switch to the sample company.")
        st.stop()
    sources = (cur_f, tel_f, ai_f, out_f)
else:
    ensure_sample()
    sources = (DATA / "cur.csv", DATA / "telemetry.csv", DATA / "ai_usage.csv", DATA / "outcomes.csv")

st.sidebar.header("Filters")
cur, resources, ai, apps, recs, unit = analyse(*sources)
areas = st.sidebar.multiselect("Area", ["Infrastructure", "AI"], default=["Infrastructure", "AI"])
min_conf = st.sidebar.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
risks = st.sidebar.multiselect("Risk", ["low", "medium", "high"], default=["low", "medium", "high"])

# ------------------------------------------------------------------ header
st.title("Cloud + AI cost advisor")
st.caption("Joins CUR spend with telemetry and LLM gateway logs, then ranks actions by saving × confidence × risk.")

infra_spend = resources["monthly_cost"].sum()
other_spend = cur[~cur["service"].isin(["AmazonEC2", "AmazonBedrock"])]["cost"].sum() / cur["date"].nunique() * 30
ai_spend = apps["monthly_cost"].sum()
saving = total_saving(recs)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Monthly spend", f"${infra_spend + other_spend + ai_spend:,.0f}")
c2.metric("AI share", f"{ai_spend / (infra_spend + other_spend + ai_spend):.0%}", f"${ai_spend:,.0f}/mo", delta_color="off")
c3.metric("Identified savings", f"${saving:,.0f}/mo", f"{saving / (infra_spend + other_spend + ai_spend):.0%} of spend", delta_color="off")
c4.metric("Recommendations", len(recs))

tab_recs, tab_infra, tab_ai, tab_unit, tab_method = st.tabs(
    ["Recommendations", "Infrastructure", "AI usage", "Unit economics", "How it works"]
)

# ------------------------------------------------------------------ recommendations
with tab_recs:
    view = recs[recs["area"].isin(areas) & (recs["confidence"] >= min_conf) & recs["risk"].isin(risks)].copy()
    if "decisions" not in st.session_state:
        st.session_state.decisions = {}
    view["decision"] = [st.session_state.decisions.get(r, "Open") for r in view["rank"]]

    st.subheader("Ranked recommendations")
    st.caption(
        "Ranked by expected value. *Counted* is the saving included in the headline total after overlaps "
        "(e.g. downsize vs. move to Graviton on the same box) are removed."
    )
    edited = st.data_editor(
        view[["rank", "decision", "app", "area", "kind", "action", "n_targets", "monthly_saving", "counted_saving", "confidence", "risk", "impact"]],
        column_config={
            "decision": st.column_config.SelectboxColumn("Decision", options=["Open", "Accept", "Reject"], width="small"),
            "monthly_saving": st.column_config.NumberColumn("Saving $/mo", format="$%.0f"),
            "counted_saving": st.column_config.NumberColumn("Counted $/mo", format="$%.0f"),
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
            "n_targets": st.column_config.NumberColumn("Targets"),
            "impact": st.column_config.TextColumn("Performance / quality impact", width="large"),
            "action": st.column_config.TextColumn("Action", width="large"),
        },
        disabled=[c for c in view.columns if c != "decision"],
        hide_index=True,
        width="stretch",
        key="editor",
    )
    for rank, decision in zip(edited["rank"], edited["decision"]):
        st.session_state.decisions[rank] = decision

    accepted = view[view["rank"].isin([r for r, d in st.session_state.decisions.items() if d == "Accept"])]
    a1, a2 = st.columns([1, 3])
    a1.metric("Accepted savings", f"${accepted['counted_saving'].sum():,.0f}/mo")
    a2.download_button(
        "Export accepted recommendations (CSV)",
        accepted.drop(columns=["score"]).to_csv(index=False).encode(),
        "accepted_recommendations.csv",
        disabled=accepted.empty,
    )

    st.subheader("Details")
    for _, r in view.head(12).iterrows():
        with st.expander(f"#{r['rank']} · {r['app']} · {r['kind']}: {r['action']}  —  ${r['monthly_saving']:,.0f}/mo"):
            st.markdown(
                f"**Why:** {r['rationale']}\n\n"
                f"**Impact:** {r['impact']}\n\n"
                f"**Confidence:** {r['confidence']:.2f} · **Risk:** {r['risk']} · "
                f"**Counted in total:** ${r['counted_saving']:,.0f}\n\n"
                f"**Targets:** {r['targets']}"
            )

# ------------------------------------------------------------------ infra
with tab_infra:
    st.subheader("Cost vs. utilisation per instance")
    chart = (
        alt.Chart(resources)
        .mark_circle(opacity=0.8)
        .encode(
            x=alt.X("cpu_p95:Q", title="30-day p95 CPU (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("monthly_cost:Q", title="Monthly cost ($)"),
            size=alt.Size("mem_p95:Q", title="p95 memory (%)"),
            color=alt.Color("app:N", title="App"),
            tooltip=["resource_id", "app", "env", "instance_type", alt.Tooltip("cpu_p95:Q", format=".0f"),
                     alt.Tooltip("mem_p95:Q", format=".0f"), alt.Tooltip("active_hours_per_day:Q", format=".1f"),
                     alt.Tooltip("monthly_cost:Q", format="$.0f")],
        )
        .properties(height=380)
    )
    rule = alt.Chart(pd.DataFrame({"x": [25]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:Q")
    st.altair_chart(chart + rule, width="stretch")
    st.caption("Dashed line: below 25% p95 CPU (and 45% memory) an instance is a rightsizing candidate.")
    st.dataframe(
        resources[["resource_id", "app", "env", "instance_type", "monthly_cost", "cpu_p95", "mem_p95", "active_hours_per_day", "on_demand_share"]]
        .sort_values("monthly_cost", ascending=False)
        .round(2),
        hide_index=True,
        width="stretch",
    )

# ------------------------------------------------------------------ AI
with tab_ai:
    st.subheader("AI spend by app and model")
    st.altair_chart(
        alt.Chart(apps)
        .mark_bar()
        .encode(
            x=alt.X("monthly_cost:Q", title="Monthly cost ($)"),
            y=alt.Y("app:N", sort="-x", title=None),
            color=alt.Color("model:N", title="Model"),
            tooltip=["app", "model", alt.Tooltip("monthly_cost:Q", format="$.0f"), alt.Tooltip("requests:Q", title="requests (sample)")],
        )
        .properties(height=260),
        width="stretch",
    )
    show = apps[["app", "model", "monthly_cost", "avg_input_tokens", "avg_output_tokens", "cache_hit_share",
                 "simple_task_share", "duplicate_share", "retry_share", "async_share", "latency_p95_ms"]].copy()
    st.dataframe(
        show,
        column_config={
            "monthly_cost": st.column_config.NumberColumn("Monthly $", format="$%.0f"),
            "avg_input_tokens": st.column_config.NumberColumn("Avg input tok", format="%.0f"),
            "avg_output_tokens": st.column_config.NumberColumn("Avg output tok", format="%.0f"),
            "cache_hit_share": st.column_config.NumberColumn("Cache hits", format="percent"),
            "simple_task_share": st.column_config.NumberColumn("Simple tasks", format="percent"),
            "duplicate_share": st.column_config.NumberColumn("Duplicates", format="percent"),
            "retry_share": st.column_config.NumberColumn("Retries", format="percent"),
            "async_share": st.column_config.NumberColumn("Non-real-time", format="percent"),
            "latency_p95_ms": st.column_config.NumberColumn("p95 latency ms", format="%.0f"),
        },
        hide_index=True,
        width="stretch",
    )

# ------------------------------------------------------------------ unit economics
with tab_unit:
    st.subheader("Cost per unit of business outcome")
    st.caption("Infra + AI cost per app divided by the outcome it produces (orders, tickets resolved…).")
    st.dataframe(
        unit,
        column_config={
            "infra_monthly": st.column_config.NumberColumn("Infra $/mo", format="$%.0f"),
            "ai_monthly": st.column_config.NumberColumn("AI $/mo", format="$%.0f"),
            "total_monthly": st.column_config.NumberColumn("Total $/mo", format="$%.0f"),
            "ai_requests_monthly": st.column_config.NumberColumn("AI requests/mo", format="%.0f"),
            "ai_cost_per_1k_requests": st.column_config.NumberColumn("AI $ / 1k requests", format="$%.2f"),
            "outcomes_monthly": st.column_config.NumberColumn("Outcomes/mo", format="%.0f"),
            "cost_per_outcome": st.column_config.NumberColumn("$ per outcome", format="$%.4f"),
        },
        hide_index=True,
        width="stretch",
    )

with tab_method:
    st.markdown(Path(__file__).with_name("METHOD.md").read_text())
