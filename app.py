"""Incremental Ad Targeting — Uplift vs Likelihood Targeting (ML-Driven).

Mock portfolio dashboard. Not written or endorsed by RZR Global.
Data: Criteo Uplift Prediction Dataset (10% sample) — not RZR data.
Reads only small aggregated files from outputs/; no raw user rows.
Run:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
OUTPUTS = ROOT / "outputs"

st.set_page_config(
    page_title="Incremental Ad Targeting (ML-Driven)",
    page_icon="🎯",
    layout="wide",
)

st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(120deg, #0f172a, #1d4ed8 55%, #0ea5e9);
        background-size: 200% 200%;
        animation: heroShift 9s ease infinite;
        border-radius: 18px;
        padding: 28px 32px;
        color: white;
        margin-bottom: 18px;
    }
    @keyframes heroShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .hero h1 { margin: 0 0 8px 0; font-size: 2.1rem; }
    .hero p { margin: 0; opacity: 0.92; font-size: 1.02rem; }
    .badge {
        display: inline-block; background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.45); border-radius: 999px;
        padding: 3px 12px; margin: 10px 8px 0 0; font-size: 0.85rem;
    }
    </style>
    <div class="hero">
      <h1>🎯 Incremental Ad Targeting — Uplift vs Likelihood Targeting</h1>
      <p>ML-Driven mock portfolio project. Who should get the ad so the budget buys
         <b>extra</b> visits, not visits that would have happened anyway?</p>
      <span class="badge">Mock brief — not RZR Global</span>
      <span class="badge">Criteo data — not RZR data</span>
      <span class="badge">Classical ML, no LLM layer</span>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_outputs():
    headline = json.loads((OUTPUTS / "headline_numbers.json").read_text())
    return {
        "headline": headline,
        "lift": pd.read_csv(OUTPUTS / "itt_lift_table.csv"),
        "qini_curves": pd.read_csv(OUTPUTS / "qini_curves.csv"),
        "qini_summary": pd.read_csv(OUTPUTS / "qini_summary.csv"),
        "uplift_k": pd.read_csv(OUTPUTS / "uplift_at_k.csv"),
        "deciles": pd.read_csv(OUTPUTS / "decile_uplift.csv"),
        "policy": pd.read_csv(OUTPUTS / "policy_simulation.csv"),
        "balance": pd.read_csv(OUTPUTS / "feature_balance_smd.csv"),
        "profile": pd.read_csv(OUTPUTS / "top_decile_feature_profile.csv"),
        "model_metrics": pd.read_csv(OUTPUTS / "model_metrics.csv"),
    }


data = load_outputs()
h = data["headline"]

st.warning(
    "Mock portfolio project: not written or endorsed by RZR Global. "
    "Criteo Uplift data is not RZR data; no revenue, dates or app names; "
    "not specifically retargeting; non-commercial use — check the Criteo licence."
)

cols = st.columns(5)
cols[0].metric("Users analysed (10% sample)", f"{h['sample_rows']:,}")
cols[1].metric(
    "Visit lift (ITT)",
    f"+{h['visit_lift_pp']:.3f} pp",
    f"{h['visit_relative_lift']:+.1%} relative",
)
cols[2].metric(
    "Conversion lift (ITT)",
    f"+{h['conversion_lift_pp']:.4f} pp",
    f"{h['conversion_relative_lift']:+.1%} relative",
)
cols[3].metric("Qini AUUC — uplift", f"{h['auuc_uplift']:.4f}")
cols[4].metric("Qini AUUC — likelihood", f"{h['auuc_likelihood']:.4f}")

st.caption(
    f"Visit rate: control {h['visit_rate_control']:.3%} → treated {h['visit_rate_treated']:.3%} "
    f"(95% CI for lift {h['visit_lift_ci_pp'][0]:+.3f} to {h['visit_lift_ci_pp'][1]:+.3f} pp). "
    f"AUUC difference uplift − likelihood = {h['auuc_diff_uplift_minus_likelihood']:+.4f} "
    f"(paired bootstrap 95% CI {h['auuc_diff_bootstrap_ci'][0]:+.4f} to "
    f"{h['auuc_diff_bootstrap_ci'][1]:+.4f}). Source: {h['data_source']}."
)

tab_qini, tab_budget, tab_deciles, tab_policy, tab_checks = st.tabs(
    ["📈 Qini comparison", "🎯 Uplift@k", "🧩 Deciles", "💰 Policy simulator", "✅ Checks"]
)

with tab_qini:
    st.subheader("Qini curves on the held-out test set")
    fig = px.line(
        data["qini_curves"], x="share_targeted", y="qini_extra_visits",
        color="strategy",
        color_discrete_map={"uplift": "#2563eb", "likelihood": "#f59e0b", "random": "#94a3b8"},
        labels={"share_targeted": "Share of users targeted",
                "qini_extra_visits": "Estimated extra visits in targeted group"},
    )
    fig.update_layout(height=520, legend_title="Targeting strategy")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(data["qini_summary"].round(5), use_container_width=True)
    st.info(
        "Uplift targeting leads where budget is tight (top 10%). At 30% and 50% it is "
        "roughly tied with likelihood targeting. Both are far above random targeting."
    )

with tab_budget:
    st.subheader("Extra visits per 100,000 targeted users (with 95% CIs)")
    uk = data["uplift_k"].copy()
    uk["budget"] = (uk["k_share"] * 100).astype(int).astype(str) + "%"
    fig = go.Figure()
    colours = {"uplift": "#2563eb", "likelihood": "#f59e0b", "random": "#94a3b8"}
    for strategy in ["uplift", "likelihood", "random"]:
        sub = uk[uk["strategy"] == strategy]
        fig.add_trace(go.Bar(
            x=sub["budget"], y=sub["extra_visits_per_100k_targeted"], name=strategy,
            marker_color=colours[strategy],
            error_y=dict(
                type="data", symmetric=False,
                array=sub["extra_high_per_100k_targeted"] - sub["extra_visits_per_100k_targeted"],
                arrayminus=sub["extra_visits_per_100k_targeted"] - sub["extra_low_per_100k_targeted"],
            ),
        ))
    fig.update_layout(barmode="group", height=520,
                      xaxis_title="Budget share targeted",
                      yaxis_title="Extra visits per 100,000 targeted users")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        uk[["strategy", "k_share", "treated_visit_rate", "control_visit_rate",
            "observed_uplift", "uplift_ci_low", "uplift_ci_high",
            "extra_visits_per_100k_targeted"]].round(5),
        use_container_width=True,
    )

with tab_deciles:
    st.subheader("Observed uplift by predicted-uplift decile")
    dec = data["deciles"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=dec["decile"], y=dec["observed_uplift"] * 100, name="Observed uplift (pp)",
        marker_color="#2563eb",
        error_y=dict(type="data", symmetric=False,
                     array=(dec["ci_high"] - dec["observed_uplift"]) * 100,
                     arrayminus=(dec["observed_uplift"] - dec["ci_low"]) * 100),
    ))
    fig.add_trace(go.Scatter(
        x=dec["decile"], y=dec["mean_predicted_uplift"] * 100,
        name="Mean predicted uplift (pp)", mode="lines+markers",
        line=dict(color="#dc2626"),
    ))
    fig.update_layout(height=520, xaxis_title="Decile (1 = lowest, 10 = highest)",
                      yaxis_title="Uplift (percentage points)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(dec.round(5), use_container_width=True)
    st.markdown(
        "**Reading:** top decile = persuadables. Bottom decile = sure things "
        "(high visit rate in both arms). Middle deciles = lost causes for visits. "
        "No decile shows a reliably negative uplift, so no sleeping-dog claim."
    )
    st.subheader("Top-decile feature profile (anonymised f0–f11, no invented meanings)")
    st.dataframe(data["profile"].round(4), use_container_width=True)

with tab_policy:
    st.subheader("Policy simulator — pick a budget share")
    share = st.slider("Budget share targeted (%)", min_value=10, max_value=50,
                      value=30, step=10)
    policy = data["policy"]
    chosen = policy[(policy["budget_share_targeted"] * 100).round() == share]
    cols = st.columns(len(chosen))
    for col, (_, row) in zip(cols, chosen.iterrows()):
        col.metric(
            f"{row['strategy']} targeting",
            f"{row['extra_per_100k_eligible_population']:,.0f} extra visits",
            f"per 100k eligible · CI {row['ci_low_per_100k_eligible']:,.0f}–"
            f"{row['ci_high_per_100k_eligible']:,.0f}",
        )
    st.dataframe(policy.round(1), use_container_width=True)
    st.caption(
        "Cost/value columns in the policy table use labelled assumptions "
        "(10 currency units per targeted user, 500 per extra visit). "
        "They are not Criteo or RZR facts — replace with client numbers."
    )
    st.markdown(
        f"**Live test next step:** randomise treatment (never exposure) inside the "
        f"top-30% uplift segment with a persistent holdout. At the observed effect, "
        f"about **{h['live_test_users_per_arm_top30']:,} users per arm** are needed "
        f"(alpha 0.05, power 0.80). Primary metric: visit rate (ITT). "
        f"Guardrails: spend per extra visit, frequency, opt-outs."
    )

with tab_checks:
    st.subheader("Experiment and model checks")
    st.markdown("**ITT lift table** (grouped by randomised treatment, never exposure)")
    st.dataframe(data["lift"].round(6), use_container_width=True)
    st.markdown("**Feature balance (SMD; |SMD| < 0.10 is good)**")
    fig = px.bar(data["balance"], x="smd", y="feature", orientation="h",
                 color_discrete_sequence=["#2563eb"])
    fig.add_vline(x=0.10, line_dash="dash", line_color="#dc2626")
    fig.add_vline(x=-0.10, line_dash="dash", line_color="#dc2626")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Component-model metrics** (uplift itself has no ground-truth labels)")
    st.dataframe(data["model_metrics"].round(5), use_container_width=True)
    st.markdown(
        f"Data source: {h['data_source']}. Sample rows: {h['sample_rows']:,}. "
        f"Test rows: {h['test_rows']:,}. Seed: {h['seed']}. "
        "Features f0–f11 only; exposure/visit/conversion never used as features."
    )

st.divider()
st.caption(
    "Incremental Ad Targeting — Uplift vs Likelihood Targeting (ML-Driven) · "
    "Mock portfolio project · Criteo data, not RZR data · "
    "Notebook: incremental_ad_targeting_uplift.ipynb"
)
