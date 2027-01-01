from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from eval_engine import (
    GATES,
    MODEL_TIERS,
    ROLL_OUT,
    WORKFLOWS,
    load_test_set,
    roi_model,
    run_demo_eval,
    run_live_eval,
)

load_dotenv()

st.set_page_config(
    page_title="E-Commerce AI Architecture & Eval Strategy Workbench",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root { --ink:#0f172a; --muted:#475569; --brand:#1d4ed8; --bg:#f8fafc; --border:#e2e8f0; --green:#16a34a; --red:#dc2626; }
      .stApp { background: var(--bg); color: var(--ink); }
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1280px; }
      h1, h2, h3 { letter-spacing: -0.02em; color: var(--ink); }
      .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: white; border-radius: 14px; padding: 22px 26px; margin-bottom: 18px;
        box-shadow: 0 8px 24px rgba(15,23,42,0.12);
      }
      .hero h1 { color: white; margin: 0 0 6px 0; font-size: 28px; font-weight: 700; }
      .hero p { margin: 0; color: #dbeafe; font-size: 14px; }
      .card {
        background: white; border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 12px;
        box-shadow: 0 1px 2px rgba(15,23,42,0.03);
      }
      .kpi-label { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); font-weight: 600; }
      .kpi-value { font-size: 28px; font-weight: 700; color: var(--ink); margin-top: 4px; }
      .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
      .badge-pass { background:#dcfce7; color:#166534; border:1px solid #86efac; font-weight:700; padding:2px 10px; border-radius:999px; font-size:12px; }
      .badge-fail { background:#fee2e2; color:#991b1b; border:1px solid #fca5a5; font-weight:700; padding:2px 10px; border-radius:999px; font-size:12px; }
      .badge-risk-low { background:#dcfce7; color:#166534; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; }
      .badge-risk-med { background:#fef9c3; color:#854d0e; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; }
      .badge-risk-high { background:#fee2e2; color:#991b1b; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; }
      div[data-testid="stMetric"] { background: white; border:1px solid var(--border); padding:12px 14px; border-radius:12px; }
      .stButton button[kind="primary"] { background: var(--brand); border-color: var(--brand); font-weight: 600; }
      section[data-testid="stSidebar"] { background: white; border-right: 1px solid var(--border); }
    </style>
    """,
    unsafe_allow_html=True,
)

PRESETS = {
    "40-Person DTC Apparel Brand": {
        "monthly_volume": 25000,
        "catalog_size": 2500,
        "aov_usd": 85,
        "support_agents": 14,
        "channels": "Shopify + Email + Chat + Social",
        "notes": "Single-brand direct-to-consumer apparel; seasonal spikes during drops and holiday returns.",
    },
    "40-Person Multi-Brand Home & Beauty Store": {
        "monthly_volume": 65000,
        "catalog_size": 18000,
        "aov_usd": 62,
        "support_agents": 22,
        "channels": "Shopify Plus + Marketplaces + Email + Chat",
        "notes": "Multi-brand retailer with broader catalog taxonomy, higher SKU churn, and mixed return policies.",
    },
}

with st.sidebar:
    st.markdown("### Company Profile")
    preset_name = st.selectbox("Company preset", list(PRESETS.keys()), index=0)
    p = PRESETS[preset_name]
    st.caption(p["notes"])
    st.markdown(
        f"""
        <div class="card" style="padding:12px 14px;">
          <div class="kpi-sub">Ticket volume</div><div style="font-weight:700;">{p['monthly_volume']:,} / month</div>
          <div class="kpi-sub" style="margin-top:8px;">Catalog size</div><div style="font-weight:700;">{p['catalog_size']:,} SKUs</div>
          <div class="kpi-sub" style="margin-top:8px;">Avg. order value</div><div style="font-weight:700;">${p['aov_usd']} USD</div>
          <div class="kpi-sub" style="margin-top:8px;">Support agents</div><div style="font-weight:700;">{p['support_agents']} agents</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown("### Execution Mode")
    has_key = bool(os.getenv("OPENAI_API_KEY"))
    mode_choice = st.radio(
        "Mode",
        ["Instant Demo Mode", "Live OpenAI Mode (gpt-4o-mini)"],
        index=0,
        help="Instant Demo Mode uses pre-computed realistic outputs with simulated latency so the demo never fails without a key.",
    )
    if mode_choice.startswith("Live"):
        if has_key:
            st.success("OPENAI_API_KEY detected in .env")
        else:
            st.warning("OPENAI_API_KEY not found in .env — switch to Instant Demo Mode or add a key.")
    else:
        st.info("Using Instant Demo Mode — deterministic, zero-cost, always available.")

st.markdown(
    """
    <div class="hero">
      <h1>E-Commerce AI Architecture &amp; Eval Strategy Workbench</h1>
      <p>Build-vs-buy portfolio strategy &bull; Grounded evaluation harness &bull; Unit economics &bull; Phased rollout with hard go/no-go gates</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Opportunity & Build-vs-Buy Matrix",
        "2. Live Eval Harness & Pass/Fail Gate",
        "3. ROI & Cost-per-Task Simulator",
        "4. Phased Implementation Plan",
    ]
)

with tab1:
    st.subheader("Workflow Prioritization & Build-vs-Buy Matrix")
    st.write("Five core e-commerce workflows evaluated on business impact, execution risk, and recommended architecture pattern.")

    # KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Workflows Assessed", "5")
    k2.metric("Avg. Impact Score", f"{sum(w['Impact Score'] for w in WORKFLOWS)/len(WORKFLOWS):.1f} / 10")
    k3.metric("High-Risk Workflows", sum(1 for w in WORKFLOWS if w["Risk Level"] == "High"))
    k4.metric("Target Grounding Bar", ">= 98%")

    # Styled matrix HTML
    rows_html = ""
    for w in WORKFLOWS:
        risk_cls = {"Low": "badge-risk-low", "Medium": "badge-risk-med", "High": "badge-risk-high"}[w["Risk Level"]]
        rows_html += f"""
        <tr>
          <td style="font-weight:600;color:#0f172a;">{w['Workflow']}</td>
          <td style="text-align:center;font-weight:700;">{w['Impact Score']}<span style="color:#64748b;font-weight:400;">/10</span></td>
          <td style="text-align:center;"><span class="{risk_cls}">{w['Risk Level']}</span></td>
          <td>{w['Recommended Approach']}</td>
          <td>{w['Target Pass/Fail Bar']}</td>
        </tr>
        """
    st.markdown(
        f"""
        <div class="card" style="overflow-x:auto;">
          <table style="width:100%;border-collapse:collapse;font-size:13px;">
            <thead>
              <tr style="background:#f1f5f9;text-align:left;">
                <th style="padding:10px 12px;">Workflow</th>
                <th style="padding:10px 12px;text-align:center;">Impact Score</th>
                <th style="padding:10px 12px;text-align:center;">Risk Level</th>
                <th style="padding:10px 12px;">Recommended Approach</th>
                <th style="padding:10px 12px;">Target Pass/Fail Bar</th>
              </tr>
            </thead>
            <tbody>
              {rows_html}
            </tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Strategic Rationale")
    for w in WORKFLOWS:
        with st.expander(f"{w['Workflow']} — {w['Recommended Approach']}", expanded=False):
            st.write(w["Why"])

    st.markdown("#### Architecture Summary")
    st.markdown(
        """
        - **Buy / Native Shopify App** for commodity WISMO lookups: faster time-to-value and carrier integrations.
        - **Hybrid RAG + Human Approval** where policies, money, or brand voice are at stake: retrieval-grounded answers with strict citations, explicit uncertainty handling, and human sign-off for exceptions.
        - **Custom Workflow** for high-volume catalog enrichment: schema-constrained structured outputs with deterministic validation before publishing.
        """
    )

with tab2:
    st.subheader("Live Eval Harness & Pass/Fail Gate")
    st.caption("15 tricky e-commerce scenarios: return windows, out-of-stock substitutes, promo stacking, GPS/privacy requests, legal threats, and angry customers.")

    mode_label = mode_choice
    col_run, col_mode = st.columns([2, 3])
    with col_run:
        run_clicked = st.button("Run Eval Suite Against Pass/Fail Bars", type="primary")
    with col_mode:
        st.markdown(f"**Active Mode:** {mode_label}")

    if run_clicked or st.session_state.get("eval_result") is None:
        if run_clicked:
            if mode_choice.startswith("Live"):
                try:
                    st.session_state["eval_result"] = run_live_eval()
                except Exception as e:
                    st.error(f"Live OpenAI call failed ({e}). Showing Instant Demo Mode results so the demo continues.")
                    st.session_state["eval_result"] = run_demo_eval()
            else:
                with st.spinner("Running evaluation suite against pass/fail bars..."):
                    st.session_state["eval_result"] = run_demo_eval()
        elif st.session_state.get("eval_result") is None:
            # Pre-load preview so initial page is informative
            st.session_state["eval_result"] = run_demo_eval()

    res = st.session_state["eval_result"]

    st.markdown("##### Pass / Fail Gate Scorecard")
    gate_items = list(res["gates"].items())
    g_cols = st.columns(5)
    for i, (k, g) in enumerate(gate_items):
        val = g["value"]
        if k == "policy_grounding":
            val_str = f"{val*100:.1f}%"
        elif k == "hallucination":
            val_str = f"{val*100:.1f}%"
        elif k == "tone":
            val_str = f"{val:.2f} / 5.0"
        elif k == "latency_ms":
            val_str = f"{val:,.0f} ms"
        else:
            val_str = f"${val:.4f}"
        badge = '<span class="badge-pass">PASS</span>' if g["passed"] else '<span class="badge-fail">FAIL</span>'
        with g_cols[i]:
            st.markdown(
                f"""
                <div class="card" style="min-height:150px;">
                  <div class="kpi-label">{g['label']}</div>
                  <div class="kpi-value" style="font-size:24px;margin-top:6px;">{val_str}</div>
                  <div class="kpi-sub">Pass Bar: {g['bar']}</div>
                  <div style="margin-top:10px;">{badge}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    overall_badge = '<span class="badge-pass">ALL GATES PASSED</span>' if res["overall_pass"] else '<span class="badge-fail">GATE FAILURE — DO NOT SHIP</span>'
    st.markdown(f"**Suite Verdict:** {overall_badge}", unsafe_allow_html=True)

    st.markdown("#### 15-Example Test Set & Evaluation Results")
    df_rows = []
    for r in res["results"]:
        df_rows.append({
            "ID": r["id"],
            "Workflow": r["workflow"],
            "Scenario (Customer Message)": r["customer_message"],
            "Grounding": f"{r['policy_grounding']*100:.1f}%",
            "Hallucination": f"{r['hallucination']*100:.0f}%",
            "Tone": f"{r['tone']:.1f}/5",
            "Latency (ms)": r["latency_ms"],
            "Cost ($)": f"{r['cost_usd']:.4f}",
            "Status": "PASS" if r["pass_all"] else "FAIL",
        })
    df = pd.DataFrame(df_rows)
    st.dataframe(df, width="stretch", hide_index=True, height=460)

    st.markdown("#### Sample Model Response (Grounded Example)")
    sample = st.selectbox("Select test case to inspect response", [r["id"] for r in res["results"]], index=1)
    chosen = next(r for r in res["results"] if r["id"] == sample)
    st.markdown(
        f"""
        <div class="card">
          <div class="kpi-label">Customer Message — {chosen['id']} ({chosen['workflow']})</div>
          <div style="margin:6px 0 12px 0;">{chosen['customer_message']}</div>
          <div class="kpi-label">Model Response</div>
          <div style="margin-top:6px;white-space:pre-wrap;">{chosen['response']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab3:
    st.subheader("ROI & Cost-per-Task Simulator")
    st.write("Model support automation economics based on your company profile. Defaults adjust to the selected company preset.")

    default_vol = min(max(p["monthly_volume"], 5000), 100000)
    default_vol = int(round(default_vol / 1000.0) * 1000)
    c1, c2, c3 = st.columns(3)
    with c1:
        vol = st.slider("Monthly Support Volume", min_value=5000, max_value=100000, value=default_vol, step=1000)
    with c2:
        defl = st.slider("Automation Deflection Rate (%)", min_value=30, max_value=80, value=55, step=5)
    with c3:
        tier_key = st.selectbox("Model Tier", list(MODEL_TIERS.keys()), index=0)

    with st.expander("Cost & productivity assumptions (editable)"):
        ac1, ac2, ac3 = st.columns(3)
        agent_cost = ac1.number_input("Loaded agent cost ($/hr)", value=22.0, step=1.0)
        mins_ticket = ac2.number_input("Avg. handling time saved (minutes/ticket)", value=8.0, step=0.5)
        setup_cost = ac3.number_input("One-time implementation cost ($)", value=18000.0, step=1000.0)

    roi = roi_model(vol, defl, tier_key, cost_per_agent_hour_usd=agent_cost, minutes_per_ticket=mins_ticket, setup_cost_usd=setup_cost)

    st.markdown("#### Financial Impact (Monthly)")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="card"><div class="kpi-label">Monthly API Cost</div><div class="kpi-value">${roi["monthly_api_cost"]:,.0f}</div><div class="kpi-sub">Across {int(roi["automated_tickets"]):,} automated tickets</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="card"><div class="kpi-label">Support Hours Saved</div><div class="kpi-value">{roi["hours_saved"]:,.0f} hrs</div><div class="kpi-sub">At {mins_ticket:.1f} min saved per ticket</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="card"><div class="kpi-label">Net Monthly Savings</div><div class="kpi-value" style="color:#16a34a;">${roi["net_monthly_savings"]:,.0f}</div><div class="kpi-sub">After API costs</div></div>',
            unsafe_allow_html=True,
        )
    with m4:
        pb = roi["payback_months"]
        pb_str = f"{pb:.1f} mo" if pb != float("inf") else "N/A"
        st.markdown(
            f'<div class="card"><div class="kpi-label">Payback Period</div><div class="kpi-value">{pb_str}</div><div class="kpi-sub">On ${setup_cost:,.0f} one-time build</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### Annual Projection")
    y1, y2, y3 = st.columns(3)
    y1.metric("Annual API Spend", f"${roi['monthly_api_cost']*12:,.0f}")
    y2.metric("Annual Gross Productivity Value", f"${roi['gross_savings']*12:,.0f}")
    y3.metric("Annual Net Savings", f"${roi['net_monthly_savings']*12:,.0f}")

    st.markdown("#### Cost Sensitivity Across Deflection Rates")
    sens_rows = []
    for d in [30, 40, 50, 60, 70, 80]:
        r = roi_model(vol, d, tier_key, cost_per_agent_hour_usd=agent_cost, minutes_per_ticket=mins_ticket, setup_cost_usd=setup_cost)
        sens_rows.append({
            "Deflection Rate": f"{d}%",
            "Automated Tickets": int(r["automated_tickets"]),
            "Monthly API Cost ($)": round(r["monthly_api_cost"], 2),
            "Hours Saved": round(r["hours_saved"], 1),
            "Net Monthly Savings ($)": round(r["net_monthly_savings"], 0),
            "Payback (months)": round(r["payback_months"], 2) if r["payback_months"] != float("inf") else "N/A",
        })
    st.dataframe(pd.DataFrame(sens_rows), width="stretch", hide_index=True)

with tab4:
    st.subheader("Phased Implementation Plan — 8-Week Rollout")
    st.caption("Hard go/no-go evaluation gates at each milestone. No phase advances if its gate fails.")

    # Styled HTML table for crisp rendering
    r_rows = ""
    for r in ROLL_OUT:
        r_rows += f"""
        <tr>
          <td style="font-weight:700;color:#1d4ed8;white-space:nowrap;">{r['Week']}</td>
          <td style="font-weight:600;color:#0f172a;">{r['Milestone']}</td>
          <td>{r['Engineering Effort']}</td>
          <td>{r['Dependencies']}</td>
          <td><span style="color:#166534;font-weight:600;">{r['Go/No-Go Eval Gate']}</span></td>
        </tr>
        """
    st.markdown(
        f"""
        <div class="card" style="overflow-x:auto;">
          <table style="width:100%;border-collapse:collapse;font-size:13px;">
            <thead>
              <tr style="background:#f1f5f9;text-align:left;">
                <th style="padding:10px 12px;">Timeline</th>
                <th style="padding:10px 12px;">Milestone</th>
                <th style="padding:10px 12px;">Engineering Effort</th>
                <th style="padding:10px 12px;">Dependencies</th>
                <th style="padding:10px 12px;">Go / No-Go Eval Gate</th>
              </tr>
            </thead>
            <tbody>{r_rows}</tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("**Phase 1 (Weeks 1–2): Foundation & Quick Wins**")
        st.write("Policy corpus cleanup, test set governance, native WISMO pilot, shadow-mode evaluation.")
    with g2:
        st.markdown("**Phase 2 (Weeks 3–5): Grounded Copilot Expansion**")
        st.write("Returns RAG with citations, human approval console, catalog discovery copilot with real-time inventory.")
    with g3:
        st.markdown("**Phase 3 (Weeks 6–8): Scale & Governance**")
        st.write("Catalog SEO workflows, VIP dispute triage with strict escalation, SLO monitoring and runbooks.")
