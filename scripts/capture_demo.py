from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

from playwright.sync_api import sync_playwright
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(BASE, "artifacts")
os.makedirs(ART, exist_ok=True)


def start_streamlit():
    log_path = os.path.join(ART, "streamlit_demo.log")
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true"],
        cwd=BASE,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    # wait for readiness
    import urllib.request

    for _ in range(60):
        try:
            with urllib.request.urlopen("http://localhost:8501", timeout=2) as r:
                if r.status == 200:
                    return proc, log
        except Exception:
            time.sleep(1)
    raise RuntimeError("Streamlit did not become ready on port 8501")


def click_tab(page, text_part: str):
    tab = page.locator('[role="tab"]').filter(has_text=text_part).first
    tab.click(timeout=15000)
    page.wait_for_timeout(1500)


def build_pdf():
    pdf_path = os.path.join(ART, "Ecommerce_AI_Architecture_Proposal_Demo.pdf")
    doc = SimpleDocTemplate(pdf_path, pagesize=landscape(A4), leftMargin=36, rightMargin=36, topMargin=34, bottomMargin=34)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="HeroTitle", parent=styles["Title"], fontSize=22, alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"), spaceAfter=8))
    styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], fontSize=10, leading=14, textColor=colors.HexColor("#334155")))
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=8, leading=10, textColor=colors.HexColor("#334155")))
    styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#1d4ed8"), spaceBefore=6, spaceAfter=6))

    story = []
    story.append(Paragraph("E-Commerce AI Architecture &amp; Eval Strategy Proposal", styles["HeroTitle"]))
    story.append(Paragraph(f"Prepared for client review &bull; Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} &bull; Model tier: gpt-4o-mini (with Live OpenAI &amp; Instant Demo modes)", styles["Sub"]))
    story.append(Spacer(1, 0.06 * inch))

    story.append(Paragraph("1. Executive Recommendation &amp; Architecture Summary", styles["H2x"]))
    story.append(
        Paragraph(
            "<b>Recommendation:</b> Adopt a hybrid portfolio rather than a single generic chatbot. Use native Shopify apps for high-volume, low-risk WISMO queries; "
            "deploy retrieval-augmented generation (RAG) grounded in policy and catalog data with human approval for returns exceptions, product discovery, and VIP disputes; "
            "and build a schema-validated workflow for catalog SEO/tagging. Every workflow must pass hard go/no-go evaluation bars before production rollout.",
            styles["Sub"],
        )
    )
    arch = [
        ["Component", "Design", "Governance / Guardrail"],
        ["Experience Layer", "Embedded Shopify chat / helpdesk + agent assist UI", "Clear AI disclosure; human handoff button"],
        ["Retrieval (RAG)", "Vector index of versioned policies + real-time Shopify catalog/inventory", "Policy citations required; deny answers without supporting context"],
        ["Orchestration", "gpt-4o-mini with structured outputs, tool calls to Orders/Catalog APIs", "Temperature 0.1; no refund promises; escalation rules for legal/fraud"],
        ["Eval &amp; Release Gate", "15-example regression gate + shadow eval suite + monitoring", "Hard block on Hallucination >0% or Policy Grounding <98%"],
    ]
    t = Table(arch, colWidths=[1.6 * inch, 3.9 * inch, 3.1 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t)

    story.append(Paragraph("2. Sample Evaluation Metrics &amp; Pass/Fail Bars", styles["H2x"]))
    # Use deterministic demo metrics from eval_engine for consistent table
    sys.path.insert(0, BASE)
    from eval_engine import run_demo_eval

    res = run_demo_eval()
    metric_rows = [["Metric", "Measured Value", "Pass Bar", "Result"]]
    for k, g in res["gates"].items():
        v = g["value"]
        if k in ("policy_grounding", "hallucination"):
            v_str = f"{v*100:.1f}%"
        elif k == "tone":
            v_str = f"{v:.2f} / 5.0"
        elif k == "latency_ms":
            v_str = f"{v:,.0f} ms"
        else:
            v_str = f"${v:.4f}"
        metric_rows.append([g["label"], v_str, g["bar"], "PASS" if g["passed"] else "FAIL"])
    mt = Table(metric_rows, colWidths=[3.0 * inch, 1.6 * inch, 2.0 * inch, 1.2 * inch])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d4ed8")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("BACKGROUND", (3, 1), (3, -1), colors.HexColor("#dcfce7")),
        ("TEXTCOLOR", (3, 1), (3, -1), colors.HexColor("#166534")),
        ("FONTNAME", (3, 1), (3, -1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(mt)
    story.append(Spacer(1, 0.05 * inch))

    # ROI summary
    from eval_engine import roi_model
    roi = roi_model(25000, 55, "gpt-4o-mini (Recommended)")
    story.append(
        Paragraph(
            f"<b>Illustrative ROI (DTC Apparel preset: 25,000 tickets/mo, 55% deflection, gpt-4o-mini):</b> "
            f"Monthly API cost ${roi['monthly_api_cost']:,.0f}, support hours saved {roi['hours_saved']:,.0f} hrs, "
            f"net monthly savings ${roi['net_monthly_savings']:,.0f}, payback period {roi['payback_months']:.1f} months on an $18,000 build investment.",
            styles["Small"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("3. Workbench Walkthrough — High-Resolution Screenshots", styles["H2x"]))
    shots = [
        ("01_opportunity_matrix.png", "Figure 1. Opportunity &amp; Build-vs-Buy Matrix: impact, risk, and architecture recommendation for five core workflows."),
        ("02_live_eval_pass_fail.png", "Figure 2. Live Eval Harness &amp; Pass/Fail Gate: five hard quality bars and the 15-case regression suite."),
        ("03_cost_roi_calculator.png", "Figure 3. ROI &amp; Cost-per-Task Simulator: interactive volume, deflection, and model-tier economics."),
        ("04_implementation_roadmap.png", "Figure 4. Phased Implementation Plan: 8-week rollout with milestones, effort, dependencies, and go/no-go gates."),
    ]
    for fname, caption in shots:
        p = os.path.join(ART, fname)
        if os.path.exists(p):
            story.append(KeepTogether([
                Image(p, width=9.7 * inch, height=5.4 * inch),
                Spacer(1, 0.03 * inch),
                Paragraph(caption, styles["Small"]),
                Spacer(1, 0.12 * inch),
            ]))

    doc.build(story)
    print("PDF written:", pdf_path)


def main():
    proc, log = start_streamlit()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1600, "height": 1000},
                device_scale_factor=1.5,
                record_video_dir=os.path.join(ART, "video_raw"),
                record_video_size={"width": 1600, "height": 1000},
            )
            page = context.new_page()
            page.goto("http://localhost:8501", wait_until="networkidle", timeout=60000)
            page.wait_for_timeout(4000)

            # Tab 1 screenshot + dwell for video
            click_tab(page, "1. Opportunity")
            page.wait_for_timeout(2500)
            page.screenshot(path=os.path.join(ART, "01_opportunity_matrix.png"), full_page=False)
            page.wait_for_timeout(8000)

            # Tab 2 run eval + screenshot
            click_tab(page, "2. Live Eval")
            page.wait_for_timeout(1500)
            page.get_by_role("button", name="Run Eval Suite Against Pass/Fail Bars").click(timeout=15000)
            page.wait_for_timeout(4000)
            page.screenshot(path=os.path.join(ART, "02_live_eval_pass_fail.png"), full_page=False)
            # Scroll slightly to show table during video
            page.evaluate("window.scrollTo(0, 700)")
            page.wait_for_timeout(7000)
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(2000)

            # Tab 3 ROI
            click_tab(page, "3. ROI")
            page.wait_for_timeout(2000)
            page.screenshot(path=os.path.join(ART, "03_cost_roi_calculator.png"), full_page=False)
            page.wait_for_timeout(10000)

            # Tab 4 roadmap
            click_tab(page, "4. Phased")
            page.wait_for_timeout(2000)
            page.screenshot(path=os.path.join(ART, "04_implementation_roadmap.png"), full_page=False)
            page.wait_for_timeout(10000)

            # Brief closing tour back to tab 1 for narrative closure
            click_tab(page, "1. Opportunity")
            page.wait_for_timeout(8000)

            video_path = page.video.path()
            context.close()
            browser.close()

        final_video = os.path.join(ART, "ecommerce_strategy_demo.webm")
        if video_path and os.path.exists(video_path):
            shutil.copy2(video_path, final_video)
            print("Video written:", final_video)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        log.close()

    build_pdf()


if __name__ == "__main__":
    main()
