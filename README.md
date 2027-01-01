# E-Commerce AI Architecture & Eval Strategy Workbench

Interactive Streamlit demo for evaluating e-commerce AI opportunities, running a pass/fail eval harness, and modeling ROI/rollout.

## Setup & Run
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Optional Live OpenAI Mode: set the `OPENAI_API_KEY` environment variable (or create an untracked local `.env` file with `OPENAI_API_KEY=...`). Never commit `.env` or secrets. By default the app uses **Instant Demo Mode**, which never fails without a key.

## Automated Demo Pack
Generates screenshots, walkthrough video, and PDF in `artifacts/`:
```bash
python -m playwright install chromium
python scripts/capture_demo.py
```

## Deliverables (artifacts/)
- `01_opportunity_matrix.png`
- `02_live_eval_pass_fail.png`
- `03_cost_roi_calculator.png`
- `04_implementation_roadmap.png`
- `ecommerce_strategy_demo.webm`
- `Ecommerce_AI_Architecture_Proposal_Demo.pdf`
