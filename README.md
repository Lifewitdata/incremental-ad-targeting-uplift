![Incremental Ad Targeting hero](assets/hero.svg)

# 🎯 Incremental Ad Targeting — Uplift vs Likelihood Targeting (ML-Driven)

> **Mock portfolio project.** Not written or endorsed by RZR Global. The scenario is an
> assumption based on public information about RZR Radar.
> Data is the **Criteo Uplift Prediction Dataset — not RZR data**. No revenue, dates or
> app names. Not specifically retargeting. Non-commercial use; check the Criteo licence.
> Classical ML only (gradient boosting) — no LLM/"AI" layer, hence **ML-Driven**.

**Client question:** *"Your reports show conversions — but how many of those users would
have come back without the ad?"* This project measures true incremental lift from a
randomised experiment and tests whether **uplift targeting** (target users whose behaviour
the ad changes) beats **likelihood targeting** (target users most likely to visit anyway).

## 📊 Headline results (verified in the notebook)

| Metric | Result |
|---|---|
| Users analysed (10% sample, seed 42) | 1,397,106 |
| Visit rate, holdout → treated | 3.772% → 4.847% |
| **Visit lift (ITT)** | **+1.075 pp** (95% CI +0.984 to +1.165 pp; +28.5% relative) |
| **Conversion lift (ITT)** | **+0.1154 pp** (95% CI +0.0942 to +0.1365 pp; +60.6% relative) |
| Qini AUUC — uplift targeting | 0.0901 |
| Qini AUUC — likelihood targeting | 0.0883 |
| Qini AUUC — random targeting | 0.0102 |
| AUUC difference (uplift − likelihood) | +0.0017 (paired bootstrap 95% CI -0.0176 to +0.0178) |
| Uplift@10% — uplift vs likelihood | 6.33 pp vs 5.33 pp |
| Uplift@30% — uplift vs likelihood | 3.04 pp vs 3.06 pp |
| Uplift@50% — uplift vs likelihood | 1.99 pp vs 2.01 pp |

**Verdict:** ads genuinely increase visits and conversions. Uplift targeting wins clearly
at a tight top-10% budget and is roughly tied with likelihood targeting at 30–50%.
Both crush random targeting. The honest claim is the tight-budget win.

![Qini curves](charts/qini_curves.png)

![Uplift at k](charts/uplift_at_k.png)

![Decile uplift](charts/decile_uplift.png)

## 🧪 Method

1. **Data checks** — row counts, missing values, duplicates, treatment share (~85/15),
   feature balance by SMD for `f0`–`f11`.
2. **ITT lift** — visit/conversion by randomised `treatment` (never `exposure`, which was
   not randomised), with 95% CIs; DuckDB SQL checked against pandas.
3. **Split** — 70/30, stratified on treatment + visit, seed 42.
4. **Likelihood baseline** — P(visit) trained on treated users only (per brief).
5. **Uplift T-learner** — P(visit|treated) − P(visit|control); features `f0`–`f11` only.
   `HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
   min_samples_leaf=200, l2_regularization=0.1, random_state=42)`.
6. **Fair comparison** — Qini curves + AUUC (scikit-uplift, cross-checked with a manual
   implementation), uplift@10/30/50% with bootstrap CIs, paired AUUC bootstrap.
7. **Segments & policy** — observed uplift by decile, top-decile feature profile,
   budget-share simulation, live A/B test design with power calculation.

## ▶️ How to run

```bash
dir
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name incremental-uplift --display-name "Python (incremental-uplift)"
jupyter notebook incremental_ad_targeting_uplift.ipynb
streamlit run app.py
pytest -q
```

- First notebook run downloads the Criteo data (the 10% loader is tried first; if that
  host is unavailable, the full ~297 MB file is downloaded once and a 10% sample is
  cached in `data/`, which is git-ignored). Raw data is never redistributed.
- The dashboard reads only small aggregates from `outputs/`, so it runs immediately
  without the raw data.

## 📁 Files

| File | What it is |
|---|---|
| `incremental_ad_targeting_uplift.ipynb` | One standalone notebook: checks → lift → models → Qini → policy → live-test design |
| `app.py` | Streamlit dashboard (Qini, uplift@k, deciles, policy simulator) |
| `one_page_summary.pdf` | One-page summary report |
| `sql/duckdb_queries.sql` | DuckDB queries used for rates/lift/balance |
| `outputs/*.csv`, `outputs/headline_numbers.json` | Aggregated results (no raw user rows) |
| `outputs/tableau_dashboard_data.csv` | Tableau-ready tidy aggregates (see below) |
| `charts/*.png` | Qini, uplift@k, decile, lift, balance and calibration charts |
| `tests/test_uplift_math.py` | Pytest: Qini hand-example, lift CI, leakage guard, SQL/pandas parity |
| `assets/hero.svg` | README hero banner |
| `requirements.txt` | Pinned versions verified for this build |

### Tableau Public (optional, aggregates only)

1. Open Tableau Public → Connect → Text file → `outputs/tableau_dashboard_data.csv`.
2. Filter `section` = `uplift_at_k`; put `budget_share` on Columns, `value` on Rows,
   `strategy` on Colour for the uplift@k chart.
3. Add a second sheet with `section` = `decile` for the decile chart, and a KPI sheet
   from `section` = `itt_lift`. The built dashboard in this repo is Streamlit (`app.py`).

## ⚠️ Limits

- Mock brief; no RZR data, clients or results. Criteo effects may not transfer to another
  advertiser or period; no dates, so no seasonality/drift analysis.
- Not retargeting-specific; conversion is binary with no revenue — money impact needs
  client cost/value inputs (any such numbers here are labelled assumptions).
- `f0`–`f11` are anonymised: the deliverable is a scoring rule, not a persona.
- T-learner uplift is noisy where both probabilities are extreme, and the control model
  trains on far fewer users (85/15 design). Uplift has no per-user ground truth;
  Qini/uplift@k estimate policy value from randomised outcomes.
- **Licence:** code is MIT (see `LICENSE`). Criteo data stays under Criteo's terms
  (non-commercial; check the licence) and is not included in this project.

## 🔁 Reproducibility

Seed 42 everywhere (sample, split, models); AUUC paired bootstrap 100 reps (seed 2024);
uplift@k segment bootstrap 4,000 reps (seed 99). Data source actually used:
10% random sample (seed 42) of Criteo v2.1 via Criteo Hugging Face mirror (loaded from local cache). Full-file rows seen: 13,979,592. Every headline number
above is computed in the notebook and stored in `outputs/headline_numbers.json`.
