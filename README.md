# Customer Churn Prediction & Retention Strategy

**Predictive analytics and GenAI for proactive client retention in retail financial services**

`Python` · `Pandas` · `Scikit-learn` · `K-Means` · `Random Forest / Gradient Boosting` · `Gemini API` · `Excel`

---

## Executive summary

Roughly **1 in 5 customers** in this bank's book churn. Retention teams usually act *after* a customer has already decided to leave.
This project builds an end-to-end retention engine that:

1. **Diagnoses** which customer attributes are linked to churn (EDA and churn-flag lift analysis).
2. **Predicts** each customer's probability of leaving, comparing Logistic Regression, Random Forest and Gradient Boosting with cross-validation and threshold tuning.
3. **Segments** customers into named personas with K-Means and shows where churn concentrates.
4. **Acts** by producing a ranked **retention target list** (risk tier, key risk driver, recommended action), an **ROI-based campaign plan**, and **GenAI-drafted personalised outreach** with Gemini.

> 📊 All results from the latest run are in **[`reports/results_summary.md`](reports/results_summary.md)**. It is generated automatically, so every number traces back to the code.

---

## Business questions answered

| # | Question | Where |
|---|---|---|
| 1 | Who is most likely to churn, and why? | EDA, churn flags, permutation importance |
| 2 | How accurately can we predict churn on customers the model has never seen? | Held-out test metrics (ROC-AUC, precision, recall, F1) |
| 3 | Which customer groups need different retention strategies? | K-Means segmentation |
| 4 | If we can only call 10–20% of customers, whom should we call? | Risk tiers and cumulative gains chart |
| 5 | Is a targeted campaign worth the money? | Model-targeted vs random business case |
| 6 | How do we reach at-risk customers at scale? | GenAI retention message drafting |

---

## Approach (CRISP-DM)

```
Business understanding -> Data validation -> EDA -> Feature engineering -> Model comparison (5-fold CV)
   -> Threshold tuning -> Test-set evaluation -> Explainability -> Segmentation -> Risk tiers
   -> Target list + business case -> GenAI outreach
```

**Key methodological choices**
- **No data leakage:** preprocessing lives inside Scikit-learn `Pipeline`s; the 20% test set is used **once**, only for final evaluation. Thresholds are tuned on out-of-fold training predictions.
- **Class imbalance:** about 20% churners, handled with `class_weight="balanced"`, stratified splits and imbalance-aware metrics (recall, PR-AUC), not accuracy alone.
- **Honest risk scores:** every customer in the target list is scored by a model that never saw that customer (out-of-fold `cross_val_predict`).
- **Explainability:** model-agnostic permutation importance, plus a rule-based *key risk driver* per customer that a relationship manager can act on.
- **Responsible AI:** gender is analysed for insight but never drives retention actions; only non-identifying attributes are sent to the LLM.

**Engineered features:** `BalanceToSalary` (relationship depth), `ZeroBalance` (unfunded account), `TenureToAge` (loyalty), `ActiveMultiProduct` (the "sticky" customer).

---

## Visual highlights

| | |
|---|---|
| ![EDA](reports/figures/01_eda_churn_drivers.png) | ![Gains](reports/figures/06_cumulative_gains.png) |
| ![Drivers](reports/figures/04_churn_drivers.png) | ![Segments](reports/figures/05_segments.png) |

---

## Deliverables

| Output | Description |
|---|---|
| `reports/retention_target_list.xlsx` | Every customer ranked by churn probability, with risk tier, segment, key risk driver and recommended action. Extra sheets: segments, churn flags, model comparison, business case |
| `reports/results_summary.md` | Auto-generated results: metrics, segments, gains, business case and resume-ready bullets |
| `reports/figures/` | 6 charts: EDA, ROC curves, confusion matrix, churn drivers, segments, cumulative gains |
| `reports/retention_messages.csv` | GenAI-drafted personalised retention messages for High-tier customers |
| `notebooks/churn_analysis.ipynb` | Step-by-step analysis with business commentary |

---

## Retention playbook

| Key risk driver | Recommended action |
|---|---|
| Inactive member | Re-engagement journey: personalised nudges, product walkthrough, usage rewards |
| Holds 3+ products | RM review of product fit; simplify or consolidate holdings |
| Single-product customer | Cross-sell a relevant second product with a bundled benefit |
| Age 45–64 | Priority RM call; wealth and retirement-planning proposition |
| New customer (≤ 1 yr) | Stronger onboarding: welcome call and 90-day engagement journey |
| High-churn region | Region-specific service review and competitive-offer check |

**Campaign design:** RMs call the **High** tier (top 10%) first, the **Medium** tier (next 20%) gets digital nudges, and the **Low** tier gets standard loyalty communication. Measure uplift against a hold-out control group.

---

## Relevance to stock broking and wealth management

The same framework applies directly to a broking client base:

| Bank signal (this dataset) | Broking equivalent |
|---|---|
| `IsActiveMember` | Days since last trade, login frequency |
| `NumOfProducts` | Products used: equity, F&O, mutual funds, SIPs, IPOs |
| `Balance` | Ledger balance, holdings value / AUM |
| `Tenure` | Account vintage (demat opening date) |
| Churn = account closed | Dormant demat, account closure, falling brokerage contribution |

The same pipeline also supports **client activation**, **cross-sell propensity** and **lead scoring**. Only the target variable and features change.

---

## How to run

```bash
# 1. Set up
git clone https://github.com/Megha-Pokhariya/churn-retention-analytics.git
cd churn-retention-analytics
pip install -r requirements.txt

# 2. Download the dataset (see data/README.md) to data/Churn_Modelling.csv

# 3. Run the full pipeline (about 1-2 minutes)
python src/churn_pipeline.py --data data/Churn_Modelling.csv --out reports

# 4. Optional: GenAI retention messages
python src/genai_retention_messages.py --top 20 --dry-run      # preview prompts, no API key needed
export GEMINI_API_KEY="your-key"                               # Windows: set GEMINI_API_KEY=your-key
python src/genai_retention_messages.py --top 20

# Or explore step by step
jupyter notebook notebooks/churn_analysis.ipynb
```

The script uses `gemini-flash-latest` by default. To use a specific model, set `GEMINI_MODEL` (for example `export GEMINI_MODEL=<model-name>`) using a name from Google's current model list.

---

## Project structure

```
churn-retention-analytics/
├── data/
│   └── README.md                     # dataset download instructions
├── notebooks/
│   └── churn_analysis.ipynb          # step-by-step analysis with business commentary
├── src/
│   ├── churn_pipeline.py             # end-to-end pipeline (validation -> model -> segments -> target list)
│   └── genai_retention_messages.py   # Gemini-powered personalised retention outreach
├── reports/                          # generated outputs (figures, Excel target list, summary)
├── requirements.txt
└── README.md
```

---

## Limitations and next steps

- **Snapshot data:** one point-in-time view. Behavioural time series (transactions, logins) would improve early warning.
- **Illustrative economics:** business-case values are assumptions, editable in `ASSUMPTIONS`. The model-vs-random comparison holds whatever values you use.
- **From prediction to uplift:** the next step is an uplift model that targets customers who are *persuadable*, not just high-risk, validated with an A/B test.
- **Productionisation:** monthly re-scoring, drift monitoring, a Power BI retention dashboard on the target list, and a FastAPI scoring endpoint.

---

**Dataset:** [Bank Customer Churn, Kaggle](https://www.kaggle.com/adammaus/predicting-churn-for-bank-customers) · **Author:** Megha Pokhariya · [LinkedIn](https://www.linkedin.com/in/megha-pokhariya) · [GitHub](https://github.com/Megha-Pokhariya)
