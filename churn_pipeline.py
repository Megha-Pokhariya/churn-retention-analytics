"""
Customer Churn Prediction & Retention Strategy
----------------------------------------------
End-to-end pipeline: data validation -> EDA -> feature engineering -> model
comparison -> threshold tuning -> churn drivers -> customer segmentation ->
risk tiers -> retention target list -> business case -> results summary.

Usage:
    python src/churn_pipeline.py --data data/Churn_Modelling.csv --out reports
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "Exited"
ID_COLS = ["RowNumber", "CustomerId", "Surname"]
REQUIRED_COLS = ID_COLS + ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
                           "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary", TARGET]
CATEGORICAL = ["Geography", "Gender"]

# Business-case assumptions (ILLUSTRATIVE - change these to match your context)
ASSUMPTIONS = {
    "value_per_retained_customer": 10_000,  # annual value of a customer you keep
    "cost_per_contact": 500,                # cost of one retention offer / RM call
    "retention_success_rate": 0.25,         # share of contacted churners you save
}

# Chart styling
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
    "axes.titleweight": "bold", "axes.titlesize": 11, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 120, "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------- 1. Data
def load_and_validate(path: str | Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing columns: {missing_cols}. "
                         "Use Churn_Modelling.csv from Kaggle (see data/README.md).")
    report = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_customers": int(df["CustomerId"].duplicated().sum()),
        "churn_rate": float(df[TARGET].mean()),
        "churned_customers": int(df[TARGET].sum()),
    }
    df = df.drop_duplicates(subset="CustomerId").dropna(subset=[TARGET]).reset_index(drop=True)
    return df, report


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["BalanceToSalary"] = out["Balance"] / out["EstimatedSalary"].clip(lower=1)
    out["ZeroBalance"] = (out["Balance"] == 0).astype(int)
    out["TenureToAge"] = out["Tenure"] / out["Age"]
    out["ActiveMultiProduct"] = ((out["IsActiveMember"] == 1) & (out["NumOfProducts"] >= 2)).astype(int)
    return out


def model_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = add_features(df).drop(columns=ID_COLS + [TARGET])
    return X, df[TARGET].astype(int)


# --------------------------------------------------------------------------- 2. EDA
def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 29, 39, 49, 59, 120], labels=["18-29", "30-39", "40-49", "50-59", "60+"])


def tenure_band(t: pd.Series) -> pd.Series:
    return pd.cut(t, bins=[-1, 1, 4, 7, 10], labels=["0-1 yrs", "2-4 yrs", "5-7 yrs", "8-10 yrs"])


def churn_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    d = df.assign(AgeBand=age_band(df["Age"]), TenureBand=tenure_band(df["Tenure"]),
                  BalanceStatus=np.where(df["Balance"] == 0, "Zero balance", "Has balance"),
                  Activity=np.where(df["IsActiveMember"] == 1, "Active", "Inactive"))
    tables = {}
    for col in ["Geography", "Gender", "AgeBand", "NumOfProducts", "Activity", "TenureBand", "BalanceStatus"]:
        t = d.groupby(col, observed=True)[TARGET].agg(customers="size", churn_rate="mean").reset_index()
        tables[col] = t
    return tables


def plot_eda(tables: dict[str, pd.DataFrame], base_rate: float, out: Path) -> Path:
    panels = [("Geography", "By geography"), ("AgeBand", "By age band"), ("NumOfProducts", "By number of products"),
              ("Activity", "By activity status"), ("Gender", "By gender"), ("BalanceStatus", "By balance status")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (col, title) in zip(axes.flat, panels):
        t = tables[col]
        colors = [ORANGE if r > base_rate else BLUE for r in t["churn_rate"]]
        bars = ax.bar(t[col].astype(str), t["churn_rate"] * 100, color=colors, width=0.6)
        ax.axhline(base_rate * 100, color=MUTED, lw=1, ls="--")
        for b, r in zip(bars, t["churn_rate"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{r:.0%}", ha="center", fontsize=9, color=TEXT)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Churn rate (%)")
        ax.set_ylim(0, max(t["churn_rate"].max() * 100 * 1.18, base_rate * 100 * 1.5))
    fig.suptitle(f"Churn rate by customer attribute  (dashed line = overall {base_rate:.1%}; "
                 "orange = above average)", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    path = out / "01_eda_churn_drivers.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 3. Models
def preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = [c for c in X.columns if c not in CATEGORICAL]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
    ])


def candidate_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([("prep", preprocessor(X)), ("clf", LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))]),
        "Random Forest": Pipeline([("prep", preprocessor(X)), ("clf", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE))]),
        "Gradient Boosting": Pipeline([("prep", preprocessor(X)), ("clf", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=15, l2_regularization=1.0,
            class_weight="balanced", random_state=RANDOM_STATE))]),
    }


def compare_models(models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, m in models.items():
        auc = cross_val_score(m, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        pr = cross_val_score(m, X, y, cv=cv, scoring="average_precision", n_jobs=-1)
        rows.append({"model": name, "cv_roc_auc": auc.mean(), "cv_roc_auc_std": auc.std(), "cv_pr_auc": pr.mean()})
    return pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)


def tune_threshold(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    """Choose the probability cut-off that maximises F1 on out-of-fold training predictions."""
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    grid = np.arange(0.20, 0.81, 0.01)
    scores = [f1_score(y, oof >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(model: Pipeline, X_test, y_test, threshold: float) -> dict:
    p = model.predict_proba(X_test)[:, 1]
    res = {}
    for label, t in [("default_0.50", 0.5), ("tuned", threshold)]:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        res[label] = {"threshold": round(t, 2), "accuracy": accuracy_score(y_test, pred),
                      "precision": precision_score(y_test, pred), "recall": recall_score(y_test, pred),
                      "f1": f1_score(y_test, pred), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}
    res["roc_auc"] = roc_auc_score(y_test, p)
    res["pr_auc"] = average_precision_score(y_test, p)
    return res


def plot_roc(fitted: dict[str, Pipeline], X_test, y_test, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for (name, m), c in zip(fitted.items(), [BLUE, ORANGE, AQUA]):
        p = m.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC {roc_auc_score(y_test, p):.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1, label="Random guess")
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)")
    ax.set_title("ROC curves on held-out test set", loc="left")
    ax.legend(frameon=False, loc="lower right")
    path = out / "02_model_roc_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_confusion(ev: dict, out: Path) -> Path:
    t = ev["tuned"]
    cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    labels = [["Correctly kept", "False alarm"], ["Missed churner", "Caught churner"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > cm.max() * 0.5 else TEXT)
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Actually stayed", "Actually churned"])
    ax.set_title(f"Confusion matrix (threshold {t['threshold']:.2f})", loc="left")
    path = out / "03_confusion_matrix.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def churn_drivers(model: Pipeline, X_test, y_test, out: Path) -> tuple[pd.DataFrame, Path]:
    r = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=10,
                               random_state=RANDOM_STATE, n_jobs=-1)
    imp = (pd.DataFrame({"feature": X_test.columns, "importance": r.importances_mean, "std": r.importances_std})
           .sort_values("importance", ascending=False).reset_index(drop=True))
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(top["feature"], top["importance"], color=BLUE, height=0.6)
    ax.set_xlabel("Drop in ROC-AUC when feature is shuffled")
    ax.set_title("Top churn drivers (permutation importance)", loc="left")
    path = out / "04_churn_drivers.png"
    fig.savefig(path)
    plt.close(fig)
    return imp, path


# --------------------------------------------------------------------------- 4. Segmentation
SEG_FEATURES = ["Age", "Balance", "NumOfProducts", "IsActiveMember", "Tenure", "CreditScore", "EstimatedSalary"]


def segment_customers(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, dict]:
    Z = StandardScaler().fit_transform(df[SEG_FEATURES])
    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(len(Z), size=min(4000, len(Z)), replace=False)
    sil = {}
    for k in range(3, 7):
        lab = KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(Z[sample])
        sil[k] = float(silhouette_score(Z[sample], lab))
    k_best = max(sil, key=sil.get)
    labels = KMeans(k_best, n_init=10, random_state=RANDOM_STATE).fit_predict(Z)

    prof = (df.assign(seg=labels).groupby("seg")
            .agg(customers=("Age", "size"), avg_age=("Age", "mean"), avg_balance=("Balance", "mean"),
                 avg_products=("NumOfProducts", "mean"), active_rate=("IsActiveMember", "mean"),
                 avg_tenure=("Tenure", "mean"), churn_rate=(TARGET, "mean")).reset_index())
    prof.attrs["labels"] = labels
    names = _name_segments(prof, df)
    prof.insert(1, "segment", prof["seg"].map(names))
    prof["share"] = prof["customers"] / prof["customers"].sum()
    prof = prof.sort_values("churn_rate", ascending=False).reset_index(drop=True)
    return pd.Series(labels, index=df.index).map(names), prof.drop(columns="seg"), {"k": k_best, "silhouette": sil}


CONTRAST_WORDS = {"Age": ("Older", "Younger"), "Balance": ("Higher-Balance", "Lower-Balance"),
                  "NumOfProducts": ("More-Products", "Fewer-Products"), "IsActiveMember": ("More-Active", "Less-Active"),
                  "Tenure": ("Longer-Tenure", "Newer"), "CreditScore": ("Higher-Credit", "Lower-Credit"),
                  "EstimatedSalary": ("Higher-Income", "Lower-Income")}


def _name_segments(prof: pd.DataFrame, df: pd.DataFrame) -> dict[int, str]:
    """Give each cluster a business-readable name from how it differs from the average customer."""
    o_age, o_bal, o_act, o_prod = df["Age"].mean(), df["Balance"].mean(), df["IsActiveMember"].mean(), df["NumOfProducts"].mean()
    names, first_with_name = {}, {}
    for _, r in prof.iterrows():
        tags = []
        if r.avg_balance < 0.4 * o_bal:
            tags.append("Low-Balance")
        elif r.avg_balance > 1.25 * o_bal:
            tags.append("High-Balance")
        if r.avg_age >= o_age + 5:
            tags.append("Mature")
        elif r.avg_age <= o_age - 4:
            tags.append("Young")
        if r.active_rate <= o_act - 0.15:
            tags.append("Disengaged")
        elif r.active_rate >= o_act + 0.15:
            tags.append("Engaged")
        if r.avg_products >= o_prod + 0.4:
            tags.append("Multi-Product")
        elif r.avg_products <= o_prod - 0.35:
            tags.append("Single-Product")
        names[int(r.seg)] = " ".join(tags[:3]) if tags else "Mainstream"

    # Resolve duplicate names using the feature that best separates the clusters
    z = (df[SEG_FEATURES] - df[SEG_FEATURES].mean()) / df[SEG_FEATURES].std()
    centers = z.groupby(prof.attrs["labels"]).mean()
    for name in set(names.values()):
        segs = [k for k, v in names.items() if v == name]
        if len(segs) < 2:
            continue
        diff = centers.loc[segs].max() - centers.loc[segs].min()
        feat = diff.idxmax()
        hi_word, lo_word = CONTRAST_WORDS[feat]
        ranked = sorted(segs, key=lambda k: centers.loc[k, feat], reverse=True)
        for i, k in enumerate(ranked):
            prefix = hi_word if i == 0 else lo_word if i == len(ranked) - 1 else f"Mid-{hi_word.split('-')[-1]}"
            names[k] = f"{prefix} {name}"
    return {k: f"{v} Customers" for k, v in names.items()}


def plot_segments(prof: pd.DataFrame, base_rate: float, out: Path) -> Path:
    p = prof.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(p) + 1.5))
    colors = [ORANGE if r > base_rate else BLUE for r in p["churn_rate"]]
    bars = ax.barh(p["segment"], p["churn_rate"] * 100, color=colors, height=0.6)
    for b, r, s in zip(bars, p["churn_rate"], p["share"]):
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, f"{r:.0%} churn | {s:.0%} of base",
                va="center", fontsize=9, color=TEXT)
    ax.axvline(base_rate * 100, color=MUTED, ls="--", lw=1)
    ax.set_xlim(0, p["churn_rate"].max() * 100 * 1.55)
    ax.set_xlabel("Churn rate (%)")
    ax.set_title("Customer segments (K-Means) ranked by churn rate", loc="left")
    path = out / "05_segments.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 5. Risk tiers & targeting
def risk_scores(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Out-of-fold churn probability for every customer (no customer is scored by a model that saw it)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]


def assign_tiers(prob: np.ndarray) -> pd.Series:
    pct = pd.Series(prob).rank(pct=True, method="first")
    return pd.Series(np.select([pct > 0.90, pct > 0.70], ["High", "Medium"], "Low"))


def gains_table(prob: np.ndarray, y: pd.Series) -> pd.DataFrame:
    d = pd.DataFrame({"p": prob, "y": y.values}).sort_values("p", ascending=False).reset_index(drop=True)
    rows = []
    for top in [0.05, 0.10, 0.20, 0.30, 0.50]:
        n = int(round(top * len(d)))
        captured = d["y"].iloc[:n].sum() / d["y"].sum()
        rows.append({"top_pct_customers": top, "customers": n, "churners_captured": captured, "lift": captured / top})
    return pd.DataFrame(rows)


def plot_gains(prob: np.ndarray, y: pd.Series, out: Path) -> Path:
    d = pd.DataFrame({"p": prob, "y": y.values}).sort_values("p", ascending=False)
    x = np.arange(1, len(d) + 1) / len(d)
    cum = d["y"].cumsum().values / d["y"].sum()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x * 100, cum * 100, color=BLUE, lw=2, label="Model-ranked outreach")
    ax.plot([0, 100], [0, 100], color=MUTED, ls="--", lw=1, label="Random outreach")
    for top in [0.10, 0.20, 0.30]:
        v = cum[int(top * len(d)) - 1] * 100
        ax.plot(top * 100, v, "o", color=ORANGE, ms=7, mec="white", mew=2)
        ax.annotate(f"Top {top:.0%} -> {v:.0f}% of churners", (top * 100, v), xytext=(8, -14),
                    textcoords="offset points", fontsize=9, color=TEXT)
    ax.set(xlabel="% of customers contacted (highest risk first)", ylabel="% of all churners reached")
    ax.set_title("Cumulative gains: who to call first", loc="left")
    ax.legend(frameon=False, loc="lower right")
    path = out / "06_cumulative_gains.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# Data-driven churn flags -> "why" + recommended action for each customer
FLAG_RULES = {
    "Inactive member": (lambda d: d["IsActiveMember"] == 0,
                        "Re-engagement campaign: personalised nudges, product walkthrough, usage rewards"),
    "Holds 3+ products": (lambda d: d["NumOfProducts"] >= 3,
                          "Relationship-manager review of product fit; simplify or consolidate holdings"),
    "Single-product customer": (lambda d: d["NumOfProducts"] == 1,
                                "Cross-sell a relevant second product with a bundled benefit"),
    "Age 45-64": (lambda d: d["Age"].between(45, 64),
                  "Priority RM call; offer wealth / retirement-planning products"),
    "New customer (tenure <= 1 yr)": (lambda d: d["Tenure"] <= 1,
                                      "Strengthen onboarding: welcome call and 90-day engagement journey"),
    "Zero balance": (lambda d: d["Balance"] == 0, "Activation offer to fund the account"),
}


def churn_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Lift of each flag versus the base churn rate (gender is deliberately excluded from actions)."""
    base = df[TARGET].mean()
    rules = dict(FLAG_RULES)
    for g in df["Geography"].unique():
        rules[f"Based in {g}"] = (lambda d, g=g: d["Geography"] == g,
                                  f"Region-specific service review and competitive offer check ({g})")
    rows = []
    for name, (fn, action) in rules.items():
        mask = fn(df)
        if mask.sum() == 0:
            continue
        rate = df.loc[mask, TARGET].mean()
        rows.append({"flag": name, "customers": int(mask.sum()), "churn_rate": rate, "lift": rate / base, "action": action})
    flags = pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)
    flags.attrs["rules"] = rules
    return flags


def target_list(df: pd.DataFrame, prob: np.ndarray, tiers: pd.Series, segments: pd.Series,
                flags: pd.DataFrame) -> pd.DataFrame:
    rules = flags.attrs["rules"]
    risky = flags[flags["lift"] >= 1.2]  # only flags that genuinely raise churn
    reason = pd.Series("No strong single driver", index=df.index)
    action = pd.Series("Standard loyalty communication", index=df.index)
    for _, f in risky.iloc[::-1].iterrows():  # strongest flag written last -> wins
        m = rules[f["flag"]][0](df)
        reason[m], action[m] = f["flag"], f["action"]
    out = pd.DataFrame({
        "CustomerId": df["CustomerId"], "ChurnProbability": np.round(prob, 3), "RiskTier": tiers.values,
        "Segment": segments.values, "KeyRiskDriver": reason, "RecommendedAction": action,
        "Age": df["Age"], "Geography": df["Geography"], "Balance": df["Balance"].round(0),
        "NumOfProducts": df["NumOfProducts"], "IsActiveMember": df["IsActiveMember"], "Exited_Historical": df[TARGET],
    })
    order = {"High": 0, "Medium": 1, "Low": 2}
    return out.sort_values(["RiskTier", "ChurnProbability"], key=lambda s: s.map(order) if s.name == "RiskTier" else -s)


def business_case(tl: pd.DataFrame, base_rate: float, a: dict = ASSUMPTIONS) -> pd.DataFrame:
    rows = []
    for tiers, label in [(["High"], "High tier (top 10%)"), (["High", "Medium"], "High + Medium (top 30%)")]:
        sel = tl[tl["RiskTier"].isin(tiers)]
        n, churners = len(sel), int(sel["Exited_Historical"].sum())
        for how, reached in [("Model-targeted", churners), ("Random selection", n * base_rate)]:
            saved = reached * a["retention_success_rate"]
            value, cost = saved * a["value_per_retained_customer"], n * a["cost_per_contact"]
            rows.append({"campaign": label, "approach": how, "customers_contacted": n, "churners_reached": round(reached),
                         "customers_saved": round(saved), "value_retained": round(value), "campaign_cost": round(cost),
                         "net_benefit": round(value - cost), "roi": (value - cost) / cost})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 6. Report
def pct(x: float) -> str:
    return f"{x:.1%}"


def write_summary(out: Path, v: dict, tables: dict, comp: pd.DataFrame, best: str, ev: dict, imp: pd.DataFrame,
                  seg_prof: pd.DataFrame, seg_info: dict, gains: pd.DataFrame, flags: pd.DataFrame,
                  bc: pd.DataFrame) -> Path:
    t = ev["tuned"]
    g10, g20, g30 = (gains.set_index("top_pct_customers").loc[k] for k in [0.10, 0.20, 0.30])
    hi_seg = seg_prof.iloc[0]
    top_flags = flags[flags["lift"] >= 1.2].head(4)
    bc_hi = bc[(bc["campaign"].str.startswith("High tier")) & (bc["approach"] == "Model-targeted")].iloc[0]
    bc_rand = bc[(bc["campaign"].str.startswith("High tier")) & (bc["approach"] == "Random selection")].iloc[0]

    def tbl(df: pd.DataFrame, fmt: dict) -> str:
        d = df.copy()
        for c, f in fmt.items():
            d[c] = d[c].map(f)
        cols = list(d.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in d.values]
        return "\n".join(lines)

    eda_lines = []
    for col, label in [("Geography", "Geography"), ("AgeBand", "Age band"), ("NumOfProducts", "Products held"),
                       ("Activity", "Activity"), ("Gender", "Gender")]:
        tt = tables[col].assign(**{col: tables[col][col].astype(str)}).sort_values("churn_rate", ascending=False)
        hi, lo = tt.iloc[0], tt.iloc[-1]
        eda_lines.append(f"- **{label}:** highest churn in *{hi[col]}* ({pct(hi.churn_rate)}), "
                         f"lowest in *{lo[col]}* ({pct(lo.churn_rate)}).")

    md = f"""# Results Summary - Customer Churn Prediction & Retention Strategy
*Auto-generated by `src/churn_pipeline.py`. Every number below comes from your run.*

## 1. Data
- {v['rows']:,} customers, {v['columns']} columns; {v['missing_values']} missing values; {v['duplicate_customers']} duplicate customer IDs.
- Overall churn rate: **{pct(v['churn_rate'])}** ({v['churned_customers']:,} churned customers) - an imbalanced target, handled with class weighting and stratified splits.

## 2. What the data says (EDA)
{chr(10).join(eda_lines)}

**Strongest churn flags (lift vs. average churn):**

{tbl(top_flags[['flag', 'customers', 'churn_rate', 'lift']], {'churn_rate': pct, 'lift': lambda x: f'{x:.2f}x'})}

## 3. Model comparison (5-fold stratified CV on 80% training data)
{tbl(comp, {'cv_roc_auc': lambda x: f'{x:.3f}', 'cv_roc_auc_std': lambda x: f'{x:.3f}', 'cv_pr_auc': lambda x: f'{x:.3f}'})}

**Selected model: {best}.** Decision threshold tuned to **{t['threshold']:.2f}** (max F1 on out-of-fold training predictions).

## 4. Held-out test performance (20% unseen data)
| Metric | Default threshold 0.50 | Tuned threshold {t['threshold']:.2f} |
|---|---|---|
| Precision | {pct(ev['default_0.50']['precision'])} | {pct(t['precision'])} |
| Recall | {pct(ev['default_0.50']['recall'])} | {pct(t['recall'])} |
| F1-score | {ev['default_0.50']['f1']:.3f} | {t['f1']:.3f} |
| Accuracy | {pct(ev['default_0.50']['accuracy'])} | {pct(t['accuracy'])} |

- **ROC-AUC: {ev['roc_auc']:.3f}** | PR-AUC: {ev['pr_auc']:.3f} (random baseline = {pct(v['churn_rate'])})
- At the tuned threshold the model catches **{t['tp']} of {t['tp'] + t['fn']}** test-set churners, with {t['fp']} false alarms.

**Top 5 churn drivers (permutation importance):** {', '.join(imp['feature'].head(5))}.

## 5. Customer segmentation (K-Means, k = {seg_info['k']}, chosen by silhouette score)
{tbl(seg_prof[['segment', 'customers', 'share', 'avg_age', 'avg_balance', 'avg_products', 'active_rate', 'churn_rate']],
     {'share': pct, 'avg_age': lambda x: f'{x:.0f}', 'avg_balance': lambda x: f'{x:,.0f}',
      'avg_products': lambda x: f'{x:.2f}', 'active_rate': pct, 'churn_rate': pct})}

Highest-risk segment: **{hi_seg.segment}** - {pct(hi_seg.share)} of customers with a {pct(hi_seg.churn_rate)} churn rate.

## 6. Targeting efficiency (out-of-fold risk scores on all customers)
{tbl(gains, {'top_pct_customers': pct, 'customers': lambda x: f'{x:,}', 'churners_captured': pct, 'lift': lambda x: f'{x:.2f}x'})}

Contacting the **top 20%** highest-risk customers reaches **{pct(g20.churners_captured)}** of all churners ({g20.lift:.1f}x better than random).

## 7. Illustrative business case
Assumptions (edit `ASSUMPTIONS` in the script): value per retained customer = {ASSUMPTIONS['value_per_retained_customer']:,}; cost per contact = {ASSUMPTIONS['cost_per_contact']:,}; retention success rate = {pct(ASSUMPTIONS['retention_success_rate'])}.

{tbl(bc, {'customers_contacted': lambda x: f'{x:,}', 'value_retained': lambda x: f'{x:,}', 'campaign_cost': lambda x: f'{x:,}',
          'net_benefit': lambda x: f'{x:,}', 'roi': lambda x: f'{x:.1f}x'})}

Targeting the High tier with the model reaches {bc_hi.churners_reached} churners versus {bc_rand.churners_reached} with random selection for the same budget.

## 8. Ready-to-use resume bullets (numbers from this run)
- Built a customer churn prediction model on {v['rows']:,} bank customers using Python (Pandas, Scikit-learn); compared Logistic Regression, Random Forest and Gradient Boosting, achieving **{ev['roc_auc']:.2f} ROC-AUC** and **{pct(t['recall'])} recall** on unseen data after threshold tuning.
- Segmented customers into {seg_info['k']} groups with K-Means and built High/Medium/Low risk tiers; targeting the top 20% highest-risk customers reaches **{pct(g20.churners_captured)} of churners** ({g20.lift:.1f}x lift over random outreach).
- Translated model output into a retention playbook - key churn drivers, segment-wise actions and an ROI-based campaign plan - with a prioritised customer target list for relationship managers.
"""
    path = out / "results_summary.md"
    path.write_text(md, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- Main
def run(data_path: str | Path, out_dir: str | Path = "reports", verbose: bool = True) -> dict:
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    log = print if verbose else (lambda *a, **k: None)

    df, v = load_and_validate(data_path)
    log(f"[1/7] Loaded {v['rows']:,} rows | churn rate {v['churn_rate']:.1%}")

    tables = churn_tables(df)
    plot_eda(tables, v["churn_rate"], fig_dir)
    log("[2/7] EDA charts saved")

    X, y = model_frame(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    models = candidate_models(X)
    comp = compare_models(models, X_tr, y_tr)
    best_name = comp.loc[0, "model"]
    fitted = {n: m.fit(X_tr, y_tr) for n, m in candidate_models(X).items()}
    best = fitted[best_name]
    thr = tune_threshold(candidate_models(X)[best_name], X_tr, y_tr)
    ev = evaluate(best, X_te, y_te, thr)
    plot_roc(fitted, X_te, y_te, fig_dir)
    plot_confusion(ev, fig_dir)
    log(f"[3/7] Best model: {best_name} | test ROC-AUC {ev['roc_auc']:.3f} | recall {ev['tuned']['recall']:.1%}")

    imp, _ = churn_drivers(best, X_te, y_te, fig_dir)
    log("[4/7] Churn drivers computed")

    segments, seg_prof, seg_info = segment_customers(df)
    plot_segments(seg_prof, v["churn_rate"], fig_dir)
    log(f"[5/7] {seg_info['k']} customer segments built")

    prob = risk_scores(candidate_models(X)[best_name], X, y)
    tiers = assign_tiers(prob)
    gains = gains_table(prob, y)
    plot_gains(prob, y, fig_dir)
    flags = churn_flags(df)
    tl = target_list(df, prob, tiers, segments, flags)
    bc = business_case(tl, v["churn_rate"])
    log("[6/7] Risk tiers, target list and business case ready")

    with pd.ExcelWriter(out / "retention_target_list.xlsx") as xw:
        tl.to_excel(xw, sheet_name="Target List", index=False)
        seg_prof.to_excel(xw, sheet_name="Segments", index=False)
        flags.to_excel(xw, sheet_name="Churn Flags", index=False)
        comp.to_excel(xw, sheet_name="Model Comparison", index=False)
        bc.to_excel(xw, sheet_name="Business Case", index=False)
    metrics = {"data": v, "best_model": best_name, "threshold": thr, "test": ev,
               "segments": seg_info, "gains": gains.to_dict(orient="records")}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    summary = write_summary(out, v, tables, comp, best_name, ev, imp, seg_prof, seg_info, gains, flags, bc)
    log(f"[7/7] Done -> {summary}")

    return {"df": df, "validation": v, "tables": tables, "comparison": comp, "best_name": best_name,
            "model": best, "threshold": thr, "evaluation": ev, "importance": imp, "segments": seg_prof,
            "segment_info": seg_info, "gains": gains, "flags": flags, "target_list": tl, "business_case": bc}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Customer churn prediction & retention strategy pipeline")
    ap.add_argument("--data", default="data/Churn_Modelling.csv")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    run(args.data, args.out)
