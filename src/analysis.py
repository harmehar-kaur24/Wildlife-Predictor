"""
analysis.py
-----------
Statistical analysis before modelling.

Always check the data carefully BEFORE fitting any model.
A model trained on correlated or imbalanced features gives misleading results.

Checks run:
    1. Class balance — are survived/not-survived roughly equal?
    2. Correlation matrix — which features move together?
    3. VIF — do any features contain redundant information?
    4. Survival rate by species and by month — domain insight
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")   # no display needed — saves files directly
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LinearRegression

# Consistent colour scheme throughout all plots
GREEN  = "#2ecc71"
RED    = "#e74c3c"
BLUE   = "#3498db"
ORANGE = "#f39c12"


def check_class_balance(y, save_path):
    """
    Check how balanced the survived/not-survived split is.

    Why does balance matter?
    If 90% of animals survived, a model that always predicts
    'survived' gets 90% accuracy — but is completely useless.
    We need to know the balance before interpreting any accuracy score.

    Args:
        y:         Target series (0 = died, 1 = survived).
        save_path: Where to save the plot.

    Returns:
        Dictionary with counts and percentages.
    """
    counts  = y.value_counts()
    percent     = (y.value_counts(normalize=True) * 100).round(1)

    summary = {
        "survived_n":   int(counts.get(1, 0)),
        "died_n":       int(counts.get(0, 0)),
        "survived_percent": float(percent.get(1, 0)),
        "died_percent":     float(percent.get(0, 0)),
    }

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        ["Did Not Survive", "Survived"],
        [summary["died_n"], summary["survived_n"]],
        color=[RED, GREEN], edgecolor="white", linewidth=1.5
    )
    for bar, p in zip(bars, [summary["died_percent"], summary["survived_percent"]]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"{p}%",
            ha="center", fontweight="bold"
        )
    ax.set_title("Class Balance: Survival Outcomes", fontweight="bold")
    ax.set_ylabel("Number of Animals")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    return summary

def plot_correlation_matrix(X, save_path):
    """
    Plot a heatmap of Pearson correlations between all features.

    We look for pairs with |r| > 0.7 — these suggest two features
    may be capturing the same information (redundancy).

    Args:
        X:         Feature matrix.
        save_path: Where to save the plot.
    """
    corr = X.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0, vmin=-1, vmax=1,
        ax=ax, linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Matrix", fontweight="bold", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    return corr


def compute_vif(X):
    """
    Compute Variance Inflation Factor (VIF) for each feature.

    What is VIF?
    VIF measures how much a feature's variance is inflated because
    of its correlation with other features. If two features are
    highly correlated, they're essentially measuring the same thing —
    which inflates coefficient standard errors in logistic regression
    and makes them unreliable.

    How we calculate it:
    For each feature i, we regress it against all other features
    using linear regression and get the R² score.
    VIF = 1 / (1 - R²)

    Interpretation:
        VIF < 5   → fine
        VIF 5-10  → moderate concern
        VIF > 10  → serious multicollinearity, consider removing

    Args:
        X: Feature matrix.

    Returns:
        DataFrame with columns: feature, VIF, concern.
    """
    results    = []
    X_arr      = X.values
    feat_names = list(X.columns)

    for i, name in enumerate(feat_names):
        # Regress feature i against all other features
        X_others = np.delete(X_arr, i, axis=1)
        y_i      = X_arr[:, i]

        reg = LinearRegression()
        reg.fit(X_others, y_i)
        r2  = reg.score(X_others, y_i)

        # Avoid division by zero if R² = 1 (perfect multicollinearity)
        if r2 >= 1.0:
            # If the features are identical, VIF is infinite
            vif = float("inf")
        else:
            # Standard formula: 1 divided by (1 minus R-squared)
            vif = 1.0 / (1.0 - r2)
            vif = round(vif, 3)
            
        if vif > 10:
            # Serious redundancy- feature should probably be removed.
            concern = "HIGH"
        elif vif > 5:
            # Some redundancy.
            concern = "MODERATE"
        else:
            # The feature is unique enough to keep.
            concern = "OK"
        
        results.append({"feature": name, "VIF": vif, "concern": concern}) # Add to the emoty df results

    return (pd.DataFrame(results)
              .sort_values("VIF", ascending=False)
              .reset_index(drop=True)) # Highest VIF eg most redundant at the top


def plot_survival_by_group(df, save_path):
    """
    Plot survival rates by species group and by intake month.

    This is exploratory analysis — before we touch any model, we want
    to visually confirm that our features actually relate to survival.
    If species didn't affect survival at all, it would be a weak feature.

    Args:
        df:        Cleaned + engineered DataFrame.
        save_path: Where to save the plot.
    """
    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    # Panel 1: survival rate by species group
    ax1 = fig.add_subplot(gs[0])
    by_species = (
        df.groupby("species_group")["survived"]
          .agg(["mean", "count"])
          .rename(columns={"mean": "rate", "count": "n"})
          .query("n >= 10")
          .sort_values("rate")
    )
    ax1.barh(by_species.index, by_species["rate"] * 100, color=BLUE, edgecolor="white")
    ax1.axvline(50, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.set_xlabel("Survival Rate (%)")
    ax1.set_title("Survival Rate by Species Group", fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel 2: monthly volume and survival rate
    ax2 = fig.add_subplot(gs[1])
    monthly = (
        df.groupby("intake_month")["survived"]
          .agg(["mean", "count"])
          .rename(columns={"mean": "rate", "count": "n"})
    )
    ax2.bar(monthly.index, monthly["n"], color="#bdc3c7", label="Intake volume")
    ax2b = ax2.twinx()
    ax2b.plot(monthly.index, monthly["rate"] * 100,
              color=GREEN, marker="o", linewidth=2, label="Survival %")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Number of Animals", color="#7f8c8d")
    ax2b.set_ylabel("Survival Rate (%)", color=GREEN)
    ax2.set_title("Monthly Intake & Survival Rate", fontweight="bold")
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(
        ["Jan","Feb","Mar","Apr","May","Jun",
         "Jul","Aug","Sep","Oct","Nov","Dec"],
        rotation=45
    )
    ax2.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Exploratory Analysis: What Affects Wildlife Survival?",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()