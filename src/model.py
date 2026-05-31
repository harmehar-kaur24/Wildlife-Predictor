"""
model.py
--------
Trains and evaluates two models to predict wildlife survival:
    1. Logistic Regression
    2. Random Forest

Also handles:
    - Train/test splitting
    - Cross validation
    - Plotting results
    - Saving the best model to disk
"""

import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)

# Fixed random seed so results are reproducible every time you run
RANDOM_STATE = 42


def split_data(x, y):
    """
    Split data into 80% training and 20% test.

    We use stratify=y to make sure both splits have the same
    ratio of survived/died as the full dataset.
    Without this, by random chance we could get a test set
    with a very different survival rate.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        x, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )
    return x_train, x_test, y_train, y_test


def train_logistic_regression(X_train, y_train):
    """
    Train a logistic regression model.

    Logistic regression uses the sigmoid function to always
    output a number between 0 and 1.

    penalty='l2' adds regularisation — this penalises very large
    coefficients and helps prevent overfitting.
    """
    model = LogisticRegression(
        penalty="l2",
        max_iter=1000,
        class_weight="balanced", # From the diagram
        random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, Y_train):
    """
    Train a Random Forest model.

    A Random Forest builds 200 decision trees, each trained on
    a random sample of the training data. The final prediction
    is a majority vote across all 200 trees.
    """
    model = RandomForestClassifier(
        n_estimators=200, # defines the number of decision trees in a Random Forest. More trees usually lead to a more stable model
        max_depth=8, # how many "questions" a single tree can ask before it has to make a final guess. Stops trees from growing deep enough to memorise individual training examples
        min_samples_leaf=10, # no rule is based on fewer than 10 animals
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model.fit(X_train, Y_train)
    return model


def evaluate_model(model, X_test, Y_test, model_name):
    """
    Evaluate a trained model on the test set.

    Returns accuracy, AUC-ROC, and F1 scores.

    AUC-ROC measures how well the model separates survivors
    from non-survivors regardless of class balance.
    AUC = 0.5 means random guessing. AUC = 1.0 means perfect.
    """
    Y_pred  = model.predict(X_test)
    Y_proba = model.predict_proba(X_test)[:, 1]
    report  = classification_report(Y_test, Y_pred, output_dict=True)

    metrics = {
        "model":         model_name,
        "accuracy":      round(report["accuracy"], 4),
        "auc_roc":       round(roc_auc_score(Y_test, Y_proba), 4),
        "f1_survived":   round(report["1"]["f1-score"], 4),
        "f1_died":       round(report["0"]["f1-score"], 4),
    }
    return metrics


def cross_validate_model(model, X, y, model_name):
    # Run 5-fold cross validation.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    scores = cross_val_score(
        model, X, y,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1
    )
    return {
        "model":       model_name,
        "cv_auc_mean": round(scores.mean(), 4),
        "cv_auc_std":  round(scores.std(), 4),
        "cv_scores":   [round(s, 4) for s in scores],
    }


def plot_results(lr_model, rf_model, lr_metrics, rf_metrics,
                 lr_cv, rf_cv, X_test_scaled, X_test,
                 y_test, feature_names, save_path):
    """
    Generate 6 visualisation panels and save as one image:
        1. Confusion matrix for Logistic Regression
        2. Confusion matrix for Random Forest
        3. ROC curves for both models
        4. Bar chart comparing metrics
        5. Cross validation scores across folds
        6. Random Forest feature importances
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.subplots_adjust(hspace=0.45, wspace=0.35)

    # ── Panel 1: Confusion matrix — Logistic Regression ──────────────────────
    cm_lr = confusion_matrix(y_test, lr_model.predict(X_test_scaled))
    ConfusionMatrixDisplay(
        cm_lr, display_labels=["Died", "Survived"]
    ).plot(ax=axes[0][0], colorbar=False, cmap="Blues")
    axes[0][0].set_title("Logistic Regression\nConfusion Matrix", fontweight="bold")

    # ── Panel 2: Confusion matrix — Random Forest ─────────────────────────────
    cm_rf = confusion_matrix(y_test, rf_model.predict(X_test))
    ConfusionMatrixDisplay(
        cm_rf, display_labels=["Died", "Survived"]
    ).plot(ax=axes[0][1], colorbar=False, cmap="Greens")
    axes[0][1].set_title("Random Forest\nConfusion Matrix", fontweight="bold")

    # ── Panel 3: ROC curves ───────────────────────────────────────────────────
    for model, X, name, color in [
        (lr_model, X_test_scaled, "Logistic Regression", "#3498db"),
        (rf_model, X_test,        "Random Forest",       "#2ecc71"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X)[:, 1])
        auc = roc_auc_score(y_test, model.predict_proba(X)[:, 1])
        axes[0][2].plot(fpr, tpr, color=color, lw=2,
                        label=f"{name} (AUC={auc:.3f})")
    axes[0][2].plot([0,1], [0,1], "k--", lw=1, alpha=0.4, label="Random")
    axes[0][2].set_xlabel("False Positive Rate")
    axes[0][2].set_ylabel("True Positive Rate")
    axes[0][2].set_title("ROC Curves", fontweight="bold")
    axes[0][2].legend(fontsize=8)

    # ── Panel 4: Metric comparison ────────────────────────────────────────────
    metrics_list = ["accuracy", "auc_roc", "f1_survived", "f1_died"]
    x = np.arange(len(metrics_list))
    w = 0.35
    axes[1][0].bar(x - w/2, [lr_metrics[m] for m in metrics_list], w,
                   label="Logistic Regression", color="#3498db", alpha=0.85)
    axes[1][0].bar(x + w/2, [rf_metrics[m] for m in metrics_list], w,
                   label="Random Forest", color="#2ecc71", alpha=0.85)
    axes[1][0].set_xticks(x)
    axes[1][0].set_xticklabels(
        ["Accuracy", "AUC-ROC", "F1 Survived", "F1 Died"], rotation=15
    )
    axes[1][0].set_ylim(0, 1)
    axes[1][0].set_title("Model Performance Comparison", fontweight="bold")
    axes[1][0].legend(fontsize=8)

    # ── Panel 5: Cross validation fold scores ─────────────────────────────────
    for cv_res, color, label in [
        (lr_cv, "#3498db", "Logistic Reg"),
        (rf_cv, "#2ecc71", "Random Forest"),
    ]:
        folds = range(1, len(cv_res["cv_scores"]) + 1)
        axes[1][1].plot(
            folds, cv_res["cv_scores"],
            marker="o", color=color,
            label=f"{label} (mean={cv_res['cv_auc_mean']:.3f})"
        )
    axes[1][1].set_xlabel("Fold")
    axes[1][1].set_ylabel("AUC-ROC")
    axes[1][1].set_title("Cross Validation Stability", fontweight="bold")
    axes[1][1].legend(fontsize=8)
    axes[1][1].set_ylim(0.4, 1.0)

    # ── Panel 6: Random Forest feature importances ────────────────────────────
    fi = pd.DataFrame({
        "feature":    feature_names,
        "importance": rf_model.feature_importances_
    }).sort_values("importance")

    axes[1][2].barh(
        fi["feature"], fi["importance"],
        color="#3498db", edgecolor="white"
    )
    axes[1][2].set_title("Feature Importances\n(Random Forest)", fontweight="bold")
    axes[1][2].set_xlabel("Mean decrease in Gini impurity")

    plt.suptitle("Wildlife Survival Predictor — Model Evaluation",
                 fontsize=15, fontweight="bold")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_model(model, scaler, feature_columns):
    """
    Save the trained model, scaler, and feature column names to disk.

    Save three files:
        model.pkl          — the trained model itself
        scaler.pkl         — the fitted scaler from training
        feature_columns.pkl — the list of feature names in order

    When a new prediction comes in via the website, must transform the input in exactly the same way as
    the training data was transformed.

    pickle is Python's built-in way of saving objects to disk.
    """
    with open("data/model.pkl",           "wb") as f: pickle.dump(model,           f)
    with open("data/scaler.pkl",          "wb") as f: pickle.dump(scaler,          f)
    with open("data/feature_columns.pkl", "wb") as f: pickle.dump(feature_columns, f)