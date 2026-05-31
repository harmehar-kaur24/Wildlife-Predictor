"""
main.py
-------
Wildlife Survival Predictor — Main Pipeline

The practical application: a rescue assistant website could use this
model to show users a survival probability for their animal, helping
them understand urgency and motivating them to get help quickly.

Dataset
-------
Austin Animal Center Outcomes (public domain, ~140,000 records):
https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Outcomes/9t4d-g238

Download as CSV → save to: data/austin_animal_center_outcomes.csv

Usage
-----
    python main.py
"""

import sys
import pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import get_clean_dataset
from src.features import engineer_features, get_feature_matrix, scale_features, FEATURE_COLUMNS
from src.analysis import check_class_balance, compute_vif, plot_correlation_matrix, plot_survival_by_group
from src.model import (
    split_data,
    train_logistic_regression,
    train_random_forest,
    evaluate_model,
    cross_validate_model,
    plot_results,
)

DATA_PATH  = "data/austin_animal_center_outcomes.csv"
PLOTS_DIR  = Path("plots")


def step(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


def main():
    PLOTS_DIR.mkdir(exist_ok=True)

    # -- STEP 1: LOAD & CLEAN --
    df = get_clean_dataset(DATA_PATH)
    print(f"Records loaded:  {len(df):,} wildlife animals")
    print(f"Survived:        {df['survived'].sum():,} ({df['survived'].mean()*100:.1f}%)")
    print(f"Did not survive: {(df['survived']==0).sum():,} ({(1-df['survived'].mean())*100:.1f}%)")
    print(f"\n  Species breakdown:")
    print(df["species_group"].value_counts().to_string())

    # -- STEP 2: FEATURE ENGINEERING --    step("2. Feature Engineering")
    df = engineer_features(df)
    X, y = get_feature_matrix(df)
    print(f"  Feature matrix: {X.shape[0]:,} samples × {X.shape[1]} features")
    print(f"  Features: {list(X.columns)}")

    # -- STEP 3: STATISTICAL ANALYSIS --
    # 3a. Class balance
    balance = check_class_balance(y, save_path=str(PLOTS_DIR / "class_balance.png"))
    print(f"  Survived: {balance['survived_percent']}%  |  Died: {balance['died_percent']}%")
    if abs(balance['survived_percent'] - 50) > 20:
        print(f"Imbalanced classes- use class_weight='balanced' in models")
    else:
        print(f"Classes reasonably balanced")

    # 3b. Correlation matrix
    plot_correlation_matrix(X, save_path=str(PLOTS_DIR / "correlation_matrix.png"))
    corr = X.corr()
    high_corr = [
        (c1, c2, round(corr.loc[c1,c2], 3))
        for c1 in corr.columns for c2 in corr.columns
        if c1 < c2 and abs(corr.loc[c1,c2]) > 0.7
    ]
    if high_corr:
        print(f"\nHighly correlated pairs:")
        for c1, c2, r in high_corr:
            print(f"    {c1} ↔ {c2}: r={r}")
    else:
        print(f"\nNo highly correlated feature pairs")

    # 3c. VIF
    print(f"\n  Variance Inflation Factors:")
    vif = compute_vif(X)
    print(vif.to_string(index=False))
    if (vif["concern"] != "OK").any():
        print(f"\nSome features show multicollinearity — check VIF table above")
    else:
        print(f"\nAll VIF scores acceptable")

    # 3d. Survival by group
    plot_survival_by_group(df, save_path=str(PLOTS_DIR / "survival_by_group.png"))
    print(f"\nExploratory plots saved to plots/")

    # -- STEP 4: TRAIN/TEST DATA SPLITTING --
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # -- STEP 5: TRAINING --
    lr_model = train_logistic_regression(X_train_s, y_train)
    rf_model = train_random_forest(X_train, y_train)

    # -- STEP 6: EVALUATION --
    lr_metrics = evaluate_model(lr_model, X_test_s, y_test, "Logistic Regression")
    rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # -- STEP 7: CROSS VALIDATION --
    lr_cv = cross_validate_model(lr_model, X_train_s, y_train, "Logistic Regression")
    rf_cv = cross_validate_model(rf_model, X_train,   y_train, "Random Forest")

    print(f"  Logistic Regression: AUC = {lr_cv['cv_auc_mean']:.4f} ± {lr_cv['cv_auc_std']:.4f}")
    print(f"    Folds: {lr_cv['cv_scores']}")
    print(f"  Random Forest:       AUC = {rf_cv['cv_auc_mean']:.4f} ± {rf_cv['cv_auc_std']:.4f}")
    print(f"    Folds: {rf_cv['cv_scores']}")

    # -- STEP 8: MAKING PLOTS --
    step("8. Generating Visualisations")
    plot_results(
        lr_model, rf_model, lr_metrics, rf_metrics, lr_cv, rf_cv,
        X_test_s, X_test, y_test,
        FEATURE_COLUMNS,
        save_path=str(PLOTS_DIR / "full_results.png")
    )
    print(f"Plots saved to plots/")

    # -- STEP 9: SELECTING THE BEST MODEL --
    # Compare the AUC-ROC scores (the accuracy metric)
    if rf_metrics["auc_roc"] >= lr_metrics["auc_roc"]:
        # If Random Forest performed better or equal:
        best_model = rf_model
        best_name  = "Random Forest"
        best_auc   = rf_metrics["auc_roc"]
    else:
        # Otherwise, Logistic Regression:
        best_model = lr_model
        best_name  = "Logistic Regression"
        best_auc   = lr_metrics["auc_roc"]

    print(f"Winner: {best_name} with AUC of {best_auc:.4f}")

    # -- STEP 10: SAVING SELECTED MODEL --
    # Save model, scaler, and feature column list
    # The scaler and feature columns are needed so app.py can encode
    # new inputs in exactly the same way as the training data
    with open("data/model.pkl", "wb") as f: 
        pickle.dump(best_model,      f)
    with open("data/scaler.pkl", "wb") as f: 
        pickle.dump(scaler,           f)
    with open("data/feature_columns.pkl", "wb") as f: 
        pickle.dump(list(X.columns), f)

    print("Success: Model and assets saved to /data folder.")


if __name__ == "__main__":
    main()
