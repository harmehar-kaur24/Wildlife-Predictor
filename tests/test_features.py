"""
tests/test_features.py
----------------------
Unit tests for data cleaning and feature engineering.

Run with:
    python -m pytest tests/ -v
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import parse_age_to_days, clean_sex, assign_species_group
from src.features import encode_month_cyclically, engineer_features, get_feature_matrix, FEATURE_COLUMNS


# Make a synthetic DataFrame with all the necessary columns for testing feature engineering
def make_clean_df(n=30):
    np.random.seed(42)
    return pd.DataFrame({
        "age_days":      np.random.uniform(1, 500, n),
        "intake_month":  np.random.randint(1, 13, n),
        "sex":           np.random.choice(["Male","Female","Unknown"], n),
        "species_group": np.random.choice(
            ["Pigeon/Dove","Raptor","Waterfowl","Other Bird","Other Wildlife"], n),
        "survived":      np.random.randint(0, 2, n),
    })


# Test for age conversions
class TestParseAgeToDays:
    # Test for 2 years
    def test_years(self):
        assert parse_age_to_days("2 years") == pytest.approx(730.0)
    # Test for 3 months
    def test_months(self):
        assert parse_age_to_days("3 months") == pytest.approx(90.0)
    # Test for 2 weeks
    def test_weeks(self):
        assert parse_age_to_days("2 weeks") == pytest.approx(14.0)
    # Test for 5 days
    def test_days(self):
        assert parse_age_to_days("5 days") == pytest.approx(5.0)
    # Test for if unknown (although not an option in dropdown)
    def test_invalid_returns_nan(self):
        assert np.isnan(parse_age_to_days("unknown"))
    # Test for None
    def test_none_returns_nan(self):
        assert np.isnan(parse_age_to_days(None))
    # Test for 3 months
    def test_singular_year(self):
        assert parse_age_to_days("1 year") == pytest.approx(365.0)


# Test for sex column
class TestCleanSex:
    def test_neutered_male(self):
        assert clean_sex("Neutered Male") == "Male"

    def test_intact_female(self):
        assert clean_sex("Intact Female") == "Female"

    def test_spayed_female(self):
        assert clean_sex("Spayed Female") == "Female"

    def test_unknown(self):
        assert clean_sex("Unknown") == "Unknown"

    def test_none(self):
        assert clean_sex(None) == "Unknown"


# Test for assigning groups
class TestAssignSpeciesGroup:
    def _row(self, animal_type, breed):
        return pd.Series({"animal_type": animal_type, "breed": breed})

    def test_pigeon(self):
        assert assign_species_group(self._row("bird", "rock pigeon")) == "Pigeon/Dove"

    def test_hawk(self):
        assert assign_species_group(self._row("bird", "red-tailed hawk")) == "Raptor"

    def test_duck(self):
        assert assign_species_group(self._row("bird", "mallard duck")) == "Waterfowl"

    def test_unknown_bird(self):
        assert assign_species_group(self._row("bird", "unknown")) == "Other Bird"

    def test_raccoon(self):
        assert assign_species_group(self._row("other", "raccoon")) == "Raccoon"


# Test for assigning month
class TestMonthEncoding:
    def test_correct_columns(self):
        result = encode_month_cyclically(pd.Series([1, 6, 12]))
        assert set(result.columns) == {"intake_month_sin", "intake_month_cos"}

    def test_dec_to_jan(self):
        """Key property: Dec and Jan should be close in cyclical space."""
        result = encode_month_cyclically(pd.Series([1, 12]))
        jan_sin, dec_sin = result["intake_month_sin"].iloc[0], result["intake_month_sin"].iloc[1]
        jan_cos, dec_cos = result["intake_month_cos"].iloc[0], result["intake_month_cos"].iloc[1]
        distance = np.sqrt((jan_sin-dec_sin)**2 + (jan_cos-dec_cos)**2)
        assert distance < 0.6, "Dec and Jan should be close in cyclical encoding"


# Test for 
class TestEngineerFeatures:
    def test_all_feature_columns_present(self):
        df = engineer_features(make_clean_df())
        for col in FEATURE_COLUMNS:
            assert col in df.columns, f"Missing: {col}"

    # Scans final feature matrix for any "NaN" or empty values
    def test_no_nulls(self):
        df = engineer_features(make_clean_df())
        X, y = get_feature_matrix(df)
        assert X.isnull().sum().sum() == 0

    # If all boolean is actually boolean
    def test_binary_flags_are_binary(self):
        df = engineer_features(make_clean_df())
        for col in ["is_male","is_female","is_juvenile","is_summer",
                    "is_pigeon_dove","is_raptor","is_waterfowl","is_other_bird"]:
            assert set(df[col].unique()).issubset({0,1}), f"{col} is not binary"

    def test_target_is_binary(self):
        df = engineer_features(make_clean_df())
        _, y = get_feature_matrix(df)
        assert set(y.unique()).issubset({0, 1})

    # A record cannot be both male and female
    def test_male_female_mutually_exclusive(self):
        df = engineer_features(make_clean_df())
        both = (df["is_male"] == 1) & (df["is_female"] == 1)
        assert not both.any()

    # Animals under 90 days should be juvenile.
    def test_juvenile_threshold(self):
        df = make_clean_df(20)
        df["age_days"] = [50.0]*10 + [200.0]*10
        result = engineer_features(df)
        assert result.iloc[0]["is_juvenile"] == 1
        assert result.iloc[10]["is_juvenile"] == 0
