"""
data_loader.py
--------------
Loads and cleans the Austin Animal Center Outcomes dataset.

Dataset source:
    https://data.austintexas.gov/Health-and-Community-Services/Austin-Animal-Center-Outcomes/9t4d-g238
    Download as CSV → save to data/austin_animal_center_outcomes.csv

What this file does:
    1. Loads the raw CSV
    2. Filters to wildlife only (Birds + Other animals)
    3. Cleans messy columns into usable formats
    4. Creates our binary target: did the animal survive? (1=yes, 0=no)
"""

import pandas as pd
import numpy as np


# The outcome types considered as "survived / successfully released"
# Everything else (Died, Euthanasia, Missing) = did not survive
SURVIVAL_OUTCOMES = {"Return to Owner", "Adoption", "Transfer", "Rto-Adopt", "Return To Owner"}

# We only want wildlife — not dogs and cats
WILDLIFE_TYPES = ["Bird", "Other"]


def load_raw_data(filepath):
    """
    Load the raw CSV from disk.

    Args:
        filepath: Path to the Austin Animal Center CSV.

    Returns:
        Raw DataFrame.

    Raises:
        FileNotFoundError: If the file doesn't exist at that path.
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"\nFile not found: {filepath}"
            f"\nDownload the dataset from:"
            f"\nhttps://data.austintexas.gov/Health-and-Community-Services/"
            f"Austin-Animal-Center-Outcomes/9t4d-g238"
            f"\nSave it to: data/austin_animal_center_outcomes.csv"
        )
    return df

"""
    Filter the raw DataFrame to only include wildlife (Birds + Other animals).
"""
def filter_to_wildlife(df):
    wildlife = df[df["animal_type"].isin(WILDLIFE_TYPES)].copy() #.copy() This is a crucial safety step. It tells pandas to create a brand-new object in memory. Avoids "SettingWithCopyWarning"
    wildlife.reset_index(drop=True, inplace=True)
    return wildlife

"""
    Convert age strings into a single numeric value in days.
    Model can understand that a 2-year-old animal is older than a 3-month-old one.
    age_str: Raw age string from the dataset.

    Returns NaN if unparseable.
    """
def parse_age_to_days(age_str):
    if not isinstance(age_str, str):
        return np.nan

    age_str = age_str.lower().strip()
    parts = age_str.split()

    if len(parts) < 2:
        return np.nan

    try:
        value = float(parts[0])
    except ValueError:
        return np.nan

    unit = parts[1]
    if "year" in unit:
        return value * 365
    elif "month" in unit:
        return value * 30
    elif "week" in unit:
        return value * 7
    elif "day" in unit:
        return value
    else:
        return np.nan

"""
    Simplify sex strings like 'Neutered Male', 'Spayed Female' into just 'Male', 'Female', or 'Unknown'.
"""
def clean_sex(sex_str):
    if not isinstance(sex_str, str):
        return "Unknown"
    s = sex_str.lower()
    # HAD TO FIX THIS BUG AS MALE CHECKED BEFORE FEMALE.
    if "female" in s:
        return "Female"
    elif "male" in s:
        return "Male"
    else:
        return "Unknown"

"""
    Group animals into broad species categories using Animal Type and Breed fields.

    Raw Breed field has thousands of unique
    values ('Rock Pigeon', 'Common Pigeon', 'Feral Pigeon' etc.)
    which is too many categories for a model to learn from.
"""
def assign_species_group(row):
    animal_type = str(row.get("animal_type", "")).lower()
    breed = str(row.get("breed", "")).lower()

    if animal_type == "bird":
        if any(t in breed for t in ["pigeon", "dove"]):
            return "Pigeon/Dove"
        elif any(t in breed for t in ["hawk", "owl", "eagle", "falcon", "raptor", "kite"]):
            return "Raptor"
        elif any(t in breed for t in ["duck", "goose", "swan", "heron"]):
            return "Waterfowl"
        else:
            return "Other Bird"
    else:
        if any(t in breed for t in ["raccoon", "opossum", "skunk", "fox", "deer", "bat"]):
            return breed.split("/")[0].strip().title()
        else:
            return "Other Wildlife"


def clean_data(df):
    """
    Clean the filtered wildlife DataFrame into analysis-ready format.

    Steps:
        1. Drop rows missing critical columns
        2. Create binary survival target (1 = survived, 0 = did not)
        3. Parse age into numeric days
        4. Extract intake month from date
        5. Clean sex column
        6. Assign species group

    Args:
        df: Filtered wildlife DataFrame.

    Returns:
        Cleaned DataFrame ready for feature engineering.
    """
    final_df = df.copy()

    # Drop rows missing the columns we need
    # List of columns that MUST have data for the ML
    required = ["outcome_type", "age_upon_outcome", "sex_upon_outcome", "datetime"]
    final_df.dropna(subset=required, inplace=True) # Delete any row that is missing data in those specific columns
    print(f"After dropna: {len(final_df):,}") # CHECK

    # Binary survival target
    # 1 = animal survived and was released/rehomed
    # 0 = animal died, was euthanised, or went missing
    final_df["survived"] = final_df["outcome_type"].apply(
        lambda x: 1 if x in SURVIVAL_OUTCOMES else 0
    )

    # Age in days
    final_df["age_days"] = final_df["age_upon_outcome"].apply(parse_age_to_days)
    final_df.dropna(subset=["age_days"], inplace=True)
    print(f"After age parse: {len(final_df):,}") # CHECK

    # Datetime check
    final_df["datetime"] = final_df["datetime"].str.replace(r'[+-]\d{2}:\d{2}$', '', regex=True) # Strip timezone info!!!!!!!!!!!!!!
    final_df["datetime"] = pd.to_datetime(final_df["datetime"], errors="coerce", utc = True) # Convert to datetime, coercing errors to NaT
    final_df.dropna(subset=["datetime"], inplace=True)
    final_df["intake_month"] = final_df["datetime"].dt.month
    print(f"After datetime parse: {len(final_df):,}") # CHECK

    # Cleaned sex 
    final_df["sex"] = final_df["sex_upon_outcome"].apply(clean_sex)

    # Species group
    final_df["species_group"] = final_df.apply(assign_species_group, axis=1)

    final_df.reset_index(drop=True, inplace=True)
    return final_df


def get_clean_dataset(filepath):
    """
    Full pipeline: load → filter to wildlife → clean.
    Entry point used by the rest of the project.
    """
    raw        = load_raw_data(filepath) # Path to the raw CSV
    wildlife   = filter_to_wildlife(raw)
    final      = clean_data(wildlife)
    return final
