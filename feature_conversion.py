import pandas as pd

# Columns with Yes/No responses that should be converted to binary
yes_no_columns = [
    "Diagnosed",
    "Observed_MH_Neg_Consequences"
]

def convert_yes_no_to_binary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert Yes/No columns into binary 1/0 values.

    Args:
        df: The input DataFrame containing Yes/No columns defined in yes_no_columns.

    Returns:
        The DataFrame with specified Yes/No columns converted to binary integer values.
    """

    for col in yes_no_columns:
        df[col] = df[col].map({"Yes": 1, "No": 0}).astype("Int64")

    return df


# Country → Region mapping used for region features
region_map: dict[str, str] = {
    # North America
    "United States of America": "North_America",
    "Canada": "North_America",
    "Mexico": "North_America",
    "Guatemala": "North_America",
    "Costa Rica": "North_America",

    # South America
    "Brazil": "South_America",
    "Argentina": "South_America",
    "Colombia": "South_America",
    "Chile": "South_America",
    "Ecuador": "South_America",
    "Venezuela": "South_America",

    # Europe
    "Austria": "Europe",
    "Belgium": "Europe",
    "Bosnia and Herzegovina": "Europe",
    "Bulgaria": "Europe",
    "Czech Republic": "Europe",
    "Denmark": "Europe",
    "Estonia": "Europe",
    "Finland": "Europe",
    "France": "Europe",
    "Germany": "Europe",
    "Greece": "Europe",
    "Hungary": "Europe",
    "Ireland": "Europe",
    "Italy": "Europe",
    "Lithuania": "Europe",
    "Netherlands": "Europe",
    "Norway": "Europe",
    "Poland": "Europe",
    "Portugal": "Europe",
    "Romania": "Europe",
    "Russia": "Europe",
    "Serbia": "Europe",
    "Slovakia": "Europe",
    "Spain": "Europe",
    "Sweden": "Europe",
    "Switzerland": "Europe",
    "United Kingdom": "Europe",

    # Asia
    "Afghanistan": "Asia",
    "Bangladesh": "Asia",
    "Brunei": "Asia",
    "China": "Asia",
    "India": "Asia",
    "Iran": "Asia",
    "Israel": "Asia",
    "Japan": "Asia",
    "Pakistan": "Asia",
    "Taiwan": "Asia",
    "Turkey": "Asia",
    "Vietnam": "Asia",

    # Oceania
    "Australia": "Oceania",
    "New Zealand": "Oceania",

    # Middle East
    "United Arab Emirates": "Middle_East",

    # Africa
    "Algeria": "Africa",
    "South Africa": "Africa",

    # Other / unknown values
    "Other": "Other"
}

# Categorical columns to one-hot encode
ohe_base_columns: tuple[str, ...] = (
    "PH_Interview",
    "MH_Interview",
    "Career_Impact",
    "Coworker_Judge",
    "Share_Friends",
    "Family_History",
    "Past_Disorder",
    "Current_Disorder",
    "Interf_Treated",
    "Interf_NotTreated",
    "Remote_Work",
    "Gender",
    "Org_Size",
    "Employer_MH_Serious",
    "Comfort_Supervisor",
    "Comfort_Coworkers",
    "PH_Neg_Consequences",
    "MH_Neg_Consequences",
    "Leave_Request_Comfort",
    "Employer_Anonymity_Protect",
    "Employer_MH_Resources",
    "Employer_MH_Discussion",
    "Employer_MH_Benefits",
    "Observed_Unsupportive_Response",
    "Employer_Benefits_Awareness"
)

def build_encoded_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a numeric feature matrix from the renamed survey dataset.

    Steps performed:
      - One-hot encode selected categorical columns listed in ohe_base_columns.
      - Multi-hot encode the pipe-separated 'Work_Position' column.
      - Map countries to regions for 'Country_Live' and 'Country_Work' and one-hot encode regions.

    Args:
        df: DataFrame after renaming and preliminary cleaning.

    Returns:
        A DataFrame of numeric features suitable for modeling.
    """
    pieces: list[pd.DataFrame] = []

    # One-hot encode selected categorical columns
    for col in ohe_base_columns:
        pieces.append(pd.get_dummies(df[col], prefix=col))

    # Multi-hot encode work position (pipe-separated values)
    roles = df["Work_Position"].fillna("").str.get_dummies(sep="|")
    roles.columns = [
        "Work_Position_" + c.strip().replace(" ", "_").replace("/", "_").replace("-", "_")
        for c in roles.columns
    ]
    pieces.append(roles)

    # Country → Region mapping and one-hot encode regions
    for src_col, prefix in (("Country_Live", "Region_Live"), ("Country_Work", "Region_Work")):
        mapped = df[src_col].map(region_map)
        pieces.append(pd.get_dummies(mapped, prefix=prefix))

    # Concatenate all engineered pieces
    encoded_features = pd.concat(pieces, axis=1)

    return encoded_features