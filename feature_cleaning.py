import pandas as pd

prefix_map: dict[str, str] = {
    "Would you be willing to bring up a physical health issue with a potential employer in an interview?": "PH_Interview",
    "Would you bring up a mental health issue with a potential employer in an interview?": "MH_Interview",
    "Do you feel that being identified as a person with a mental health issue would hurt your career?": "Career_Impact",
    "Do you think that team members/co-workers would view you more negatively if they knew you suffered from a mental health issue?": "Coworker_Judge",
    "How willing would you be to share with friends and family that you have a mental illness?": "Share_Friends",
    "Do you have a family history of mental illness?": "Family_History",
    "Have you had a mental health disorder in the past?": "Past_Disorder",
    "Do you currently have a mental health disorder?": "Current_Disorder",
    "If you have a mental health issue, do you feel that it interferes with your work when being treated effectively?": "Interf_Treated",
    "If you have a mental health issue, do you feel that it interferes with your work when NOT being treated effectively?": "Interf_NotTreated",
    "Do you work remotely?": "Remote_Work",
    "What is your gender?": "Gender",
    "How many employees does your company or organization have?": "Org_Size",
    "Do you feel that your employer takes mental health as seriously as physical health?": "Employer_MH_Serious",
    "Would you feel comfortable discussing a mental health disorder with your direct supervisor(s)?": "Comfort_Supervisor",
    "Would you feel comfortable discussing a mental health disorder with your coworkers?": "Comfort_Coworkers",
    "Do you think that discussing a physical health issue with your employer would have negative consequences?": "PH_Neg_Consequences",
    "Do you think that discussing a mental health disorder with your employer would have negative consequences?": "MH_Neg_Consequences",
    "If a mental health issue prompted you to request a medical leave from work, asking for that leave would be:": "Leave_Request_Comfort",
    "Is your anonymity protected if you choose to take advantage of mental health or substance abuse treatment resources provided by your employer?": "Employer_Anonymity_Protect",
    "Does your employer offer resources to learn more about mental health concerns and options for seeking help?": "Employer_MH_Resources",
    "Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?": "Employer_MH_Discussion",
    "Does your employer provide mental health benefits as part of healthcare coverage?": "Employer_MH_Benefits",
    "Is your employer primarily a tech company/organization?": "Employer_Tech",
    "Have you heard of or observed negative consequences for co-workers who have been open about mental health issues in your workplace?": "Observed_MH_Neg_Consequences",
    "Have you observed or experienced an unsupportive or badly handled response to a mental health issue in your current or previous workplace?": "Observed_Unsupportive_Response",
    "Have you been diagnosed with a mental health condition by a medical professional?": "Diagnosed",
    "Which of the following best describes your work position?": "Work_Position",
    "What country do you live in?": "Country_Live",
    "What country do you work in?": "Country_Work",
    "Have you ever sought treatment for a mental health issue from a mental health professional?": "MH_Treatment_Pro",
    "What is your age?": "Age",
    "Do you know the options for mental health care available under your employer-provided coverage?": "Employer_Benefits_Awareness"
}

def rename_columns_with_prefix_map(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renames dataframe columns based on a provided prefix_map dictionary.

    Args:
        df: Input dataframe whose columns will be renamed.

    Returns:
        A dataframe with updated column names. Only columns found in prefix_map are renamed. All others remain unchanged.
    """
    # Create mapping only for matching columns that exist in df
    rename_dict = {col: prefix for col, prefix in prefix_map.items() if col in df.columns}

    # Apply column renaming
    df = df.rename(columns=rename_dict)

    return df


missing_impute_columns = [
    "Employer_Benefits_Awareness",
    "Observed_Unsupportive_Response"
]

def impute_missing_with_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing categorical values in selected survey columns with 'Missing'.

    Args:
        df: The input DataFrame after columns have been renamed.

    Returns:
        The DataFrame with missing values replaced by the label 'Missing' for the columns listed in missing_impute_columns.
    """

    for col in missing_impute_columns:
        df[col] = df[col].fillna("Missing")

    return df


def clean_gender(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize the gender column in the DataFrame by mappping free-text inputs to a defined set of categories.

    Args:
        df: DataFrame containing raw gender responses.

    Returns:
        DataFrame with a cleaned gender column.
    """

    # Apply mapping
    def map_gender(g):
        if pd.isna(g):
            return "Missing"
        g = str(g).strip().lower().replace(".", "").replace("|", "")
        if g in ["male","m", "man", "cis male", "male (cis)","cis man"]:
            return "Male"
        if g in ["female", "f", "fm","fem" ,"woman", "female/woman", "cis female","cisgender female", "cis woman", "cis-woman"]:
            return "Female"
        return "Nonbinary/Other"

    df["Gender"] = df["Gender"].apply(map_gender)

    return df


def impute_unrealistic_age_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and impute numeric Age feature.

    Applies:
    - Age outlier detection (<15 or >100)
    - Median imputation of Age

    Args:
        df: Raw survey DataFrame.

    Returns:
        DataFrame with cleaned Age column.
    """

    # Convert unrealistic ages to NaN
    df["Age"] = df["Age"].mask((df["Age"] < 15) | (df["Age"] > 100))

    # Impute missing ages with median age
    median_age = df["Age"].median()
    df["Age"] = df["Age"].fillna(median_age)

    return df