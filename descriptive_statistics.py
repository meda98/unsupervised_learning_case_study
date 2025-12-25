import pandas as pd
from feature_cleaning import rename_columns_with_prefix_map, clean_gender, impute_unrealistic_age_values

# Load dataset
df = pd.read_csv("mental-heath-in-tech-2016_20161114.csv", low_memory=False)

# Rename columns with prefixes
df = rename_columns_with_prefix_map(df)

# Cleaning of gender column
df = clean_gender(df)

# Outlier handling and imputation for Age
df = impute_unrealistic_age_values(df)

# ===============================
# Descriptive Statistics
# ===============================

# ---- AGE ----
print("### AGE ###")
print(df['Age'].describe())


# ---- GENDER ----
print("\n### GENDER ###")
print(df['Gender'].value_counts(dropna=False))
print("\nGender proportions:")
print(df['Gender'].value_counts(normalize=True, dropna=False))


# ---- COUNTRY_LIVE ----
print("\n### COUNTRY_LIVE ###")
print(df['Country_Live'].value_counts(dropna=False).head(5))  # top 5
print("\nCountry proportions:")
print(df['Country_Live'].value_counts(normalize=True, dropna=False).head(5))


# ---- PAST_DISORDER ----
print("\n### PAST_DISORDER ###")
print(df['Past_Disorder'].value_counts(dropna=False))
print("\nPast disorder proportions:")
print(df['Past_Disorder'].value_counts(normalize=True, dropna=False))


# ---- CURRENT_DISORDER ----
print("\n### CURRENT_DISORDER ###")
print(df['Current_Disorder'].value_counts(dropna=False))
print("\nCurrent disorder proportions:")
print(df['Current_Disorder'].value_counts(normalize=True, dropna=False))


# ---- SELF-EMPLOYED ----
self_emp_col = "Are you self-employed?"

print("\n### SELF-EMPLOYED ###")
print(df[self_emp_col].value_counts(dropna=False))
print("\nSelf-employed proportions:")
print(df[self_emp_col].value_counts(normalize=True, dropna=False))