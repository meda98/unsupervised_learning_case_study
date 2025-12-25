import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold

def variance_threshold_select(
    X: pd.DataFrame,
    threshold: float = 0.05,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Drop near-constant features using a variance threshold and report removed columns.

    Args:
        X: Numeric feature matrix.
        threshold: Remove columns with variance <= threshold (default 0.05).

    Returns:
        X_reduced
    """

    # Store original feature list
    original_cols = X.columns.tolist()

    # Apply variance threshold (remove near-constant features)
    selector = VarianceThreshold(threshold=threshold)
    X_reduced = selector.fit_transform(X)

    # Keep only selected columns
    retained_cols = X.columns[selector.get_support()].tolist()

    # Determine dropped (low-variance) columns
    dropped_cols = [col for col in original_cols if col not in retained_cols]

    # Convert result back to DataFrame
    X_reduced = pd.DataFrame(X_reduced, columns=retained_cols, index=X.index)

    # Reporting removed columns
    print("\nLow-variance columns removed:")
    if dropped_cols:
        for col in dropped_cols:
            print(f" - {col}")
    else:
        print(" (none)")

    num_features_dropped_var = len(dropped_cols)
    print("\nNumber of features dropped based on variance:", num_features_dropped_var)

    return X_reduced


def drop_correlated_features(
    X: pd.DataFrame,
    corr_threshold: float = 0.85,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Drop columns that are highly linearly correlated with any other column and report removed columns.

    Args:
        X: Numeric feature matrix.
        corr_threshold: Absolute Pearson correlation cutoff (default 0.85).

    Returns:
        X_final
    """

    # Compute correlation matrix on reduced feature set
    corr_matrix = X.corr().abs()

    # Create matrix mask to ignore lower triangle + diagonal
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    # Columns to drop: any feature with correlation > threshold
    dropped_cols = [
        column for column in upper_triangle.columns
        if any(upper_triangle[column] > corr_threshold)
    ]

    # Drop redundant columns
    X_final = X.drop(columns=dropped_cols) if dropped_cols else X

    # Reporting removed columns
    print("\nHighly correlated columns removed:")
    if dropped_cols:
        for col in dropped_cols:
            print(f" - {col}")
    else:
        print(" (none)")
    
    num_features_dropped_corr = len(dropped_cols)
    print("\nNumber of features dropped based on correlation:", num_features_dropped_corr)

    return X_final