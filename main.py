if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    from feature_cleaning import (rename_columns_with_prefix_map, impute_missing_with_label, 
                                  clean_gender, impute_unrealistic_age_values)
    from feature_conversion import convert_yes_no_to_binary, build_encoded_features
    from feature_selection import variance_threshold_select, drop_correlated_features
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    import matplotlib.pyplot as plt

    extra_numeric_binary_cols = [
        "Age",
        "Diagnosed",
        "Employer_Tech",
        "Observed_MH_Neg_Consequences",
        "MH_Treatment_Pro"
    ]

    # Load dataset
    df = pd.read_csv("mental-heath-in-tech-2016_20161114.csv", low_memory=False)

    # Remove self-employed respondents
    df = df[df["Are you self-employed?"] != 1]

    # Rename columns with prefixes
    df = rename_columns_with_prefix_map(df)

    # Convert Yes/No to binary
    df = convert_yes_no_to_binary(df)

    # Impute missing values in partially filled categorical columns with "Missing"
    df = impute_missing_with_label(df)

    # Cleaning of gender column
    df = clean_gender(df)

    # Outlier handling and imputation for Age
    df = impute_unrealistic_age_values(df)

    # One-hot encoding of categorical features
    encoded_features = build_encoded_features(df)
    
    # Add numeric/binary columns (already cleaned) to the encoded matrix
    X = pd.concat([encoded_features, df[extra_numeric_binary_cols]], axis=1)

    num_features = X.shape[1]
    print("\nNumber of features after concatenation:", num_features)

    # Remove near-constant features
    X_after_var = variance_threshold_select(X)

    # Remove highly correlated features
    X_final = drop_correlated_features(X_after_var)

    num_features_final = X_final.shape[1]
    print("\nNumber of features after feature selection:", num_features_final)

    # Standardize
    scaler = MinMaxScaler() 
    X_std = scaler.fit_transform(X_final)

    # PCA: retain components explaining ≥ 90% variance
    pca = PCA(n_components=0.90, svd_solver="full")
    X_pca = pca.fit_transform(X_std)

    # Create a DataFrame with loadings
    loadings = pd.DataFrame(
        pca.components_.T,
        columns=[f"PC{i+1}" for i in range(pca.n_components_)],
        index=X_final.columns
    )

    # Display top contributing features for first few components
    for i in range(2):  # first two PCs
        print(f"\nTop loadings for PC{i+1}:")
        pc = loadings.iloc[:, i]
        top = pc.reindex(pc.abs().sort_values(ascending=False).head(10).index)
        print(top)

    print("\nPCA components retained:", pca.n_components_)
    print("Explained variance ratio (first 10):", np.round(pca.explained_variance_ratio_[:10], 4))
    print("Cumulative explained variance:", np.round(np.cumsum(pca.explained_variance_ratio_)[-1], 4))

    # Elbow & Silhouette over k
    range_k = range(2, 10)
    inertias = []
    silhouettes = []

    for k in range_k:
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X_pca)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X_pca, labels))

    # Elbow plot
    plt.figure(figsize=(6, 4))
    plt.plot(range_k, inertias, marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method")
    plt.show()

    # Silhouette plot
    plt.figure(figsize=(6, 4))
    plt.plot(range_k, silhouettes, marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.title("Average Silhouette Scores")
    plt.show()

    print("\nk, silhouette:", list(zip(range_k, np.round(silhouettes, 3))))

    # Choose number of clusters
    k_optimal = 3
    kmeans = KMeans(n_clusters=k_optimal, random_state=42)
    cluster_labels = kmeans.fit_predict(X_pca)

    # Create a scatter plot of the first two principal components
    scatter = plt.scatter(X_pca[:, 0],X_pca[:, 1],c=cluster_labels,cmap="Accent")
    plt.xlabel("PC1: Mental-Health History & Experience")
    plt.ylabel("PC2: Workplace Openness & Support")
    plt.title("Clusters in PCA space")

    # Create legend from scatter
    legend1 = plt.legend(*scatter.legend_elements(),title="Clusters")

    # Add the legend to the current axes
    plt.gca().add_artist(legend1)

    # Display the plot
    plt.show()

    # Restore DataFrame structure after scaling (due to Age)
    X_std_df = pd.DataFrame(X_std, columns=X_final.columns, index=X_final.index)

    # Attach cluster labels to data
    X_clustered = X_std_df.copy()
    X_clustered["Cluster"] = cluster_labels

    # Cluster sizes
    print("\nCluster sizes:")
    for c, n in X_clustered["Cluster"].value_counts().sort_index().items():
        print(f"Cluster {c}: {n}")

    # Profiling: mean feature values by cluster
    cluster_means = X_clustered.groupby("Cluster").mean(numeric_only=True)

    # Compute variability across clusters
    feature_variability = cluster_means.std().sort_values(ascending=False)

    # Order features by variability
    all_features_sorted = feature_variability.index.tolist()
    all_features_df = cluster_means.loc[:, all_features_sorted]

    # Export cluster profiles
    all_features_df.to_excel("cluster_feature_variability.xlsx", index=True)