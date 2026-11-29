
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def show_clustering(df):

    st.title("Wine Clustering")

    st.write(
        "Pengelompokan wine berdasarkan kemiripan "
        "karakteristik kimia menggunakan K-Means."
    )

    st.divider()

    # 1. Menentukan variabel clustering
    features = df.drop(
        columns=["target", "class_name"]
    ).columns.tolist()

    X = df[features]

    # 2. Standardisasi data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Pengaturan jumlah cluster
    st.subheader("Model Configuration")

    k = st.slider(
        "Number of Clusters (K)",
        min_value=2,
        max_value=10,
        value=3,
        step=1
    )

    # 4. Membuat dan melatih model K-Means
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    clusters = model.fit_predict(X_scaled)

    # 5. Menambahkan hasil clustering
    result_df = df.copy()

    result_df["cluster"] = clusters

    result_df["cluster_name"] = (
        "Cluster " +
        result_df["cluster"].astype(str)
    )

    # 6. Evaluasi model
    silhouette = silhouette_score(
        X_scaled,
        clusters
    )

    inertia = model.inertia_

    st.subheader("Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Samples", len(df))
    col2.metric("Clusters", k)
    col3.metric(
        "Silhouette Score",
        f"{silhouette:.4f}"
    )
    col4.metric(
        "Inertia",
        f"{inertia:.2f}"
    )

    st.divider()

    # 7. Reduksi dimensi menggunakan PCA
    pca = PCA(n_components=2)

    X_pca = pca.fit_transform(X_scaled)

    centroid_pca = pca.transform(
        model.cluster_centers_
    )

    visualization_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Cluster": result_df["cluster_name"]
    })

    # 8. Visualisasi clustering
    st.subheader("Cluster Visualization")

    fig_cluster = px.scatter(
        visualization_df,
        x="PC1",
        y="PC2",
        color="Cluster",
        title="K-Means Clustering with PCA",
        opacity=0.8
    )

    fig_cluster.add_trace(
        go.Scatter(
            x=centroid_pca[:, 0],
            y=centroid_pca[:, 1],
            mode="markers",
            name="Centroid",
            marker=dict(
                symbol="x",
                size=16,
                color="red",
                line=dict(width=2)
            )
        )
    )

    st.plotly_chart(
        fig_cluster,
        width="stretch"
    )

    explained_variance = (
        pca.explained_variance_ratio_.sum()
    )

    st.caption(
        f"PCA explained variance: "
        f"{explained_variance:.2%}"
    )

    st.divider()

    # 9. Distribusi jumlah cluster
    st.subheader("Cluster Distribution")

    cluster_counts = (
        result_df["cluster_name"]
        .value_counts()
        .sort_index()
        .rename_axis("Cluster")
        .reset_index(name="Total")
    )

    col1, col2 = st.columns(2)

    with col1:

        fig_pie = px.pie(
            cluster_counts,
            names="Cluster",
            values="Total",
            hole=0.5,
            title="Cluster Proportion"
        )

        st.plotly_chart(
            fig_pie,
            width="stretch"
        )

    with col2:

        fig_bar = px.bar(
            cluster_counts,
            x="Cluster",
            y="Total",
            color="Cluster",
            text_auto=True,
            title="Samples per Cluster"
        )

        st.plotly_chart(
            fig_bar,
            width="stretch"
        )

    st.divider()

    # 10. Elbow Method
    st.subheader("Elbow Method")

    st.write(
        "Elbow Method membantu menentukan jumlah "
        "cluster berdasarkan nilai inertia."
    )

    inertia_values = []
    k_values = list(range(1, 11))

    for i in k_values:

        elbow_model = KMeans(
            n_clusters=i,
            random_state=42,
            n_init=10
        )

        elbow_model.fit(X_scaled)

        inertia_values.append(
            elbow_model.inertia_
        )

    elbow_df = pd.DataFrame({
        "K": k_values,
        "Inertia": inertia_values
    })

    fig_elbow = px.line(
        elbow_df,
        x="K",
        y="Inertia",
        markers=True,
        title="Elbow Method for Optimal K"
    )

    fig_elbow.add_vline(
        x=k,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Selected K = {k}"
    )

    st.plotly_chart(
        fig_elbow,
        width="stretch"
    )

    st.divider()

    # 11. Prediksi cluster data baru
    st.subheader("Predict New Cluster")

    st.write(
        "Masukkan karakteristik kimia wine "
        "untuk menentukan kelompoknya."
    )

    input_data = {}

    with st.form("clustering_form"):

        col1, col2, col3 = st.columns(3)
        columns = [col1, col2, col3]

        for i, feature in enumerate(features):

            with columns[i % 3]:

                input_data[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=float(df[feature].min()),
                    max_value=float(df[feature].max()),
                    value=float(df[feature].mean()),
                    step=0.01,
                    format="%.2f"
                )

        submitted = st.form_submit_button(
            "Predict Cluster"
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_data],
            columns=features
        )

        input_scaled = scaler.transform(input_df)

        prediction = model.predict(
            input_scaled
        )[0]

        st.success("Clustering Successful!")

        st.metric(
            "Predicted Cluster",
            f"Cluster {prediction}"
        )

    st.divider()

    # 12. Profil setiap cluster
    st.subheader("Cluster Characteristics")

    cluster_profile = (
        result_df
        .groupby("cluster_name")[features]
        .mean()
        .round(2)
    )

    st.dataframe(
        cluster_profile,
        width="stretch"
    )

    st.divider()

    # 13. Tabel hasil clustering
    st.subheader("Clustering Results")

    st.dataframe(
        result_df,
        width="stretch",
        hide_index=True
    )

    # 14. Download hasil clustering
    st.download_button(
        label="Download Clustering Results",
        data=result_df.to_csv(index=False),
        file_name="wine_clustering_results.csv",
        mime="text/csv"
    )
