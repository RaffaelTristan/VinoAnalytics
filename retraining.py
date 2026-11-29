
import streamlit as st
import pandas as pd
import numpy as np

from datetime import datetime

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    accuracy_score,
    silhouette_score
)

from database import get_datasets


# Variabel regresi
REGRESSION_FEATURES = [
    "malic_acid",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "color_intensity",
    "proline"
]

# Variabel klasifikasi
CLASSIFICATION_FEATURES = [
    "alcohol",
    "malic_acid",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "color_intensity",
    "proline"
]


# 1. Membersihkan dataset tambahan
def prepare_dataset(df):

    additional_data = get_datasets()

    additional_df = pd.DataFrame(
        additional_data,
        columns=df.columns
    )

    features = df.drop(
        columns=["target", "class_name"]
    ).columns.tolist()

    numeric_columns = features + ["target"]

    for column in numeric_columns:
        additional_df[column] = pd.to_numeric(
            additional_df[column],
            errors="coerce"
        )

    additional_df = additional_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    additional_df = additional_df.dropna(
        subset=numeric_columns
    )

    additional_df = additional_df[
        additional_df["target"].isin([0, 1, 2])
    ]

    additional_df = additional_df[
        (additional_df[features] >= 0).all(axis=1)
    ]

    additional_df["target"] = (
        additional_df["target"].astype(int)
    )

    additional_df["class_name"] = (
        "Class " +
        additional_df["target"].astype(str)
    )

    combined_df = pd.concat(
        [df, additional_df],
        ignore_index=True
    )

    combined_df = combined_df.drop_duplicates(
        subset=features,
        keep="first"
    ).reset_index(drop=True)

    return combined_df


# 2. Evaluasi dan pelatihan model
def train_models(train_df, test_df):

    # Linear Regression
    regression = LinearRegression()

    regression.fit(
        train_df[REGRESSION_FEATURES],
        train_df["alcohol"]
    )

    regression_prediction = regression.predict(
        test_df[REGRESSION_FEATURES]
    )

    r2 = r2_score(
        test_df["alcohol"],
        regression_prediction
    )

    rmse = np.sqrt(
        mean_squared_error(
            test_df["alcohol"],
            regression_prediction
        )
    )

    # Classification
    classification = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    )

    classification.fit(
        train_df[CLASSIFICATION_FEATURES],
        train_df["target"]
    )

    class_prediction = classification.predict(
        test_df[CLASSIFICATION_FEATURES]
    )

    accuracy = accuracy_score(
        test_df["target"],
        class_prediction
    )

    # Clustering
    features = train_df.drop(
        columns=["target", "class_name"]
    ).columns.tolist()

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        train_df[features]
    )

    X_test = scaler.transform(
        test_df[features]
    )

    clustering = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    clustering.fit(X_train)

    labels = clustering.predict(X_test)

    silhouette = np.nan

    if 1 < len(np.unique(labels)) < len(labels):
        silhouette = silhouette_score(
            X_test,
            labels
        )

    return {
        "R2": r2,
        "RMSE": rmse,
        "Accuracy": accuracy,
        "Silhouette": silhouette
    }


# 3. Halaman Retraining
def show_retraining(df):

    st.title("Model Retraining")

    st.write(
        "Melatih ulang model Machine Learning "
        "menggunakan dataset terbaru dari MongoDB."
    )

    st.divider()

    try:

        combined_df = prepare_dataset(df)

    except Exception as e:

        st.error(
            f"Database Error: {type(e).__name__}"
        )

        return

    additional_count = len(combined_df) - len(df)

    # Informasi dataset
    st.subheader("Training Dataset")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Dataset",
        len(df)
    )

    col2.metric(
        "Valid Additional Data",
        additional_count
    )

    col3.metric(
        "Total Training Dataset",
        len(combined_df)
    )

    st.info(
        "Invalid data and exact duplicate records "
        "are excluded from retraining."
    )

    st.divider()

    # Status model
    if "trained_df" in st.session_state:

        st.success(
            "Retrained dataset is active."
        )

        st.caption(
            "Last Retraining: " +
            st.session_state["last_retraining"]
        )

    else:

        st.warning(
            "Models are currently using "
            "the original dataset."
        )

    st.divider()

    # Tombol retraining
    st.subheader("Retrain Machine Learning Models")

    if st.button(
        "Retrain All Models",
        type="primary",
        disabled=additional_count <= 0
    ):

        with st.spinner(
            "Retraining models, please wait..."
        ):

            # Data testing tetap untuk perbandingan
            train_df, test_df = train_test_split(
                df,
                test_size=0.2,
                random_state=42,
                stratify=df["target"]
            )

            # Mengambil data tambahan yang valid
            new_data = combined_df.iloc[
                len(df):
            ]

            updated_train_df = pd.concat(
                [train_df, new_data],
                ignore_index=True
            )

            # Evaluasi sebelum dan sesudah
            before = train_models(
                train_df,
                test_df
            )

            after = train_models(
                updated_train_df,
                test_df
            )

            comparison_df = pd.DataFrame({
                "Metric": [
                    "Regression R2",
                    "Regression RMSE",
                    "Classification Accuracy",
                    "Clustering Silhouette"
                ],
                "Before Retraining": [
                    before["R2"],
                    before["RMSE"],
                    before["Accuracy"],
                    before["Silhouette"]
                ],
                "After Retraining": [
                    after["R2"],
                    after["RMSE"],
                    after["Accuracy"],
                    after["Silhouette"]
                ]
            })

            # Menyimpan dataset aktif
            st.session_state["trained_df"] = (
                combined_df.copy()
            )

            st.session_state["retraining_results"] = (
                comparison_df
            )

            st.session_state["last_retraining"] = (
                datetime.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                )
            )

            st.rerun()

    if additional_count <= 0:

        st.warning(
            "Add at least one valid, non-duplicate "
            "dataset before retraining."
        )

    # 4. Hasil retraining
    if "retraining_results" in st.session_state:

        st.divider()

        st.success(
            "All models successfully retrained!"
        )

        st.subheader(
            "Model Performance Comparison"
        )

        comparison_df = st.session_state[
            "retraining_results"
        ].copy()

        st.dataframe(
            comparison_df.round(4),
            width="stretch",
            hide_index=True
        )

        st.bar_chart(
            comparison_df.set_index("Metric")
        )

        st.caption(
            "Before and after metrics are evaluated "
            "using the same original testing data."
        )

    st.divider()

    # 5. Menampilkan dataset terbaru
    st.subheader("Latest Valid Dataset")

    st.dataframe(
        combined_df,
        width="stretch",
        hide_index=True
    )

    # 6. Reset dataset pelatihan
    if st.button("Reset to Original Dataset"):

        for key in [
            "trained_df",
            "last_retraining",
            "retraining_results"
        ]:

            st.session_state.pop(key, None)

        st.rerun()
