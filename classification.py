
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def show_classification(df):

    st.title("Wine Classification")

    st.write(
        "Klasifikasi wine berdasarkan karakteristik "
        "kimia menggunakan K-Nearest Neighbors (KNN)."
    )

    st.divider()

    # 1. Menentukan variabel input dan target
    features = [
        "alcohol",
        "malic_acid",
        "magnesium",
        "total_phenols",
        "flavanoids",
        "color_intensity",
        "proline"
    ]

    X = df[features]
    y = df["target"]

    class_names = [
        "Class 0",
        "Class 1",
        "Class 2"
    ]

    # 2. Pengaturan model
    st.subheader("Model Configuration")

    k = st.slider(
        "Number of Neighbors (K)",
        min_value=1,
        max_value=15,
        value=5,
        step=1
    )

    # 3. Membagi data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 4. Standardisasi dan pelatihan model
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )

    model.fit(X_train, y_train)

    # 5. Prediksi data testing
    y_pred = model.predict(X_test)

    # 6. Evaluasi model
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    st.subheader("Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("Precision", f"{precision:.2%}")
    col3.metric("Recall", f"{recall:.2%}")
    col4.metric("F1-Score", f"{f1:.2%}")

    st.caption(
        f"Training Data: {len(X_train)} | "
        f"Testing Data: {len(X_test)} | K: {k}"
    )

    st.divider()

    # 7. Form prediksi klasifikasi
    st.subheader("Wine Class Prediction")

    st.write(
        "Masukkan karakteristik kimia wine "
        "untuk memprediksi kelasnya."
    )

    input_data = {}

    with st.form("classification_form"):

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
            "Predict Wine Class"
        )

    # 8. Menampilkan hasil klasifikasi
    if submitted:

        input_df = pd.DataFrame(
            [input_data],
            columns=features
        )

        prediction = int(model.predict(input_df)[0])

        probabilities = model.predict_proba(
            input_df
        )[0]

        st.success("Classification Successful!")

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Class",
            class_names[prediction]
        )

        col2.metric(
            "Estimated Probability",
            f"{max(probabilities):.2%}"
        )

        # Grafik probabilitas
        probability_df = pd.DataFrame({
            "Class": [
                class_names[int(c)]
                for c in model.classes_
            ],
            "Probability": probabilities * 100
        })

        fig_probability = px.bar(
            probability_df,
            x="Class",
            y="Probability",
            color="Class",
            title="Classification Probability",
            text_auto=".2f"
        )

        fig_probability.update_yaxes(
            range=[0, 100],
            ticksuffix="%"
        )

        st.plotly_chart(
            fig_probability,
            width="stretch"
        )

    st.divider()

    # 9. Confusion Matrix
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1, 2]
    )

    fig_cm = px.imshow(
        cm,
        x=class_names,
        y=class_names,
        text_auto=True,
        color_continuous_scale="Purples",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Total"
        },
        title="KNN Confusion Matrix"
    )

    st.plotly_chart(
        fig_cm,
        width="stretch"
    )

    st.divider()

    # 10. Classification Report
    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(4),
        width="stretch"
    )

    st.divider()

    # 11. Tabel hasil prediksi
    st.subheader("Classification Results")

    result_df = pd.DataFrame({
        "Actual Class": [
            class_names[int(i)]
            for i in y_test
        ],
        "Predicted Class": [
            class_names[int(i)]
            for i in y_pred
        ]
    })

    result_df["Status"] = [
        "Correct" if actual == predicted else "Incorrect"
        for actual, predicted in zip(
            y_test,
            y_pred
        )
    ]

    st.dataframe(
        result_df,
        width="stretch",
        hide_index=True
    )
