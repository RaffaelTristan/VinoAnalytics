
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)


def show_regression(df):

    st.title("Linear Regression")

    st.write(
        "Prediksi kadar alkohol wine berdasarkan "
        "karakteristik kimia menggunakan Linear Regression."
    )

    st.divider()

    # 1. Menentukan variabel input
    features = [
        "malic_acid",
        "magnesium",
        "total_phenols",
        "flavanoids",
        "color_intensity",
        "proline"
    ]

    X = df[features]
    y = df["alcohol"]

    # 2. Membagi data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # 3. Melatih model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 4. Melakukan prediksi data testing
    y_pred = model.predict(X_test)

    # 5. Evaluasi model
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)

    st.subheader("Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("R² Score", f"{r2:.4f}")
    col2.metric("MSE", f"{mse:.4f}")
    col3.metric("RMSE", f"{rmse:.4f}")
    col4.metric("MAE", f"{mae:.4f}")

    st.caption(
        f"Training Data: {len(X_train)} | "
        f"Testing Data: {len(X_test)}"
    )

    st.divider()

    # 6. Form input prediksi
    st.subheader("Alcohol Prediction")

    st.write(
        "Masukkan karakteristik kimia wine "
        "untuk mendapatkan hasil prediksi."
    )

    input_data = {}

    with st.form("regression_form"):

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
            "Predict Alcohol"
        )

    # 7. Menampilkan hasil prediksi
    if submitted:

        input_df = pd.DataFrame(
            [input_data],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        st.success("Prediction Successful!")

        st.metric(
            "Predicted Alcohol Content",
            f"{prediction:.2f}%"
        )

    st.divider()

    # 8. Visualisasi aktual dan prediksi
    st.subheader("Actual vs Predicted Values")

    result_df = pd.DataFrame({
        "Actual": y_test.to_numpy(),
        "Predicted": y_pred
    })

    fig = px.scatter(
        result_df,
        x="Actual",
        y="Predicted",
        title="Actual vs Predicted Alcohol Content"
    )

    min_value = min(
        result_df["Actual"].min(),
        result_df["Predicted"].min()
    )

    max_value = max(
        result_df["Actual"].max(),
        result_df["Predicted"].max()
    )

    fig.add_trace(
        go.Scatter(
            x=[min_value, max_value],
            y=[min_value, max_value],
            mode="lines",
            name="Perfect Prediction",
            line=dict(
                color="red",
                dash="dash"
            )
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # 9. Tabel hasil prediksi
    st.subheader("Prediction Results")

    result_df["Error"] = (
        result_df["Actual"] -
        result_df["Predicted"]
    )

    st.dataframe(
        result_df.round(4),
        width="stretch",
        hide_index=True
    )

    st.divider()

    # 10. Koefisien regresi
    st.subheader("Regression Coefficients")

    coefficients = pd.DataFrame({
        "Feature": features,
        "Coefficient": model.coef_
    })

    st.dataframe(
        coefficients.round(4),
        width="stretch",
        hide_index=True
    )

    st.write(
        f"Model Intercept: {model.intercept_:.4f}"
    )
