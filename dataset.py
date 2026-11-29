
import pandas as pd
import streamlit as st
from sklearn.datasets import load_wine


@st.cache_data
def load_dataset():

    # Memuat Wine Dataset
    wine = load_wine()

    # Mengubah dataset menjadi DataFrame
    df = pd.DataFrame(
        wine.data,
        columns=wine.feature_names
    )

    # Menambahkan label kelas
    df["target"] = wine.target

    # Memberikan nama pada setiap kelas
    df["class_name"] = df["target"].map({
        0: "Class 0",
        1: "Class 1",
        2: "Class 2"
    })

    return df
