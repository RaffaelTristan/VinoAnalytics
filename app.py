
import streamlit as st
import plotly.express as px
from dataset import load_dataset
from regression import show_regression
from classification import show_classification
from clustering import show_clustering
from database import test_connection
from dataset_management import show_dataset_management
from retraining import show_retraining
from comments import show_comments
from style import apply_custom_css

# Apply custom CSS
apply_custom_css()

# Konfigurasi halaman
st.set_page_config(
    page_title="VinoAnalytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Memuat dataset asli
df = load_dataset()

active_df = st.session_state.get(
    "trained_df",
    df
)



# Sidebar navigasi
with st.sidebar:

    st.title("🍇 VinoAnalytics")
    st.caption("Intelligent Data Analytics")

    st.divider()

    st.caption("MAIN MENU")

    menu_icons = {
        "Dashboard": "📊",
        "Linear Regression": "📈",
        "Classification": "🎯",
        "Clustering": "🔬",
        "Dataset Management": "🗃️",
        "Retraining": "🔄",
        "Public Comments": "💬"
    }

    menu = st.radio(
        "Navigation",
        list(menu_icons.keys()),
        format_func=lambda x: (
            f"{menu_icons[x]}  {x}"
        ),
        label_visibility="collapsed",
        key="main_navigation"
    )

    st.divider()

    st.caption("SYSTEM STATUS")

    if test_connection():
        st.markdown("🟢 Database Connected")
    else:
        st.markdown("🔴 Database Disconnected")

    st.divider()

    
    st.caption("DEVELOPED BY")

    st.markdown("**Brooklyn Raffael Tristan**")
    st.caption("NIM: 672022230")

    st.caption("S1 Teknik Informatika")
    st.caption("Universitas Kristen Satya Wacana")

    st.divider()

    st.caption("ACADEMIC PROJECT")

    st.markdown("**Tes Akhir Semester**")
    st.caption("Artificial Intelligence")
    st.caption("Dr. Suryasatriya Trihandaru, M.Sc.nat")

    st.divider()

    st.caption("VinoAnalytics v1.0")
    st.caption("© 2026 VinoAnalytics")






# Halaman Dashboard

if menu == "Dashboard":

    st.html("""
    <div style="
        background: linear-gradient(120deg, #242038, #30254A);
        border: 1px solid #51416F;
        border-radius: 18px;
        padding: 35px;
        margin-bottom: 25px;
    ">
        <p style="color: #C4B5FD; font-size: 13px; letter-spacing: 3px; font-weight: 600;">
            MACHINE LEARNING PLATFORM
        </p>

        <h1 style="font-size: 48px; margin: 0; color: #C4B5FD;">
            VinoAnalytics
        </h1>

        <p style="color: #D1CBE0; font-size: 17px; margin-top: 12px;">
            Explore Data. Discover Patterns. Make Predictions.
        </p>

        <p style="color: #AFA6C7; font-size: 14px;">
            Wine Analysis and Prediction System
        </p>
    </div>
    """)



    
    
    # Informasi dataset
    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "📊 Original Samples",
        len(df)
    )

    col2.metric(
        "🗃️ Active Samples",
        len(active_df)
    )

    col3.metric(
        "🔬 Total Features",
        len(df.columns) - 2
    )

    col4.metric(
        "🎯 Wine Classes",
        df["target"].nunique()
    )

    if "trained_df" in st.session_state:
        st.success("Retrained dataset is currently active.")
    else:
        st.caption("Currently using original Wine Dataset.")


    st.divider()

    # Grafik distribusi data
    st.subheader("Data Visualization")

    col1, col2 = st.columns(2)

    with col1:

        class_data = (
            df["class_name"]
            .value_counts()
            .rename_axis("Class")
            .reset_index(name="Total")
        )

        fig_pie = px.pie(
            class_data,
            names="Class",
            values="Total",
            title="Wine Class Distribution",
            hole=0.5,
            color_discrete_sequence=[
                "#9467BD",
                "#636EFA",
                "#00CC96"
            ]
        )

        st.plotly_chart(
            fig_pie,
            width="stretch"
        )

    with col2:

        fig_hist = px.histogram(
            df,
            x="alcohol",
            color="class_name",
            title="Alcohol Distribution",
            nbins=20,
            barmode="overlay",
            opacity=0.7
        )

        st.plotly_chart(
            fig_hist,
            width="stretch"
        )

    # Grafik hubungan antarvariabel
    st.subheader("Feature Analysis")

    features = df.drop(
        columns=["target", "class_name"]
    ).columns.tolist()

    col1, col2 = st.columns(2)

    with col1:
        x_feature = st.selectbox(
            "Select X Axis",
            features,
            index=0
        )

    with col2:
        y_feature = st.selectbox(
            "Select Y Axis",
            features,
            index=9
        )

    fig_scatter = px.scatter(
        df,
        x=x_feature,
        y=y_feature,
        color="class_name",
        title="Wine Feature Relationship"
    )

    st.plotly_chart(
        fig_scatter,
        width="stretch"
    )

    st.divider()

    # Menampilkan dataset
    st.subheader("Wine Dataset")

    st.dataframe(
        df,
        width="stretch",
        hide_index=True
    )

    # Download dataset
    st.download_button(
        label="Download Dataset (CSV)",
        data=df.to_csv(index=False),
        file_name="wine_dataset.csv",
        mime="text/csv"
    )

    st.divider()

    # Statistik deskriptif
    st.subheader("Descriptive Statistics")

    st.dataframe(
        df[features].describe().round(2),
        width="stretch"
    )

    st.divider()

    st.subheader("About VinoAnalytics")

    st.write(
        """
        VinoAnalytics merupakan aplikasi Machine Learning
        berbasis website untuk menganalisis karakteristik
        kimia wine menggunakan metode Linear Regression,
        Classification, dan Clustering.

        Dataset bersumber dari Wine Recognition Dataset
        yang tersedia pada library Scikit-learn.
        """
    )

elif menu == "Linear Regression":
    show_regression(active_df)

elif menu == "Classification":
    show_classification(active_df)

elif menu == "Clustering":
    show_clustering(active_df)

# Halaman Dataset Management
elif menu == "Dataset Management":
    show_dataset_management(df)

# Halaman Retraining
elif menu == "Retraining":
    show_retraining(df)
# Halaman Public Comments
elif menu == "Public Comments":
    show_comments()