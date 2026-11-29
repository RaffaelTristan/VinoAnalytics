
import streamlit as st
import pandas as pd

from database import insert_dataset, get_datasets


def show_dataset_management(df):

    st.title("Dataset Management")

    st.write(
        "Menambahkan, menyimpan, dan mengelola "
        "dataset wine menggunakan MongoDB Atlas."
    )

    st.divider()

    # 1. Menentukan variabel dataset
    features = df.drop(
        columns=["target", "class_name"]
    ).columns.tolist()

    # 2. Mengambil data tambahan dari MongoDB
    try:

        additional_data = get_datasets()

        additional_df = pd.DataFrame(
            additional_data,
            columns=df.columns
        )

    except Exception as e:

        st.error(
            f"Database Error: {type(e).__name__}"
        )

        return

    # 3. Menggabungkan dataset
    combined_df = pd.concat(
        [df, additional_df],
        ignore_index=True
    )

    # 4. Informasi jumlah dataset
    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Dataset",
        len(df)
    )

    col2.metric(
        "Additional Dataset",
        len(additional_df)
    )

    col3.metric(
        "Total Dataset",
        len(combined_df)
    )

    st.divider()

    # 5. Form penambahan data
    st.subheader("Add New Dataset")

    st.write(
        "Masukkan karakteristik kimia dan "
        "kelas wine yang diketahui."
    )

    input_data = {}

    with st.form("add_dataset_form"):

        col1, col2, col3 = st.columns(3)

        columns = [col1, col2, col3]

        for i, feature in enumerate(features):

            with columns[i % 3]:

                input_data[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=0.0,
                    value=float(df[feature].mean()),
                    step=0.01,
                    format="%.2f"
                )

        selected_class = st.selectbox(
            "Wine Class",
            [0, 1, 2],
            format_func=lambda x: f"Class {x}"
        )

        submitted = st.form_submit_button(
            "Save to MongoDB"
        )

    # 6. Menyimpan data ke MongoDB
    if submitted:

        input_data["target"] = int(selected_class)

        input_data["class_name"] = (
            f"Class {selected_class}"
        )

        try:

            insert_dataset(input_data)

            st.session_state[
                "dataset_saved"
            ] = True

            st.rerun()

        except Exception as e:

            st.error(
                f"Failed to save: {type(e).__name__}"
            )

    # 7. Notifikasi berhasil
    if st.session_state.pop(
        "dataset_saved", False
    ):

        st.success(
            "New dataset successfully saved to MongoDB!"
        )

    st.divider()

    # 8. Menampilkan dataset
    tab1, tab2, tab3 = st.tabs([
        "Original Dataset",
        "MongoDB Dataset",
        "Combined Dataset"
    ])

    with tab1:

        st.subheader("Original Wine Dataset")

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )

    with tab2:

        st.subheader("MongoDB Dataset")

        if additional_df.empty:

            st.info(
                "No additional dataset available."
            )

        else:

            st.dataframe(
                additional_df,
                width="stretch",
                hide_index=True
            )

    with tab3:

        st.subheader("Combined Dataset")

        st.dataframe(
            combined_df,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            label="Download Combined Dataset",
            data=combined_df.to_csv(index=False),
            file_name="combined_wine_dataset.csv",
            mime="text/csv"
        )
