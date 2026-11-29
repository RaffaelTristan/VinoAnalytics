
import streamlit as st
from datetime import timezone, timedelta

from database import insert_comment, get_comments


def show_comments():

    st.title("Public Comments")

    st.write(
        "Berikan komentar, saran, atau masukan "
        "mengenai aplikasi VinoAnalytics."
    )

    st.divider()

    # 1. Form komentar
    st.subheader("Leave a Comment")

    with st.form(
        "public_comment_form",
        clear_on_submit=True
    ):

        name = st.text_input(
            "Your Name",
            placeholder="Masukkan nama Anda",
            max_chars=50
        )

        comment = st.text_area(
            "Your Comment",
            placeholder="Tuliskan komentar Anda...",
            height=150,
            max_chars=1000
        )

        submitted = st.form_submit_button(
            "Submit Comment",
            type="primary"
        )

    # 2. Validasi dan penyimpanan komentar
    if submitted:

        name = name.strip()
        comment = comment.strip()

        if not name or not comment:

            st.warning(
                "Nama dan komentar wajib diisi."
            )

        else:

            try:

                insert_comment(name, comment)

                st.success(
                    "Your comment has been "
                    "successfully submitted!"
                )

            except Exception as e:

                st.error(
                    f"Failed to save comment: "
                    f"{type(e).__name__}"
                )

    st.divider()

    # 3. Mengambil komentar dari MongoDB
    try:

        comments = get_comments()

    except Exception as e:

        st.error(
            f"Database Error: {type(e).__name__}"
        )

        return

    # 4. Menampilkan jumlah komentar
    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("Community Comments")

    with col2:
        st.metric(
            "Total Comments",
            len(comments)
        )

    # 5. Jika belum ada komentar
    if not comments:

        st.info(
            "No comments yet. "
            "Be the first to leave a comment!"
        )

    # 6. Menampilkan komentar
    for item in comments:

        with st.container(border=True):

            st.text(
                item.get("name", "Anonymous")
            )

            created_at = item.get("created_at")

            if created_at is not None:

                if created_at.tzinfo is None:

                    created_at = created_at.replace(
                        tzinfo=timezone.utc
                    )

                wib = timezone(timedelta(hours=7))

                local_time = created_at.astimezone(wib)

                st.caption(
                    local_time.strftime(
                        "%d %B %Y | %H:%M WIB"
                    )
                )

            st.text(
                item.get("comment", "")
            )
