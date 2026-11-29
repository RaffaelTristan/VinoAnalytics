
import streamlit as st
from pymongo import MongoClient
from datetime import datetime, timezone


# 1. Membuat koneksi MongoDB
@st.cache_resource
def get_client():

    uri = st.secrets["mongodb"]["uri"]

    client = MongoClient(
        uri,
        serverSelectionTimeoutMS=5000
    )

    return client


# 2. Mengakses database
def get_database():

    client = get_client()

    database_name = st.secrets["mongodb"]["database"]

    return client[database_name]


# 3. Menguji koneksi MongoDB
def test_connection():

    try:

        client = get_client()
        client.admin.command("ping")

        return True

    except Exception:

        return False


# 4. Menyimpan dataset tambahan
def insert_dataset(data):

    db = get_database()

    return db["wine_data"].insert_one(data)


# 5. Mengambil dataset tambahan
def get_datasets():

    db = get_database()

    return list(
        db["wine_data"].find({}, {"_id": 0})
    )


# 6. Menyimpan komentar pengunjung
def insert_comment(name, comment):

    db = get_database()

    data = {
        "name": name,
        "comment": comment,
        "created_at": datetime.now(timezone.utc)
    }

    return db["comments"].insert_one(data)


# 7. Mengambil komentar pengunjung
def get_comments():

    db = get_database()

    return list(
        db["comments"]
        .find({}, {"_id": 0})
        .sort("created_at", -1)
    )
