
import streamlit as st


def apply_custom_css():

    st.markdown(
        """
        <style>

        /* MAIN CONTENT */
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }

        /* MAIN TITLE */
        h1 {
            font-weight: 800 !important;
            letter-spacing: -1.5px;
            background: linear-gradient(
                90deg, #C4B5FD, #818CF8
            );
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        /* SUBTITLE */
        h2, h3 {
            font-weight: 650 !important;
            letter-spacing: -0.5px;
        }

        /* SIDEBAR */
        [data-testid="stSidebar"] {
            background-color: #191B27;
            border-right: 1px solid #303344;
        }

        /* SIDEBAR NAVIGATION */
        [data-testid="stSidebar"] 
        [role="radiogroup"] label {
            padding: 10px 12px;
            border-radius: 8px;
            transition: background-color 0.2s ease;
        }

        [data-testid="stSidebar"] 
        [role="radiogroup"] label:hover {
            background-color: #302942;
        }

        /* SELECTED NAVIGATION */
        [data-testid="stSidebar"] 
        [role="radiogroup"] label:has(
            input:checked
        ) {
            background-color: #38304E;
            color: #C4B5FD;
        }

        /* METRIC CARDS */
        [data-testid="stMetric"] {
            background: linear-gradient(
                145deg, #202231, #191B27
            );
            border: 1px solid #34364A;
            border-radius: 14px;
            padding: 20px;
            min-height: 110px;
            transition: border-color 0.2s ease;
        }

        [data-testid="stMetric"]:hover {
            border-color: #A78BFA;
        }

        [data-testid="stMetricValue"] {
            font-weight: 700;
        }

        /* BUTTONS */
        .stButton > button,
        .stDownloadButton > button,
        .stFormSubmitButton > button {
            border-radius: 8px;
            font-weight: 600;
            min-height: 42px;
            transition: all 0.2s ease;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover,
        .stFormSubmitButton > button:hover {
            border-color: #A78BFA;
            color: #C4B5FD;
            box-shadow: 0 3px 12px
                rgba(167, 139, 250, 0.15);
        }

        /* FORMS */
        [data-testid="stForm"] {
            background-color: #191B27;
            border: 1px solid #34364A;
            border-radius: 14px;
            padding: 24px;
        }

        /* TABLES */
        [data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
        }

        /* CHARTS */
        [data-testid="stPlotlyChart"] {
            background-color: #191B27;
            border: 1px solid #303344;
            border-radius: 12px;
            padding: 8px;
        }

        /* TABS */
        [data-baseweb="tab-list"] {
            gap: 12px;
        }

        [data-baseweb="tab"] {
            font-weight: 600;
        }

        /* DIVIDER */
        hr {
            border-color: #303344;
            opacity: 0.6;
        }

        /* ALERTS */
        [data-testid="stAlert"] {
            border-radius: 10px;
        }

        </style>
        """,
        unsafe_allow_html=True
    )
