"""
app.py — the main file of the GUI.

How to run:   streamlit run app.py

This file sets up the page, the sidebar and the tabs.
Each tab is drawn by its own file in the gui/ folder:

    gui/tab_data_explorer.py   Tab 1 — Data Explorer
    gui/tab_charts.py          Tab 2 — Charts
    gui/tab_probability.py     Tab 3 — Probability
    gui/tab_hypothesis.py      Tab 4 — Hypothesis Tests
    gui/tab_prediction.py      Tab 5 — Prediction

The calculations are in calculations.py and the machine learning in ml_model.py.
Remember: Streamlit runs this whole file again every time you click something.
"""
import streamlit as st

import calculations as calc
from gui import tab_charts, tab_data_explorer, tab_hypothesis, tab_prediction, tab_probability


# =====================================================================
# SETTINGS AND LOADING THE DATA
# =====================================================================
st.set_page_config(page_title="Lung Cancer Analysis", page_icon="🫁", layout="wide")


@st.cache_data          # load the file only once, not on every click
def get_data(file_name, remove_duplicates):
    return calc.load_data(file_name, remove_duplicates)


# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.title("🫁 Lung Cancer")
    st.caption("Probability & Statistics project")

    dataset = st.radio("Dataset", ["Real Kaggle data", "Synthetic data (50,000 rows)"])
    if dataset == "Real Kaggle data":
        df, YES_NO = get_data("survey lung cancer.csv", remove_duplicates=True)
    else:
        df, YES_NO = get_data("synthetic_lung_cancer_50k.csv", remove_duplicates=False)
        st.warning("Synthetic data, made from the patterns in the real data. Not real patients.")

    alpha = st.select_slider("Significance level α", options=[0.01, 0.05, 0.10], value=0.05)

    st.divider()
    st.caption("Statistical associations do not prove causation. This app is not a diagnostic tool.")


# =====================================================================
# PAGE HEADER
# =====================================================================
st.title("Lung Cancer Analysis")
st.caption("Descriptive statistics, probability and hypothesis testing on the Kaggle lung cancer survey.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("People", f"{len(df):,}", border=True)
col2.metric("Average age", f"{df['AGE'].mean():.1f}", border=True)
col3.metric("Have lung cancer", f"{df['CANCER'].mean():.1%}", border=True)
col4.metric("Missing values", int(df.isna().sum().sum()), border=True)


# =====================================================================
# TABS — each one is drawn by its own file in gui/
# =====================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📋 Data Explorer", "📊 Charts", "🎲 Probability", "🧪 Hypothesis Tests", "🤖 Prediction"]
)

with tab1:
    tab_data_explorer.show(df, YES_NO, alpha)
with tab2:
    tab_charts.show(df, YES_NO, alpha)
with tab3:
    tab_probability.show(df, YES_NO, alpha)
with tab4:
    tab_hypothesis.show(df, YES_NO, alpha)
with tab5:
    tab_prediction.show(df, YES_NO, alpha)
