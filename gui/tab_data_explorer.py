"""
gui/tab_data_explorer.py — Tab 1: Data Explorer.
Shows the data table with filters, and a summary of one variable.
app.py calls show() to draw this tab.
"""
import streamlit as st

import calculations as calc


def show(df, YES_NO, alpha):
    """df = the data, YES_NO = names of the yes/no columns, alpha = significance level."""
    st.subheader("Explore the data")

    left, middle, right = st.columns(3)
    cancer_filter = left.selectbox("Lung cancer", ["All", "YES", "NO"])
    gender_filter = middle.selectbox("Gender", ["All", "M", "F"])
    outlier_filter = right.selectbox("Age outliers", ["Keep", "Remove", "Show only outliers"])

    is_outlier = calc.age_outliers(df)
    table = df
    if outlier_filter == "Remove":
        table = table[~is_outlier]
    if outlier_filter == "Show only outliers":
        table = table[is_outlier]
    if cancer_filter != "All":
        table = table[table["LUNG_CANCER"] == cancer_filter]
    if gender_filter != "All":
        table = table[table["GENDER"] == gender_filter]

    st.caption(f"{len(table):,} rows · yes/no columns: 1 = Yes, 0 = No")
    st.dataframe(table.drop(columns=["CANCER", "NUMBER_OF_YES"]), height=320, hide_index=True)

    st.subheader("Summary of one variable")
    variable = st.selectbox("Choose a variable", ["AGE"] + YES_NO + ["GENDER"])
    if variable == "AGE":
        st.dataframe(calc.age_summary(table), hide_index=True)
    else:
        st.dataframe(calc.count_answers(table, variable), hide_index=True)
