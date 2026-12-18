"""
gui/tab_charts.py — Tab 2: Charts.
Histogram, box plot, bar chart, scatter plot and correlation heatmap.
app.py calls show() to draw this tab.
"""
import plotly.express as px
import streamlit as st

import calculations as calc

COLORS = {"YES": "#e4572e", "NO": "#3a86ff"}        # red = lung cancer, blue = no lung cancer


def show(df, YES_NO, alpha):
    """df = the data, YES_NO = names of the yes/no columns, alpha = significance level."""
    chart = st.radio("Chart", ["Histogram", "Box plot", "Bar chart", "Scatter plot", "Heatmap"], horizontal=True)

    if chart == "Histogram":
        bins = st.slider("Number of bins", 5, 50, 20)
        split = st.toggle("Split by lung cancer")
        fig = px.histogram(df, x="AGE", nbins=bins, color="LUNG_CANCER" if split else None,
                           color_discrete_map=COLORS, barmode="overlay", opacity=0.75)
        fig.add_vline(x=df["AGE"].mean(), line_dash="dash", annotation_text=f"mean {df['AGE'].mean():.1f}")
        st.plotly_chart(fig)
        st.caption("Most people are between about 55 and 75 years old.")

    if chart == "Box plot":
        group = st.selectbox("Split age by", ["LUNG_CANCER", "GENDER"] + YES_NO)
        groups = df[group].replace({1: "Yes", 0: "No"})       # show Yes/No instead of 1/0
        fig = px.box(df, x=groups, y="AGE", color=groups, points="outliers", labels={"x": group})
        st.plotly_chart(fig)
        st.caption("The line in each box is the median; the box holds the middle 50% of people; dots are outliers.")

    if chart == "Bar chart":
        fig = px.bar(calc.cancer_rates(df, YES_NO), y="Factor", x="% with lung cancer", color="Answer",
                     barmode="group", orientation="h", color_discrete_map={"Yes": "#e4572e", "No": "#b8c1d1"},
                     height=600, range_x=[50, 100])
        st.plotly_chart(fig)
        st.caption("A big gap between the two bars means the factor is strongly linked to lung cancer.")

    if chart == "Scatter plot":
        fig = px.scatter(df, x="AGE", y="NUMBER_OF_YES", color="LUNG_CANCER", color_discrete_map=COLORS,
                         opacity=0.6, labels={"NUMBER_OF_YES": "Number of questions answered Yes"})
        st.plotly_chart(fig)
        st.caption("People with lung cancer (red) tend to answer Yes to more questions.")

    if chart == "Heatmap":
        fig = px.imshow(calc.correlation_matrix(df, YES_NO), text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, height=700)
        st.plotly_chart(fig)
        st.caption("Red = positive correlation, blue = negative. Look at the CANCER row to see what is linked to lung cancer.")
