"""
gui/tab_probability.py — Tab 3: Probability.
Conditional probability, binomial distribution and normal distribution.
app.py calls show() to draw this tab.
"""
import plotly.express as px
import streamlit as st

import calculations as calc


def show(df, YES_NO, alpha):
    """df = the data, YES_NO = names of the yes/no columns, alpha = significance level."""
    st.subheader("Conditional probability")
    event = st.selectbox("Event A", YES_NO)
    prob = calc.conditional_probability(df, event)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("P(C)", f"{prob['P(C)']:.3f}", border=True)
    col2.metric("P(not C)", f"{prob['P(not C)']:.3f}", border=True)
    col3.metric("P(A and C)", f"{prob['P(A and C)']:.3f}", border=True)
    col4.metric("P(C | A)", f"{prob['P(C | A)']:.3f}", delta=f"{prob['P(C | A)'] - prob['P(C)']:+.3f} vs P(C)", border=True)
    st.caption(f"C = has lung cancer, A = {event.replace('_', ' ').lower()}. "
               "P(C | A) is the chance of lung cancer when we already know A is true.")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Binomial distribution")
        n = st.number_input("n — how many people we pick", 1, 100, 10)
        p = st.number_input("p — chance each one has lung cancer", 0.0, 1.0, round(float(prob["P(C)"]), 3),
                            step=0.001, format="%.3f")
        k = st.number_input("k", 0, int(n), min(8, int(n)))
        b = calc.binomial(int(n), p, int(k))

        st.markdown(f"P(X = {k}) = **{b['P(X = k)']:.4f}** · P(X ≤ {k}) = **{b['P(X ≤ k)']:.4f}** · "
                    f"P(X ≥ {k}) = **{b['P(X ≥ k)']:.4f}**")
        st.markdown(f"E[X] = n·p = **{b['E[X]']:.2f}** · Var[X] = n·p·(1−p) = **{b['Var[X]']:.2f}**")
        st.plotly_chart(px.bar(x=b["all k"], y=b["P(X = each k)"], labels={"x": "k", "y": "P(X = k)"}))

    with right:
        st.subheader("Normal distribution (age)")
        low, high = st.slider("Age between", 20, 90, (55, 70))
        normal = calc.normal_probability(df, low, high)

        col1, col2 = st.columns(2)
        col1.metric("Normal model", f"{normal['normal model']:.1%}", border=True)
        col2.metric("Real data", f"{normal['real data']:.1%}", border=True)

        fig = px.line(x=normal["ages"], y=normal["curve"], labels={"x": "Age", "y": "Density"})
        fig.add_vrect(x0=low, x1=high, fillcolor="#e4572e", opacity=0.15, line_width=0)
        st.plotly_chart(fig)
        st.caption(f"Normal model: mean {normal['mean']:.1f}, standard deviation {normal['std']:.1f}. "
                   "The shaded area is the probability.")
